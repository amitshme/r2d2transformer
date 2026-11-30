"""Sanity tests for DeformableTransform_Quad_L2Net_ConfCFS (Chapter 6).

Mirrors the structure of test_stem_stride.py and test_hybrid_forward.py.

Note on the Deformable DETR init quirk
--------------------------------------
The class uses Deformable DETR's reference initialisation, which sets
``sampling_offsets.weight`` and ``attention_weights.weight`` to zero.
With these zero weights, the deformable attention output is **independent
of the query at step 0**, which means ``deformable_encoder.layers.{i}.
norm1.{weight,bias}`` and ``deformable_encoder.level_embed.embed`` receive
exactly zero gradient on the first forward+backward.

After the first optimizer step, these projection weights become non-zero
and the gradient through the query path is unblocked. From step 1 onwards
all params receive non-zero gradient.

Tests asserting "all params receive gradient" therefore run **two**
forward+backward cycles with an optimizer step in between (see
``test_two_step_gradient_flow``).
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nets.patchnet import DeformableTransform_Quad_L2Net_ConfCFS
from param_groups import get_param_groups


def _model(**kw):
    return DeformableTransform_Quad_L2Net_ConfCFS(**kw)


# ---------------------------------------------------------------------------
# Construction & architecture
# ---------------------------------------------------------------------------

def test_default_construction():
    model = _model()
    # All the major attributes that downstream code (extract.py, train.py,
    # param_groups.py) expects.
    for name in ('stem', 'patch_embeds', 'deformable_encoder',
                 'convs', 'fusion_conv',
                 'upsample1', 'upsample2',
                 'clf', 'sal', 'subpix'):
        assert hasattr(model, name), f'missing attribute {name!r}'
    # 4 pyramid levels (stage 0 = stem, then 3 PatchEmbeds for stages 1-3)
    assert len(model.patch_embeds) == 3
    # Default: 4 deformable encoder layers
    assert len(model.deformable_encoder.layers) == 4
    # Default: 4 input projections (one per pyramid level)
    assert len(model.deformable_encoder.input_projs) == 4
    assert model.def_d_model == 128
    assert model.stem_stride == 4
    assert model.learned_upsample is True


def test_default_param_count_in_expected_range():
    """Default config produces roughly 3-5M trainable params (significantly
    smaller than Ch 5's 24.6M because we replaced 4 stages of MiT-B2
    transformer blocks with a 4-layer deformable encoder)."""
    model = _model()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 2_500_000 <= n_train <= 5_000_000, \
        f'expected ~3.5M trainable params at defaults, got {n_train:,}'


def test_invalid_stem_stride_raises():
    with pytest.raises(ValueError, match='stem_stride must be'):
        _model(stem_stride=3)
    with pytest.raises(ValueError, match='stem_stride must be'):
        _model(stem_stride=8)


def test_compatibility_absorbers_dont_crash():
    """Ch 5-style invocations from train.py pass kwargs like num_heads,
    mlp_ratios, depths, etc. The new class should accept them as no-ops
    rather than raise TypeError."""
    model = _model(
        num_heads=[1, 2, 4, 8],
        mlp_ratios=[4, 4, 4, 4],
        depths=[3, 4, 6, 3],
        qkv_bias=True,
        with_cp=False,
        sr_ratios=[8, 4, 2, 1],
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
    )
    # Forward should still work
    x = [torch.randn(1, 3, 64, 64)]
    out = model.eval()(x)
    assert 'descriptors' in out


# ---------------------------------------------------------------------------
# Forward shape / output properties
# ---------------------------------------------------------------------------

def test_forward_shapes():
    model = _model().eval()
    x = [torch.randn(1, 3, 96, 96)]
    with torch.no_grad():
        out = model(x)
    assert out['descriptors'][0].shape == (1, 128, 96, 96)
    assert out['reliability'][0].shape == (1, 1, 96, 96)
    assert out['repeatability'][0].shape == (1, 1, 96, 96)
    assert out['subpix_offsets'][0].shape == (1, 2, 96, 96)


def test_descriptors_l2_normalised():
    model = _model().eval()
    x = [torch.randn(1, 3, 96, 96)]
    with torch.no_grad():
        out = model(x)
    desc = out['descriptors'][0]
    norms = desc.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), \
        f'descriptors not unit-norm; max deviation = {(norms - 1).abs().max():.6f}'


@pytest.mark.parametrize('stem_stride', [1, 2, 4])
@pytest.mark.parametrize('learned_upsample', [True, False])
def test_forward_full_resolution_all_combinations(stem_stride, learned_upsample):
    """Output descriptor must always be at input resolution, regardless of
    stem_stride and learned_upsample. Same invariant as Ch 5."""
    model = _model(stem_stride=stem_stride, learned_upsample=learned_upsample).eval()
    x = [torch.randn(1, 3, 64, 64)]
    with torch.no_grad():
        out = model(x)
    desc = out['descriptors'][0]
    assert desc.shape == (1, 128, 64, 64), \
        f'stem_stride={stem_stride} learned_upsample={learned_upsample}: desc {desc.shape}'
    norms = desc.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


# ---------------------------------------------------------------------------
# Gradient flow
# ---------------------------------------------------------------------------

def test_step_zero_init_quirk():
    """Document the Deformable DETR init: at step 0, deformable attention
    output is independent of query (sampling_offsets.weight and
    attention_weights.weight are zero-initialised). This makes
    norm1.{weight,bias} and level_embed.embed receive zero gradient at
    step 0. **This is intentional**, not a bug.

    The test asserts the quirk is present so future code changes that
    accidentally remove the zero-init are caught.
    """
    torch.manual_seed(0)
    model = _model().train()
    x = [torch.randn(2, 3, 64, 64)]
    out = model(x)
    loss = (out['descriptors'][0].sum() + out['reliability'][0].sum()
            + out['repeatability'][0].sum() + out['subpix_offsets'][0].sum())
    loss.backward()

    # Sampling offsets weight is zero-init -> grad on the WEIGHT is non-zero
    # (gradient comes from the layer above), but query path is broken.
    so_w = model.deformable_encoder.layers[0].self_attn.sampling_offsets.weight
    assert so_w.grad.abs().sum() > 0, 'sampling_offsets.weight should get grad at step 0'

    # The norm1 weight gradient flows through query path, which is blocked
    # at step 0 by the zero init.
    n1 = model.deformable_encoder.layers[0].norm1.weight
    assert n1.grad is not None
    assert n1.grad.abs().sum() == 0, \
        'norm1.weight should have zero grad at step 0 (Deformable DETR init quirk)'

    # Same for level_embed
    le = model.deformable_encoder.level_embed.embed
    assert le.grad is not None
    assert le.grad.abs().sum() == 0, \
        'level_embed.embed should have zero grad at step 0'


def test_two_step_gradient_flow():
    """All trainable params receive non-zero gradient by step 1.

    Step 0 has the Deformable DETR init quirk (query path blocked).
    Step 1 onwards: query path unblocked, all params get gradient.
    """
    torch.manual_seed(0)
    model = _model().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = [torch.randn(2, 3, 64, 64)]

    # Step 0: do a forward+backward+step. Some params (norm1, level_embed)
    # will have zero grad here — that's the init quirk.
    out = model(x)
    loss = (out['descriptors'][0].sum() + out['reliability'][0].sum()
            + out['repeatability'][0].sum() + out['subpix_offsets'][0].sum())
    opt.zero_grad()
    loss.backward()
    opt.step()

    # Step 1: now all params should receive non-zero grad.
    out = model(x)
    loss = (out['descriptors'][0].sum() + out['reliability'][0].sum()
            + out['repeatability'][0].sum() + out['subpix_offsets'][0].sum())
    opt.zero_grad()
    loss.backward()

    missing = []
    for name, p in model.named_parameters():
        if p.grad is None or p.grad.abs().sum() == 0:
            missing.append((name, tuple(p.shape)))
    assert not missing, \
        f'after step 1, the following params have zero/None grad: {missing}'


def test_subpix_grad_only_when_loss_includes_it():
    """Same behaviour as Ch 5: subpix.weight has grad=None unless the
    loss includes subpix_offsets."""
    torch.manual_seed(0)
    # Without subpix in loss
    model = _model().train()
    x = [torch.randn(1, 3, 64, 64)]
    out = model(x)
    loss = out['descriptors'][0].sum() + out['reliability'][0].sum() + out['repeatability'][0].sum()
    loss.backward()
    assert model.subpix.weight.grad is None, \
        'subpix.weight.grad should be None when subpix_offsets is not in loss'

    # With subpix in loss
    model2 = _model().train()
    out2 = model2(x)
    loss2 = (out2['descriptors'][0].sum() + out2['reliability'][0].sum()
             + out2['repeatability'][0].sum() + out2['subpix_offsets'][0].sum())
    loss2.backward()
    assert model2.subpix.weight.grad is not None
    assert model2.subpix.weight.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# Param-groups routing
# ---------------------------------------------------------------------------

def test_param_groups_routes_all_params():
    """Every trainable param must end up in exactly one of the two groups.
    No overlaps, no orphans."""
    model = _model()
    groups = get_param_groups(model)
    assert len(groups) == 2

    pre_ids = {id(p) for p in groups[0]['params']}
    scr_ids = {id(p) for p in groups[1]['params']}
    assert pre_ids.isdisjoint(scr_ids), 'pretrained / scratch groups overlap'

    total_partitioned = len(pre_ids) + len(scr_ids)
    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert total_partitioned == total_trainable, \
        f'partitioned {total_partitioned} but model has {total_trainable} trainable'


def test_param_groups_all_in_scratch_for_deformable():
    """For DeformableTransform_Quad_L2Net_ConfCFS, no params match the
    pretrained prefixes (layers.0.1./0.2., layers.1./2./3.) because the
    class doesn't use the per-stage `self.layers` structure that holds
    MiT-B2 weights. All params should route to the scratch group with
    lr=2e-4.

    This is the *intended* behaviour: there are no pretrained MiT-B2
    weights to inherit since deformable attention has different operator
    shapes."""
    model = _model()
    groups = get_param_groups(model)
    n_pretrained = len(groups[0]['params'])
    n_scratch = len(groups[1]['params'])
    assert n_pretrained == 0, \
        f'expected 0 pretrained params for deformable backbone, got {n_pretrained}'
    assert n_scratch > 0
    assert groups[0]['lr'] == 2e-5  # pretrained group LR (empty but present)
    assert groups[1]['lr'] == 2e-4  # scratch group LR


# ---------------------------------------------------------------------------
# Architecture composition with stem_stride / learned_upsample
# ---------------------------------------------------------------------------

def test_stem_stride_4_default_has_two_upsamples():
    model = _model()  # default
    assert hasattr(model, 'upsample1')
    assert hasattr(model, 'upsample2')


def test_stem_stride_2_only_one_upsample():
    model = _model(stem_stride=2)
    assert hasattr(model, 'upsample1')
    assert not hasattr(model, 'upsample2')


def test_stem_stride_1_no_upsamples():
    model = _model(stem_stride=1)
    assert not hasattr(model, 'upsample1')
    assert not hasattr(model, 'upsample2')


# ---------------------------------------------------------------------------
# Capacity ablations
# ---------------------------------------------------------------------------

def test_param_count_scales_with_def_n_layers():
    """Doubling def_n_layers should roughly double the deformable encoder's
    parameter count."""
    base = sum(p.numel() for p in _model(def_n_layers=4).deformable_encoder.parameters())
    big = sum(p.numel() for p in _model(def_n_layers=8).deformable_encoder.parameters())
    assert big > 1.7 * base, \
        f'def_n_layers 4->8: expected ~2x encoder params, got {big/base:.2f}x'
    assert big < 2.3 * base


@pytest.mark.parametrize('n_points', [4, 8, 16])
def test_def_n_points_does_not_break_forward(n_points):
    model = _model(def_n_points=n_points).eval()
    x = [torch.randn(1, 3, 64, 64)]
    with torch.no_grad():
        out = model(x)
    assert out['descriptors'][0].shape == (1, 128, 64, 64)


# ---------------------------------------------------------------------------
# Pretrained-weight handling (Step 4)
# ---------------------------------------------------------------------------

def test_no_layers_attr_for_train_script_guard():
    """train.py uses ``hasattr(net, 'layers')`` as the structural marker for
    deciding whether to call ``load_pretrained_mit_b2``. The deformable class
    intentionally lacks ``self.layers`` (it uses ``self.deformable_encoder``
    instead), so this guard short-circuits and the deformable backbone trains
    fully from scratch — which is the intended Chapter 6 behaviour.

    If a future refactor accidentally introduces a ``self.layers`` attribute on
    this class, train.py would try to load MiT-B2 weights into a structure
    that can't accept them. This test catches that regression.
    """
    model = _model()
    assert not hasattr(model, 'layers'), (
        "DeformableTransform_Quad_L2Net_ConfCFS must not have self.layers — "
        "train.py uses this attribute as the structural marker for MiT-B2 "
        "pretrained-weight compatibility. The deformable backbone trains "
        "from scratch by design (different attention operator shapes)."
    )
    # Confirm it has the deformable substitute instead
    assert hasattr(model, 'deformable_encoder'), (
        "Sanity check: model should have self.deformable_encoder as the "
        "replacement for self.layers."
    )
