"""Sanity tests for DeformableRefinedTransform_Quad_L2Net_ConfCFS (Chapter 6 v2).

Mirrors test_deformable_forward.py but for the architecturally principled
design: MiT-B2 SR-attention backbone with a multi-scale deformable encoder
inserted as a refinement layer (NOT as a replacement). This is the design
that matches idea1-deformable-epipolar and the published RDD architecture.

Note on init quirk
------------------
The Deformable DETR reference initialisation zeros ``sampling_offsets.weight``
and ``attention_weights.weight`` in the deformable encoder. As in
test_deformable_forward.py, gradient assertions on the deformable encoder
must run for >= 2 forward+backward cycles with an optimizer step in
between. Pretrained MiT-B2 stages are not affected.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nets.patchnet import DeformableRefinedTransform_Quad_L2Net_ConfCFS
from param_groups import get_param_groups


def _model(**kw):
    return DeformableRefinedTransform_Quad_L2Net_ConfCFS(**kw)


# ---------------------------------------------------------------------------
# Construction & architecture
# ---------------------------------------------------------------------------

def test_default_construction():
    model = _model()
    # Same attrs as Ch 5 Transform_Quad_L2Net_ConfCFS — required for
    # load_pretrained_mit_b2 to work
    for name in ('stem', 'layers', 'deformable_encoder',
                 'convs', 'fusion_conv',
                 'upsample1', 'upsample2',
                 'clf', 'sal', 'subpix'):
        assert hasattr(model, name), f'missing attribute {name!r}'
    # 4 MiT-B2 stages
    assert len(model.layers) == 4
    # Default 4 deformable encoder refinement layers
    assert len(model.deformable_encoder.layers) == 4
    # Default 4 input projections (one per pyramid level)
    assert len(model.deformable_encoder.input_projs) == 4
    assert model.def_d_model == 128
    assert model.stem_stride == 4
    assert model.learned_upsample is True


def test_default_param_count_in_expected_range():
    """Default config: ~24.6M MiT-B2 + ~1M deformable + ~0.5M FPN/upsample/heads
    = roughly 26-27M trainable. Significantly larger than Ch 6 v1's 3.5M.
    """
    model = _model()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 24_000_000 <= n_train <= 28_000_000, \
        f'expected ~26M trainable params at defaults, got {n_train:,}'


def test_layers_attr_present_for_pretrained_loading():
    """The class must have ``self.layers`` so that train.py's
    ``hasattr(net, 'layers')`` guard fires and ``load_pretrained_mit_b2``
    is called. The MiT-B2 backbone weights (~92% of params) load through
    that path; only the deformable encoder + stem + FPN/heads train from
    scratch.

    This is the explicit opposite of Ch 6 v1 (which lacks ``self.layers``
    and trains from scratch entirely).
    """
    model = _model()
    assert hasattr(model, 'layers'), (
        'DeformableRefinedTransform_Quad_L2Net_ConfCFS must have self.layers '
        'so train.py loads MiT-B2 pretrained weights into the SR-attention path. '
        'Without this, the architecture trains from scratch like Ch 6 v1, '
        'which gave a strong negative result.'
    )
    # Confirm structural shape matches Ch 5's MiT-B2 (4 stages of
    # [PatchEmbed, blocks, norm])
    assert len(model.layers) == 4
    for stage in model.layers:
        assert len(stage) == 3, 'each stage should be [PatchEmbed, blocks, norm]'


def test_invalid_stem_stride_raises():
    with pytest.raises(ValueError, match='stem_stride must be'):
        _model(stem_stride=3)


def test_compatibility_absorbers_dont_crash():
    """Ch 5-style kwargs from train.py must not raise."""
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
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


@pytest.mark.parametrize('stem_stride', [2, 4])  # skip 1: too memory-heavy for this model
@pytest.mark.parametrize('learned_upsample', [True, False])
def test_forward_full_resolution_combinations(stem_stride, learned_upsample):
    """Output is at input resolution regardless of stem_stride / learned_upsample."""
    model = _model(stem_stride=stem_stride, learned_upsample=learned_upsample).eval()
    x = [torch.randn(1, 3, 64, 64)]
    with torch.no_grad():
        out = model(x)
    desc = out['descriptors'][0]
    assert desc.shape == (1, 128, 64, 64), \
        f'stem_stride={stem_stride} learned_upsample={learned_upsample}: desc {desc.shape}'
    assert torch.allclose(desc.norm(dim=1), torch.ones(1, 64, 64), atol=1e-4)


# ---------------------------------------------------------------------------
# Gradient flow (handles Deformable DETR init quirk on the refinement layers)
# ---------------------------------------------------------------------------

def test_two_step_gradient_flow():
    """All trainable non-`ops.*` params receive non-zero gradient by step 1.

    The MiT-B2 SR-attention layers don't have the Deformable DETR init quirk;
    they get gradient at step 0. Only the deformable encoder layers do
    (norm1, level_embed). A 2-step run with optimizer.step() in between
    unblocks them.

    The inherited ``ops.*`` from Fast_Quad_L2Net are dead weights — train.py
    freezes them via ``if name.startswith('ops.'): freeze``. We exclude
    them here.

    Important: we set ``drop_path_rate=0`` for this test. With the default
    ``drop_path_rate=0.1``, MiT-B2's stochastic depth randomly drops some
    deeper blocks per forward pass; those blocks then show zero grad on
    that step (by design). With drop_path off, the gradient flow check
    is deterministic and independent of the random skip pattern.
    """
    torch.manual_seed(0)
    model = _model(drop_path_rate=0.0).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = [torch.randn(1, 3, 64, 64)]

    # Step 0
    out = model(x)
    loss = (out['descriptors'][0].sum() + out['reliability'][0].sum()
            + out['repeatability'][0].sum() + out['subpix_offsets'][0].sum())
    opt.zero_grad()
    loss.backward()
    opt.step()

    # Step 1
    out = model(x)
    loss = (out['descriptors'][0].sum() + out['reliability'][0].sum()
            + out['repeatability'][0].sum() + out['subpix_offsets'][0].sum())
    opt.zero_grad()
    loss.backward()

    missing = []
    for name, p in model.named_parameters():
        if name.startswith('ops.'):
            continue  # dead weights, frozen by train.py
        if p.grad is None or p.grad.abs().sum() == 0:
            missing.append((name, tuple(p.shape)))
    assert not missing, (
        f'after step 1, the following non-ops params have zero/None grad: {missing}'
    )


# ---------------------------------------------------------------------------
# Param-groups routing — pretrained MiT-B2 stages get lr=2e-5,
# everything else (deformable encoder, stem, FPN, heads) gets lr=2e-4
# ---------------------------------------------------------------------------

def test_param_groups_routes_all_params():
    model = _model()
    groups = get_param_groups(model)
    assert len(groups) == 2
    pre_ids = {id(p) for p in groups[0]['params']}
    scr_ids = {id(p) for p in groups[1]['params']}
    assert pre_ids.isdisjoint(scr_ids)
    total_partitioned = len(pre_ids) + len(scr_ids)
    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert total_partitioned == total_trainable


def test_param_groups_pretrained_contains_mit_b2_stages():
    """The MiT-B2 SR-attention stages (layers.{1,2,3}.* and layers.0.{1,2}.*)
    must route to the pretrained group at lr=2e-5. Otherwise pretrained weights
    would be overwritten by the high scratch LR (2e-4).
    """
    model = _model()
    groups = get_param_groups(model)
    pre_param_count = sum(p.numel() for p in groups[0]['params'])
    # MiT-B2 backbone is ~24M params. Pretrained group should be ~24M, NOT 0.
    assert pre_param_count > 20_000_000, (
        f'pretrained group has only {pre_param_count:,} params; expected ~24M '
        f'(MiT-B2 backbone). The pretrained-prefix routing in param_groups.py '
        f'may have broken.'
    )
    assert groups[0]['lr'] == 2e-5
    assert groups[1]['lr'] == 2e-4


def test_param_groups_scratch_contains_deformable_encoder():
    """The deformable encoder layers (which are not in MiT-B2) must route to
    the scratch group at lr=2e-4 so they train from scratch at the higher LR.
    """
    model = _model()
    groups = get_param_groups(model)
    scr_ids = {id(p) for p in groups[1]['params']}
    deformable_params = list(model.deformable_encoder.parameters())
    for p in deformable_params:
        assert id(p) in scr_ids, (
            'a deformable_encoder parameter is in the pretrained group; '
            'it must be in the scratch group (lr=2e-4) since these layers '
            'have no MiT-B2 counterpart.'
        )
