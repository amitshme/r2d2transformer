"""Sanity test for Experiment 9: stem_stride flag.

Verifies:
  1. stem_stride=4 (default) preserves Exp 7 architecture: upsample1 +
     upsample2 both present, stem has two stride-2 convs.
  2. stem_stride=2 builds half-step stem (one stride-1, one stride-2 conv)
     and allocates only upsample1 (one learned-upsample block).
  3. stem_stride=1 builds full-resolution stem (both convs stride-1) and
     allocates NEITHER upsample block — features stay native full-res.
  4. Forward output shape is [B, 128, H, W] full-resolution for ALL stem_stride
     values. The descriptor never has a residual stride.
  5. param_groups routes correctly under all stem_stride values (no params
     leaked, no params double-counted).
  6. Backward + gradient flow OK under stem_stride=1 (the most aggressive
     architecture change).
  7. stem_stride and learned_upsample are orthogonal flags — every
     combination produces full-resolution output.
  8. Invalid stem_stride raises ValueError.
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nets.patchnet import Transform_Quad_L2Net_ConfCFS
from param_groups import get_param_groups


def _model(**kw):
    return Transform_Quad_L2Net_ConfCFS(**kw)


def _stem_strides(model):
    """Extract the two conv strides from the stem."""
    convs = [m for m in model.stem.children() if isinstance(m, nn.Conv2d)]
    assert len(convs) == 2, f"expected 2 convs in stem, got {len(convs)}"
    return tuple(c.stride[0] for c in convs)


def test_stem_stride_4_default_preserves_exp7():
    model = _model()  # default
    assert model.stem_stride == 4
    assert _stem_strides(model) == (2, 2)
    assert hasattr(model, 'upsample1')
    assert hasattr(model, 'upsample2')


def test_stem_stride_2_one_upsample_block():
    model = _model(stem_stride=2)
    assert model.stem_stride == 2
    assert _stem_strides(model) == (1, 2)
    assert hasattr(model, 'upsample1')
    assert not hasattr(model, 'upsample2'), \
        "stem_stride=2 should not allocate upsample2"


def test_stem_stride_1_no_upsample_blocks():
    model = _model(stem_stride=1)
    assert model.stem_stride == 1
    assert _stem_strides(model) == (1, 1)
    assert not hasattr(model, 'upsample1'), \
        "stem_stride=1 should not allocate upsample1"
    assert not hasattr(model, 'upsample2'), \
        "stem_stride=1 should not allocate upsample2"


def test_invalid_stem_stride_raises():
    with pytest.raises(ValueError, match="stem_stride must be"):
        _model(stem_stride=3)
    with pytest.raises(ValueError, match="stem_stride must be"):
        _model(stem_stride=8)


@pytest.mark.parametrize("stem_stride", [1, 2, 4])
@pytest.mark.parametrize("learned_upsample", [True, False])
def test_forward_full_resolution_output_all_combinations(stem_stride, learned_upsample):
    """Output descriptor must always be at input resolution, regardless of
    stem_stride and learned_upsample."""
    model = _model(stem_stride=stem_stride, learned_upsample=learned_upsample).eval()
    x = [torch.randn(1, 3, 96, 96)]
    with torch.no_grad():
        out = model(x)
    desc = out['descriptors'][0]
    rel = out['reliability'][0]
    rep = out['repeatability'][0]
    assert desc.shape == (1, 128, 96, 96), \
        f"stem_stride={stem_stride}, learned_upsample={learned_upsample}: " \
        f"desc {desc.shape}"
    assert rel.shape == (1, 1, 96, 96)
    assert rep.shape == (1, 1, 96, 96)
    norms = desc.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), \
        f"stem_stride={stem_stride}, learned_upsample={learned_upsample}: " \
        f"descriptors not unit-norm, max dev = {(norms - 1).abs().max():.6f}"


def test_param_groups_under_stem_stride_1():
    model = _model(stem_stride=1, learned_upsample=False)
    groups = get_param_groups(model)
    assert len(groups) == 2
    pre_ids = {id(p) for p in groups[0]['params']}
    scr_ids = {id(p) for p in groups[1]['params']}
    assert pre_ids.isdisjoint(scr_ids)
    total_partitioned = len(pre_ids) + len(scr_ids)
    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert total_partitioned == total_trainable


def test_backward_flows_under_stem_stride_1():
    """The most aggressive architecture change — gradient must reach back
    through full-resolution stage 0 attention."""
    model = _model(stem_stride=1, learned_upsample=False).train()
    x = [torch.randn(1, 3, 64, 64)]  # small to keep memory bounded
    out = model(x)
    loss = (out['descriptors'][0].sum()
            + out['reliability'][0].sum()
            + out['repeatability'][0].sum())
    loss.backward()

    # Stem must receive gradient (it's now training-from-scratch since
    # the stride-1 stem doesn't load any pretrained weights).
    stem_grads = [p.grad for p in model.stem.parameters() if p.requires_grad]
    assert all(g is not None for g in stem_grads), "stem missing gradients"
    assert any(g.abs().sum() > 0 for g in stem_grads), "stem grads all zero"

    # Stage 3 (deepest) must also receive gradient — confirms grad flows
    # through every stage.
    stage3 = [p for n, p in model.named_parameters() if n.startswith('layers.3.')]
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in stage3), \
        "transformer stage-3 received no gradient under stem_stride=1"


def test_param_count_drops_with_stem_stride():
    """Each removed upsample block ≈ 295K/2 = 147,584 trainable params."""
    base = sum(p.numel() for p in _model(stem_stride=4).parameters())
    half = sum(p.numel() for p in _model(stem_stride=2).parameters())
    full = sum(p.numel() for p in _model(stem_stride=1).parameters())
    # stem_stride=2 drops one block (~147K params)
    assert 130_000 <= (base - half) <= 160_000, \
        f"stem_stride=4 → 2 expected ~147K param drop, got {base - half:,}"
    # stem_stride=1 drops both blocks (~295K params)
    assert 280_000 <= (base - full) <= 310_000, \
        f"stem_stride=4 → 1 expected ~295K param drop, got {base - full:,}"


if __name__ == '__main__':
    # Manual run path (no pytest needed).
    tests = [
        test_stem_stride_4_default_preserves_exp7,
        test_stem_stride_2_one_upsample_block,
        test_stem_stride_1_no_upsample_blocks,
        test_param_groups_under_stem_stride_1,
        test_backward_flows_under_stem_stride_1,
        test_param_count_drops_with_stem_stride,
    ]
    for t in tests:
        print(f"  running {t.__name__}...", end=' ')
        t()
        print("OK")
    print("\nManual non-parametrized tests passed.")
    print("Run `pytest tests/test_stem_stride.py` for full coverage including"
          " parametrized + invalid-arg tests.")
