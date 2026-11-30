"""Sanity test for Experiment 8: parameter-free F.interpolate upsample.

Verifies:
  1. learned_upsample=True (default) preserves the existing architecture:
     upsample1 / upsample2 attributes exist as nn.Sequential blocks.
  2. learned_upsample=False removes both upsample blocks (no upsample1
     attribute, no upsample2 attribute) and the parameter count drops by
     the expected ~295K.
  3. Both modes produce the same output shapes (full-resolution descriptors,
     reliability, repeatability) for the same input.
  4. The interpolate-mode forward + backward run end-to-end and gradients
     flow back to the transformer trunk.
  5. param_groups.get_param_groups returns a partition that excludes the
     (now-absent) upsample params under learned_upsample=False.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nets.patchnet import Transform_Quad_L2Net_ConfCFS
from param_groups import get_param_groups


def _count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_learned_upsample_true_preserves_architecture():
    model = Transform_Quad_L2Net_ConfCFS(learned_upsample=True)
    assert hasattr(model, 'upsample1'), "upsample1 missing under learned_upsample=True"
    assert hasattr(model, 'upsample2'), "upsample2 missing under learned_upsample=True"
    assert isinstance(model.upsample1, nn.Sequential)
    assert isinstance(model.upsample2, nn.Sequential)


def test_learned_upsample_false_removes_blocks():
    model = Transform_Quad_L2Net_ConfCFS(learned_upsample=False)
    assert not hasattr(model, 'upsample1'), \
        "upsample1 should not be allocated under learned_upsample=False"
    assert not hasattr(model, 'upsample2'), \
        "upsample2 should not be allocated under learned_upsample=False"


def test_param_count_drops_by_expected_amount():
    learned = _count_params(Transform_Quad_L2Net_ConfCFS(learned_upsample=True))
    interp = _count_params(Transform_Quad_L2Net_ConfCFS(learned_upsample=False))
    delta = learned - interp
    # Each block: Conv2d(128,128,3x3) bias=True -> 128*128*9 + 128 = 147,584.
    # Two blocks = 295,168. BN(affine=False) has no learnable params.
    assert 280_000 <= delta <= 310_000, \
        f"expected ~295K param drop, got {delta:,}"


def test_forward_shapes_match_between_modes():
    x = [torch.randn(1, 3, 192, 192)]
    out_learned = Transform_Quad_L2Net_ConfCFS(learned_upsample=True).eval()(x)
    out_interp = Transform_Quad_L2Net_ConfCFS(learned_upsample=False).eval()(x)
    for key in ('descriptors', 'reliability', 'repeatability'):
        assert out_learned[key][0].shape == out_interp[key][0].shape, \
            f"{key} shape mismatch: {out_learned[key][0].shape} vs {out_interp[key][0].shape}"
    assert out_interp['descriptors'][0].shape == (1, 128, 192, 192)


def test_interpolate_mode_descriptors_l2_normalised():
    model = Transform_Quad_L2Net_ConfCFS(learned_upsample=False).eval()
    with torch.no_grad():
        out = model([torch.randn(2, 3, 96, 96)])
    desc = out['descriptors'][0]
    norms = desc.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), \
        f"descriptors not unit-norm under interpolate mode, max dev = {(norms - 1).abs().max():.6f}"


def test_interpolate_mode_backward_flows_to_transformer():
    model = Transform_Quad_L2Net_ConfCFS(learned_upsample=False).train()
    out = model([torch.randn(2, 3, 96, 96)])
    loss = (out['descriptors'][0].sum()
            + out['reliability'][0].sum()
            + out['repeatability'][0].sum())
    loss.backward()

    # Sample one parameter from the deepest transformer stage to confirm
    # gradient flow reaches all the way back through the (now-absent)
    # upsample stages.
    stage3_params = [p for n, p in model.named_parameters() if n.startswith('layers.3.')]
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in stage3_params), \
        "transformer stage-3 params received no gradient under interpolate mode"


def test_param_groups_routes_correctly_under_interpolate_mode():
    model = Transform_Quad_L2Net_ConfCFS(learned_upsample=False)
    groups = get_param_groups(model)
    # Two groups: pretrained (lr=2e-5), scratch (lr=2e-4)
    assert len(groups) == 2
    assert groups[0]['lr'] == 2e-5
    assert groups[1]['lr'] == 2e-4
    # No parameter should appear twice
    pre_ids = {id(p) for p in groups[0]['params']}
    scr_ids = {id(p) for p in groups[1]['params']}
    assert pre_ids.isdisjoint(scr_ids)
    # Total partitioned params equal trainable params
    total_partitioned = len(pre_ids) + len(scr_ids)
    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert total_partitioned == total_trainable, \
        f"partitioned {total_partitioned} != trainable {total_trainable}"


if __name__ == '__main__':
    tests = [
        test_learned_upsample_true_preserves_architecture,
        test_learned_upsample_false_removes_blocks,
        test_param_count_drops_by_expected_amount,
        test_forward_shapes_match_between_modes,
        test_interpolate_mode_descriptors_l2_normalised,
        test_interpolate_mode_backward_flows_to_transformer,
        test_param_groups_routes_correctly_under_interpolate_mode,
    ]
    for t in tests:
        print(f"  running {t.__name__}...", end=' ')
        t()
        print("OK")
    print(f"\nAll {len(tests)} tests passed.")
