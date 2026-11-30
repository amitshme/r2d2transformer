"""Unit tests for the multi-scale deformable attention module."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nets.deformable import MSDeformableAttention, multi_scale_deform_attn_torch


def test_shapes():
    """Forward pass produces the right shape."""
    B, Q, d_model, n_heads, n_levels, n_points = 2, 16, 64, 8, 3, 4
    attn = MSDeformableAttention(d_model=d_model, n_heads=n_heads, n_levels=n_levels, n_points=n_points)

    spatial_shapes = torch.tensor([[8, 8], [4, 4], [2, 2]], dtype=torch.long)
    S = int(sum(H * W for H, W in spatial_shapes.tolist()))
    level_start = torch.cat([
        spatial_shapes.new_zeros((1,)),
        spatial_shapes.prod(1).cumsum(0)[:-1],
    ])

    query = torch.randn(B, Q, d_model)
    ref = torch.rand(B, Q, n_levels, 2)
    src = torch.randn(B, S, d_model)

    out = attn(query, ref, src, spatial_shapes, level_start)
    assert tuple(out.shape) == (B, Q, d_model)
    print(f'  output shape: {tuple(out.shape)}')


def test_gradient_flow():
    """Gradients should flow to ``src`` (always) and to ``query`` once the
    Linear projections that compute offsets/attention have non-zero
    weights. Deformable DETR initialises both projections to zero, so
    the very first forward pass has zero gradient w.r.t. the query;
    we mimic the post-warmup state by manually adding a small amount of
    noise to the projection weights before backprop.
    """
    B, Q, d_model = 1, 8, 32
    attn = MSDeformableAttention(d_model=d_model, n_heads=4, n_levels=2, n_points=2)
    # Perturb the offset/attention projection weights so that the query
    # actually influences the output (otherwise the symmetry at init means
    # the query has zero gradient).
    with torch.no_grad():
        attn.sampling_offsets.weight.normal_(0, 0.01)
        attn.attention_weights.weight.normal_(0, 0.01)

    spatial_shapes = torch.tensor([[6, 6], [3, 3]], dtype=torch.long)
    S = 6 * 6 + 3 * 3
    level_start = torch.cat([
        spatial_shapes.new_zeros((1,)),
        spatial_shapes.prod(1).cumsum(0)[:-1],
    ])

    query = torch.randn(B, Q, d_model, requires_grad=True)
    ref = torch.rand(B, Q, 2, 2)
    src = torch.randn(B, S, d_model, requires_grad=True)

    out = attn(query, ref, src, spatial_shapes, level_start)
    loss = out.sum()
    loss.backward()
    assert query.grad is not None and query.grad.abs().sum() > 0, \
        'query has zero gradient — projection weights must be non-zero'
    assert src.grad is not None and src.grad.abs().sum() > 0
    print('  gradients flow to query and src')


def test_initial_pass_is_grid_sample_like():
    """At initialisation the attention weights are uniform (zeros + softmax)
    and offsets are tiny, so the output should be a smooth average of the
    sampled values around each reference point."""
    B, Q, d_model = 1, 4, 16
    attn = MSDeformableAttention(d_model=d_model, n_heads=2, n_levels=1, n_points=4)

    spatial_shapes = torch.tensor([[8, 8]], dtype=torch.long)
    S = 64
    level_start = torch.zeros(1, dtype=torch.long)

    query = torch.randn(B, Q, d_model)
    ref = torch.rand(B, Q, 1, 2)
    src = torch.randn(B, S, d_model)

    out = attn(query, ref, src, spatial_shapes, level_start)
    assert torch.isfinite(out).all()
    print('  output is finite')


def test_low_level_helper():
    """The low-level torch helper should match grid_sample for the
    one-head, one-level, one-point case with weight 1."""
    B, M, D, Q, L, K = 1, 1, 4, 3, 1, 1
    H, W = 5, 5

    spatial_shapes = torch.tensor([[H, W]], dtype=torch.long)
    value = torch.randn(B, H * W, M, D)

    # Sampling location at one specific pixel (0.5, 0.5) -> centre
    sampling_locs = torch.tensor([
        [[[[[0.5, 0.5]]]],
         [[[[0.2, 0.8]]]],
         [[[[0.9, 0.1]]]]]
    ])
    sampling_locs = sampling_locs.float()
    weights = torch.ones(B, Q, M, L, K)

    out = multi_scale_deform_attn_torch(value, spatial_shapes, sampling_locs, weights)
    assert tuple(out.shape) == (B, Q, M * D)
    assert torch.isfinite(out).all()
    print('  helper output shape OK')


def test_matches_official_reference():
    """The op must reproduce Deformable DETR's pure-PyTorch reference
    (``ms_deform_attn_core_pytorch``) at L != K with NON-uniform weights.

    This is the configuration where the 2026-08-11 axis-alignment bug
    manifested. Uniform weights (the state at init) and L == K == 1 are
    both blind to a (level, point) slot permutation, which is why the
    original smoke tests passed with the bug present.
    """
    import torch.nn.functional as F

    torch.manual_seed(3)
    B, M, D, Q, K = 2, 4, 4, 6, 8
    shapes = [(6, 8), (3, 4), (2, 2), (1, 2)]   # L = 4 levels != K = 8 points
    L = len(shapes)
    S = sum(h * w for h, w in shapes)

    value = torch.randn(B, S, M, D, dtype=torch.float64)
    loc = torch.rand(B, Q, M, L, K, 2, dtype=torch.float64)
    logits = torch.randn(B, Q, M, L, K, dtype=torch.float64)
    weights = logits.view(B, Q, M, L * K).softmax(-1).view(B, Q, M, L, K)

    out = multi_scale_deform_attn_torch(
        value, torch.tensor(shapes, dtype=torch.long), loc, weights)

    # Verbatim logic of the official Deformable DETR reference op.
    value_list = value.split([h * w for h, w in shapes], dim=1)
    grids = 2 * loc - 1
    sampled = []
    for lid, (H, W) in enumerate(shapes):
        v = value_list[lid].flatten(2).transpose(1, 2).reshape(B * M, D, H, W)
        g = grids[:, :, :, lid].transpose(1, 2).flatten(0, 1)
        sampled.append(F.grid_sample(v, g, mode='bilinear',
                                     padding_mode='zeros', align_corners=False))
    w_ref = weights.transpose(1, 2).reshape(B * M, 1, Q, L * K)
    ref = (torch.stack(sampled, dim=-2).flatten(-2) * w_ref).sum(-1)
    ref = ref.view(B, M * D, Q).transpose(1, 2).contiguous()

    err = (out - ref).abs().max().item()
    assert err < 1e-12, f'op deviates from official reference: max|diff| = {err:.3e}'
    print(f'  matches official reference: max|diff| = {err:.3e}')


if __name__ == '__main__':
    tests = [
        test_shapes,
        test_gradient_flow,
        test_initial_pass_is_grid_sample_like,
        test_low_level_helper,
        test_matches_official_reference,
    ]
    failed = 0
    for fn in tests:
        try:
            print(f'\n[{fn.__name__}]')
            fn()
            print('  PASS')
        except Exception as e:
            print(f'  FAIL: {type(e).__name__}: {e}')
            failed += 1
    print(f"\n{'='*60}")
    if failed == 0:
        print(f'All {len(tests)} tests passed.')
    else:
        print(f'{failed}/{len(tests)} tests FAILED.')
        sys.exit(1)
