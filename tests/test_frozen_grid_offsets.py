"""Unit tests for the frozen-grid-offsets ablation.

The flag freezes ``MSDeformableAttention.sampling_offsets`` at the
Deformable DETR polar-grid init (weight = 0, bias = polar grid). The
sampling locations are then a query-independent fixed pattern around
each query's reference point, removing the learnable per-query
sampling pattern that Chapter 6's trajectory analysis identified as
the source of overfitting under R2D2 supervision.

Tests cover:
  - the flag freezes both the weight and the bias of the offsets Linear
  - the polar-grid bias values are preserved (not zeroed)
  - sampling locations are query-independent (the whole point of the
    ablation)
  - the remaining attention parameters (attention_weights, value_proj,
    output_proj) are still learnable and receive gradient
  - patchnet wiring: both Ch 6 v1 and v2 expose the flag and propagate
    it to every encoder layer
  - forward shape parity with the unfrozen baseline
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nets.deformable import (
    DeformableTransformerEncoder,
    MSDeformableAttention,
)
from nets.patchnet import (
    DeformableRefinedTransform_Quad_L2Net_ConfCFS,
    DeformableTransform_Quad_L2Net_ConfCFS,
)


# ---------------------------------------------------------------------------
# Module-level: MSDeformableAttention
# ---------------------------------------------------------------------------

def test_default_offsets_are_learnable():
    """Without the flag, sampling_offsets parameters require grad."""
    attn = MSDeformableAttention(d_model=64, n_heads=8, n_levels=3, n_points=4)
    assert attn.sampling_offsets.weight.requires_grad is True
    assert attn.sampling_offsets.bias.requires_grad is True
    assert attn.frozen_grid_offsets is False


def test_frozen_flag_freezes_weight_and_bias():
    """frozen_grid_offsets=True turns off requires_grad on both tensors."""
    attn = MSDeformableAttention(
        d_model=64, n_heads=8, n_levels=3, n_points=4,
        frozen_grid_offsets=True,
    )
    assert attn.frozen_grid_offsets is True
    assert attn.sampling_offsets.weight.requires_grad is False
    assert attn.sampling_offsets.bias.requires_grad is False
    # Other learned components are NOT frozen
    assert attn.attention_weights.weight.requires_grad is True
    assert attn.attention_weights.bias.requires_grad is True
    assert attn.value_proj.weight.requires_grad is True
    assert attn.output_proj.weight.requires_grad is True


def test_frozen_offsets_weight_is_zero_and_bias_is_polar_grid():
    """Frozen offsets retain the polar-grid Deformable DETR init."""
    n_heads, n_levels, n_points = 8, 3, 4
    attn = MSDeformableAttention(
        d_model=64, n_heads=n_heads, n_levels=n_levels, n_points=n_points,
        frozen_grid_offsets=True,
    )
    # weight is zero (so output is independent of query content)
    assert torch.allclose(attn.sampling_offsets.weight, torch.zeros_like(attn.sampling_offsets.weight))
    # bias has the polar-grid layout: shape n_heads * n_levels * n_points * 2
    bias = attn.sampling_offsets.bias.view(n_heads, n_levels, n_points, 2)
    # For each head, the (cos theta, sin theta) direction should be identical
    # across levels (level dim is repeat-broadcast in the init); and the
    # magnitude should grow linearly with point index 1..n_points.
    for h in range(n_heads):
        for k in range(n_points):
            same_across_levels = bias[h, :, k, :]
            assert torch.allclose(same_across_levels[0], same_across_levels[1], atol=1e-6)
        magnitudes = bias[h, 0].norm(dim=-1)
        # magnitudes[k] should be (k+1) * unit_dir_norm; ratios should be 1:2:3:...
        ratios = magnitudes / magnitudes[0]
        expected = torch.arange(1, n_points + 1, dtype=ratios.dtype)
        assert torch.allclose(ratios, expected, atol=1e-5)


def test_frozen_offsets_sampling_is_query_independent():
    """Two different queries at the same reference point must produce the
    SAME sampling locations when offsets are frozen (since offsets do not
    depend on query content).
    """
    B, Q, d_model = 1, 4, 32
    attn = MSDeformableAttention(
        d_model=d_model, n_heads=4, n_levels=2, n_points=2,
        frozen_grid_offsets=True,
    )
    # Build two query tensors with very different content, same ref points
    query_a = torch.zeros(B, Q, d_model)
    query_b = torch.randn(B, Q, d_model) * 5.0
    # Both sampling_offsets(query) should produce the same tensor: just the
    # bias (since weight is zero).
    out_a = attn.sampling_offsets(query_a)
    out_b = attn.sampling_offsets(query_b)
    assert torch.allclose(out_a, out_b, atol=1e-6)
    # And both should equal the bias broadcast across (B, Q)
    expected = attn.sampling_offsets.bias.expand_as(out_a)
    assert torch.allclose(out_a, expected, atol=1e-6)


def test_frozen_offsets_value_attention_grads_still_flow():
    """attention_weights / value_proj / output_proj must still receive
    gradient (otherwise the layer has no learning capacity at all).
    """
    B, Q, d_model = 1, 8, 32
    attn = MSDeformableAttention(
        d_model=d_model, n_heads=4, n_levels=2, n_points=2,
        frozen_grid_offsets=True,
    )
    # Perturb attention_weights so output is non-trivial w.r.t. softmax
    with torch.no_grad():
        attn.attention_weights.weight.normal_(0, 0.01)

    spatial_shapes = torch.tensor([[6, 6], [3, 3]], dtype=torch.long)
    S = int(sum(H * W for H, W in spatial_shapes.tolist()))
    level_start = torch.cat([
        spatial_shapes.new_zeros((1,)),
        spatial_shapes.prod(1).cumsum(0)[:-1],
    ])
    query = torch.randn(B, Q, d_model)
    ref = torch.rand(B, Q, 2, 2)
    src = torch.randn(B, S, d_model, requires_grad=True)

    out = attn(query, ref, src, spatial_shapes, level_start)
    loss = out.pow(2).sum()
    loss.backward()

    assert attn.attention_weights.weight.grad is not None
    assert attn.value_proj.weight.grad is not None
    assert attn.output_proj.weight.grad is not None
    # Frozen tensors must NOT receive gradient (PyTorch sets .grad = None)
    assert attn.sampling_offsets.weight.grad is None
    assert attn.sampling_offsets.bias.grad is None


def test_frozen_offsets_stay_zero_under_optimizer_step():
    """Sanity check: even after an optimizer.step(), the frozen offsets
    Linear's weight stays at zero and bias stays at the polar-grid init.
    Catches regressions where someone forgets to filter frozen params
    out of the optimizer.
    """
    B, Q, d_model = 1, 8, 32
    attn = MSDeformableAttention(
        d_model=d_model, n_heads=4, n_levels=2, n_points=2,
        frozen_grid_offsets=True,
    )
    weight_init = attn.sampling_offsets.weight.clone()
    bias_init = attn.sampling_offsets.bias.clone()

    spatial_shapes = torch.tensor([[6, 6], [3, 3]], dtype=torch.long)
    S = int(sum(H * W for H, W in spatial_shapes.tolist()))
    level_start = torch.cat([
        spatial_shapes.new_zeros((1,)),
        spatial_shapes.prod(1).cumsum(0)[:-1],
    ])

    # Best practice: only pass parameters with requires_grad=True to the optim.
    trainable = [p for p in attn.parameters() if p.requires_grad]
    optim = torch.optim.Adam(trainable, lr=1e-2)

    for _ in range(3):
        query = torch.randn(B, Q, d_model)
        ref = torch.rand(B, Q, 2, 2)
        src = torch.randn(B, S, d_model)
        out = attn(query, ref, src, spatial_shapes, level_start)
        loss = out.pow(2).sum()
        optim.zero_grad()
        loss.backward()
        optim.step()

    assert torch.allclose(attn.sampling_offsets.weight, weight_init)
    assert torch.allclose(attn.sampling_offsets.bias, bias_init)


# ---------------------------------------------------------------------------
# Encoder-level: DeformableTransformerEncoder
# ---------------------------------------------------------------------------

def test_encoder_propagates_frozen_flag_to_every_layer():
    """Setting frozen_grid_offsets on the encoder must propagate to every
    layer's MSDeformableAttention instance.
    """
    enc = DeformableTransformerEncoder(
        in_channels_per_level=[32, 64, 128, 256],
        d_model=64, n_heads=4, n_points=2, n_layers=3,
        ffn_dim=128, dropout=0.0,
        frozen_grid_offsets=True,
    )
    assert enc.frozen_grid_offsets is True
    for i, layer in enumerate(enc.layers):
        assert layer.self_attn.frozen_grid_offsets is True, f'layer {i}'
        assert layer.self_attn.sampling_offsets.weight.requires_grad is False
        assert layer.self_attn.sampling_offsets.bias.requires_grad is False


def test_encoder_default_keeps_offsets_learnable():
    """Without the flag, every layer's sampling_offsets remains learnable."""
    enc = DeformableTransformerEncoder(
        in_channels_per_level=[32, 64], d_model=64, n_heads=4, n_points=2,
        n_layers=2, ffn_dim=128, dropout=0.0,
    )
    assert enc.frozen_grid_offsets is False
    for layer in enc.layers:
        assert layer.self_attn.frozen_grid_offsets is False
        assert layer.self_attn.sampling_offsets.weight.requires_grad is True


# ---------------------------------------------------------------------------
# Patchnet wiring: Ch 6 v1
# ---------------------------------------------------------------------------

def test_v1_default_does_not_freeze():
    """v1 default: deformable encoder offsets are learnable."""
    net = DeformableTransform_Quad_L2Net_ConfCFS()
    assert net.def_frozen_grid_offsets is False
    for layer in net.deformable_encoder.layers:
        assert layer.self_attn.sampling_offsets.weight.requires_grad is True


def test_v1_frozen_flag_propagates_through_every_layer():
    """v1 with def_frozen_grid_offsets=True: every layer is frozen."""
    net = DeformableTransform_Quad_L2Net_ConfCFS(def_frozen_grid_offsets=True)
    assert net.def_frozen_grid_offsets is True
    assert net.deformable_encoder.frozen_grid_offsets is True
    for layer in net.deformable_encoder.layers:
        assert layer.self_attn.frozen_grid_offsets is True
        assert layer.self_attn.sampling_offsets.weight.requires_grad is False
        assert layer.self_attn.sampling_offsets.bias.requires_grad is False


def test_v1_frozen_forward_shape_matches_default():
    """Forward output shapes / dtypes / norms match between frozen and unfrozen."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 64, 64)
    net_default = DeformableTransform_Quad_L2Net_ConfCFS()
    net_frozen = DeformableTransform_Quad_L2Net_ConfCFS(def_frozen_grid_offsets=True)
    out_d = net_default.forward_one(x)
    out_f = net_frozen.forward_one(x)
    for k in ['descriptors', 'reliability', 'repeatability']:
        assert out_d[k].shape == out_f[k].shape, f'mismatch on {k}'
        assert out_d[k].dtype == out_f[k].dtype, f'dtype on {k}'
    # Descriptors are L2-normalised in both cases
    desc_norm = out_f['descriptors'].pow(2).sum(dim=1).sqrt()
    assert torch.allclose(desc_norm, torch.ones_like(desc_norm), atol=1e-4)


def test_v1_frozen_param_count_matches_default():
    """Total parameter count is identical (frozen params still exist; they
    just don't update). Trainable param count drops by the size of the
    offsets weight + bias across every layer.
    """
    net_default = DeformableTransform_Quad_L2Net_ConfCFS()
    net_frozen = DeformableTransform_Quad_L2Net_ConfCFS(def_frozen_grid_offsets=True)

    n_total_d = sum(p.numel() for p in net_default.parameters())
    n_total_f = sum(p.numel() for p in net_frozen.parameters())
    assert n_total_d == n_total_f

    n_train_d = sum(p.numel() for p in net_default.parameters() if p.requires_grad)
    n_train_f = sum(p.numel() for p in net_frozen.parameters() if p.requires_grad)
    # Difference: across every layer, the offsets Linear is
    # in_features=def_d_model, out_features=n_heads*n_levels*n_points*2,
    # plus bias of size out_features. With defaults (def_d_model=128,
    # n_heads=8, n_layers=4, n_levels=4, n_points=8), each layer's frozen
    # tensors total 128*512 + 512 = 66048; 4 layers => 264192.
    expected_diff = 4 * (128 * (8 * 4 * 8 * 2) + (8 * 4 * 8 * 2))
    assert n_train_d - n_train_f == expected_diff, \
        f'expected diff {expected_diff}, got {n_train_d - n_train_f}'


# ---------------------------------------------------------------------------
# Patchnet wiring: Ch 6 v2
# ---------------------------------------------------------------------------

def test_v2_default_does_not_freeze():
    """v2 default: deformable refinement encoder offsets are learnable."""
    net = DeformableRefinedTransform_Quad_L2Net_ConfCFS(drop_path_rate=0.0)
    assert net.def_frozen_grid_offsets is False
    for layer in net.deformable_encoder.layers:
        assert layer.self_attn.sampling_offsets.weight.requires_grad is True


def test_v2_frozen_flag_propagates_through_every_layer():
    """v2 with def_frozen_grid_offsets=True: every layer of the deformable
    refinement encoder is frozen, MiT-B2 stack is unaffected.
    """
    net = DeformableRefinedTransform_Quad_L2Net_ConfCFS(
        def_frozen_grid_offsets=True, drop_path_rate=0.0,
    )
    assert net.def_frozen_grid_offsets is True
    assert net.deformable_encoder.frozen_grid_offsets is True
    for layer in net.deformable_encoder.layers:
        assert layer.self_attn.frozen_grid_offsets is True
        assert layer.self_attn.sampling_offsets.weight.requires_grad is False
        assert layer.self_attn.sampling_offsets.bias.requires_grad is False
    # MiT-B2 backbone (in self.layers) must NOT be frozen by this flag
    for stage in net.layers:
        for block in stage[1]:
            for p in block.parameters():
                assert p.requires_grad is True


def test_v2_frozen_forward_shape_matches_default():
    """v2 forward output is shape-compatible between frozen and default."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 64, 64)
    net_default = DeformableRefinedTransform_Quad_L2Net_ConfCFS(drop_path_rate=0.0)
    net_frozen = DeformableRefinedTransform_Quad_L2Net_ConfCFS(
        def_frozen_grid_offsets=True, drop_path_rate=0.0,
    )
    net_default.eval(); net_frozen.eval()
    with torch.no_grad():
        out_d = net_default.forward_one(x)
        out_f = net_frozen.forward_one(x)
    for k in ['descriptors', 'reliability', 'repeatability']:
        assert out_d[k].shape == out_f[k].shape, f'mismatch on {k}'


def test_v2_frozen_two_step_gradient_flow():
    """Across two forward+backward+optimizer steps, every requires_grad=True
    param of v2 receives non-zero gradient. Frozen offset params stay at
    grad=None throughout.
    """
    torch.manual_seed(0)
    net = DeformableRefinedTransform_Quad_L2Net_ConfCFS(
        def_frozen_grid_offsets=True, drop_path_rate=0.0,
    )
    trainable = [p for p in net.parameters() if p.requires_grad]
    optim = torch.optim.Adam(trainable, lr=1e-3)

    for step in range(2):
        x = torch.randn(1, 3, 64, 64)
        out = net.forward_one(x)
        # Include subpix_offsets so the subpix head also gets gradient
        loss = out['descriptors'].pow(2).sum() + \
               out['reliability'].pow(2).sum() + \
               out['repeatability'].pow(2).sum() + \
               out['subpix_offsets'].pow(2).sum()
        optim.zero_grad()
        loss.backward()
        optim.step()

    # After two optimizer steps, every trainable param should have received
    # gradient at least once. The inherited ``ops.*`` from Fast_Quad_L2Net
    # are dead weights — train.py freezes them via the
    # ``if name.startswith('ops.'): freeze`` loop and they don't appear in
    # the forward pass; we exclude them here for the same reason.
    for name, p in net.named_parameters():
        if p.requires_grad and not name.startswith('ops.'):
            assert p.grad is not None, f'no grad on trainable param {name}'

    # Frozen offset params: grad must be None
    for layer in net.deformable_encoder.layers:
        assert layer.self_attn.sampling_offsets.weight.grad is None
        assert layer.self_attn.sampling_offsets.bias.grad is None
