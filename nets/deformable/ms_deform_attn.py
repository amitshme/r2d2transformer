"""Multi-scale deformable attention (Deformable DETR, Zhu et al. 2021).

Pure-PyTorch implementation using ``F.grid_sample`` for the bilinear
sampling step. No CUDA extension is required, which makes the module
portable across machines but ~5-15x slower than the official MSDeformAttn
op for large feature maps. For typical training (batch=4, crop=384,
5 levels, 256 dim, 4 layers) this is acceptable.

Mathematical formulation
------------------------

For a query at normalised position p_q in [0, 1]^2, the multi-scale
deformable attention is

    MSDeformAttn(z_q, p_q, {x_l}) =
        sum_{m=1..M} W_m [
            sum_{l=1..L} sum_{k=1..K} A_{mlqk} * W'_m * x_l(phi_l(p_q) + Delta p_{mlqk})
        ]

where M = number of heads, L = number of feature levels, K = number of
sampling points per head per level, A_{mlqk} are softmax attention
weights summing to 1 across (l, k) for each (m, q), and Delta p_{mlqk}
are learnable sampling offsets in normalised image coordinates.

The attention weights and sampling offsets are computed by linear
projections from the query embedding z_q.
"""
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def multi_scale_deform_attn_torch(
    value: torch.Tensor,
    value_spatial_shapes: torch.Tensor,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
) -> torch.Tensor:
    """Pure-PyTorch implementation of MSDeformAttn forward.

    Args:
        value: ``[B, S, M, D]`` flattened multi-level value tokens
            (S = sum of level token counts, M = heads, D = head dim).
        value_spatial_shapes: ``[L, 2]`` long tensor giving (H_l, W_l)
            for each level.
        sampling_locations: ``[B, Q, M, L, K, 2]`` sampling points in the
            range ``[0, 1]`` (normalised image coordinates), x then y.
        attention_weights: ``[B, Q, M, L, K]`` softmax weights summing
            to 1 across the (L, K) dimensions for each (B, Q, M).

    Returns:
        ``[B, Q, M*D]`` aggregated query features.
    """
    B, S, M, D = value.shape
    _, Q, _, L, K, _ = sampling_locations.shape

    # Split the flat value buffer into per-level tensors
    value_list = value.split(
        [int(H * W) for H, W in value_spatial_shapes.tolist()], dim=1
    )

    # grid_sample expects locations in [-1, 1]
    sampling_grids = 2.0 * sampling_locations - 1.0
    output_per_level: List[torch.Tensor] = []
    for lvl, (H_l, W_l) in enumerate(value_spatial_shapes.tolist()):
        # value_list[lvl]: [B, H_l*W_l, M, D] -> [B, M, D, H_l, W_l]
        value_l = (
            value_list[lvl]
            .flatten(2)                         # [B, H_l*W_l, M*D]
            .transpose(1, 2)                    # [B, M*D, H_l*W_l]
            .reshape(B * M, D, int(H_l), int(W_l))
        )

        # sampling_grids[:, :, :, lvl]: [B, Q, M, K, 2]
        grid_l = (
            sampling_grids[:, :, :, lvl]
            .transpose(1, 2)                    # [B, M, Q, K, 2]
            .reshape(B * M, Q, K, 2)
        )

        # F.grid_sample needs [B*M, D, Q, K]
        sampled = F.grid_sample(
            value_l, grid_l, mode='bilinear',
            padding_mode='zeros', align_corners=False,
        )                                       # [B*M, D, Q, K]
        output_per_level.append(sampled)

    # Stack across levels ([B*M, D, Q, K, L]) and swap the trailing axes to
    # [B*M, D, Q, L, K] so they line up with the (L, K) slot order of the
    # attention weights.
    #
    # Fixed 2026-08-11: the previous code reshaped the weights from
    # [.., L, K] to [.., K, L] — a reshape relabels axes instead of
    # transposing them, so weight slot (l, k) multiplied the sample from a
    # different (level, point) pair. This was a fixed slot permutation that
    # a zero-initialised attention_weights linear absorbs exactly, so
    # trained-from-scratch results were unaffected — but checkpoints trained
    # BEFORE this fix learned rows adapted to the old slot order. To
    # evaluate such a checkpoint with this code, permute the rows of
    # attention_weights.weight/.bias per head: new[l*K + k] = old[k*L + l].
    output = torch.stack(output_per_level, dim=-1).permute(0, 1, 2, 4, 3)

    # Attention weights: [B, Q, M, L, K] -> [B*M, 1, Q, L, K]
    weights = (
        attention_weights
        .permute(0, 2, 1, 3, 4)                 # [B, M, Q, L, K]
        .reshape(B * M, 1, Q, L, K)
    )
    # output [B*M, D, Q, L, K] * weights [B*M, 1, Q, L, K] -> sum over (L, K)
    output = (output * weights).sum(dim=(-2, -1))
    # output: [B*M, D, Q] -> [B, M, D, Q] -> [B, Q, M*D]
    return (
        output
        .reshape(B, M, D, Q)
        .permute(0, 3, 1, 2)
        .reshape(B, Q, M * D)
        .contiguous()
    )


class MSDeformableAttention(nn.Module):
    """Multi-scale deformable attention module.

    Args:
        d_model: model dimension. Must be divisible by ``n_heads``.
        n_heads: number of attention heads.
        n_levels: number of feature pyramid levels.
        n_points: number of sampling points per head per level.
        dropout: dropout applied to the output projection.
        frozen_grid_offsets: if True, the ``sampling_offsets`` linear is
            held at its Deformable DETR initialisation (weight = 0,
            bias = polar grid) with ``requires_grad=False`` on both
            tensors. Sampling locations are then a fixed polar grid
            around each query's reference point, independent of query
            content. Used by Chapter 6's frozen-grid-offsets ablation
            to test whether the learnable per-query sampling pattern
            is the source of the overfitting trajectory observed in
            Ch 6 v1 / v2 under R2D2 supervision.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_levels: int = 5,
        n_points: int = 8,
        dropout: float = 0.0,
        frozen_grid_offsets: bool = False,
    ):
        super().__init__()
        assert d_model % n_heads == 0, 'd_model must be divisible by n_heads'
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_levels = n_levels
        self.n_points = n_points
        self.head_dim = d_model // n_heads
        self.frozen_grid_offsets = frozen_grid_offsets

        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        # Initialise sampling offsets so each head starts attending to a
        # uniform polar grid around the reference point. This matches
        # Deformable DETR's reference implementation.
        nn.init.zeros_(self.sampling_offsets.weight)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * torch.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], dim=-1)
        grid_init = (
            grid_init / grid_init.abs().max(dim=-1, keepdim=True).values
        ).view(self.n_heads, 1, 1, 2).repeat(1, self.n_levels, self.n_points, 1)
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= (i + 1)
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))

        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.zeros_(self.value_proj.bias)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

        if self.frozen_grid_offsets:
            self.sampling_offsets.weight.requires_grad_(False)
            self.sampling_offsets.bias.requires_grad_(False)

    def forward(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        input_flatten: torch.Tensor,
        input_spatial_shapes: torch.Tensor,
        input_level_start_index: torch.Tensor,
    ) -> torch.Tensor:
        """Run multi-scale deformable attention.

        Args:
            query: ``[B, Q, d_model]`` query tokens.
            reference_points: ``[B, Q, n_levels, 2]`` per-level reference
                points in normalised coordinates ``[0, 1]``.
            input_flatten: ``[B, S, d_model]`` flattened multi-level
                value tokens (S = sum over levels of H_l * W_l).
            input_spatial_shapes: ``[n_levels, 2]`` (H_l, W_l) per level.
            input_level_start_index: ``[n_levels]`` start index of each
                level in the flat ``input_flatten`` tensor (kept for
                API compatibility; not used by the pure-PyTorch path).

        Returns:
            ``[B, Q, d_model]`` updated query features.
        """
        B, Q, _ = query.shape
        _, S, _ = input_flatten.shape

        value = self.value_proj(input_flatten)
        value = value.view(B, S, self.n_heads, self.head_dim)

        sampling_offsets = self.sampling_offsets(query).view(
            B, Q, self.n_heads, self.n_levels, self.n_points, 2
        )
        attention_weights = self.attention_weights(query).view(
            B, Q, self.n_heads, self.n_levels * self.n_points
        )
        attention_weights = F.softmax(attention_weights, dim=-1).view(
            B, Q, self.n_heads, self.n_levels, self.n_points
        )

        # Convert offsets from "pixels" to normalised [0, 1] coords by
        # dividing by the per-level spatial extent. ref_pts already in [0,1].
        # input_spatial_shapes: [L, 2] in (H, W). We want to divide x by W
        # and y by H.
        wh = input_spatial_shapes.flip(-1).to(query.dtype)  # (W, H) per level
        sampling_locations = (
            reference_points[:, :, None, :, None, :]
            + sampling_offsets / wh[None, None, None, :, None, :]
        )

        output = multi_scale_deform_attn_torch(
            value, input_spatial_shapes, sampling_locations, attention_weights
        )
        output = self.output_proj(output)
        return self.dropout(output)
