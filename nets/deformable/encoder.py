"""Deformable Transformer Encoder.

Stacks ``n_layers`` self-attention blocks, each using
:class:`MSDeformableAttention` to attend across all pyramid levels at
once. Reference points are constructed once per forward pass and reused
across all layers.
"""
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ms_deform_attn import MSDeformableAttention
from .position_encoding import LevelEmbedding, PositionEmbeddingSine


class DeformableEncoderLayer(nn.Module):
    """Self-attention block: norm -> deformable attn -> norm -> FFN."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_levels: int = 5,
        n_points: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        frozen_grid_offsets: bool = False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.self_attn = MSDeformableAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_levels=n_levels,
            n_points=n_points,
            dropout=dropout,
            frozen_grid_offsets=frozen_grid_offsets,
        )
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        src: torch.Tensor,
        pos: torch.Tensor,
        reference_points: torch.Tensor,
        spatial_shapes: torch.Tensor,
        level_start_index: torch.Tensor,
    ) -> torch.Tensor:
        # Pre-norm self-attention with positional bias added to the query
        q = self.self_attn(
            query=self.norm1(src) + pos,
            reference_points=reference_points,
            input_flatten=src,
            input_spatial_shapes=spatial_shapes,
            input_level_start_index=level_start_index,
        )
        src = src + q
        # Pre-norm FFN
        src = src + self.ffn(self.norm2(src))
        return src


class DeformableTransformerEncoder(nn.Module):
    """Stack of ``n_layers`` :class:`DeformableEncoderLayer` blocks.

    The forward pass takes a list of multi-level NCHW feature maps,
    flattens and projects them to ``d_model`` channels, runs the
    deformable encoder, and returns a list of NCHW feature maps with
    the same shapes as the input.
    """

    def __init__(
        self,
        in_channels_per_level: List[int],
        d_model: int = 256,
        n_heads: int = 8,
        n_points: int = 8,
        n_layers: int = 4,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        use_pos_enc: bool = True,
        frozen_grid_offsets: bool = False,
    ):
        super().__init__()
        self.n_levels = len(in_channels_per_level)
        self.d_model = d_model
        self.use_pos_enc = use_pos_enc
        self.frozen_grid_offsets = frozen_grid_offsets

        # Input projections to bring all levels to a common channel count.
        self.input_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, d_model, kernel_size=1),
                nn.GroupNorm(32, d_model),
            )
            for c in in_channels_per_level
        ])

        # Layers
        self.layers = nn.ModuleList([
            DeformableEncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                n_levels=self.n_levels,
                n_points=n_points,
                ffn_dim=ffn_dim,
                dropout=dropout,
                frozen_grid_offsets=frozen_grid_offsets,
            )
            for _ in range(n_layers)
        ])

        self.position_encoding = PositionEmbeddingSine(d_model // 2)
        self.level_embed = LevelEmbedding(self.n_levels, d_model)

    @staticmethod
    def _build_reference_points(spatial_shapes: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Each token uses its own pixel coordinate (normalised to [0, 1])
        as its reference point, repeated across all levels.

        Returns ``[1, S, n_levels, 2]`` where S = sum of H_l * W_l.
        """
        ref_list = []
        L = spatial_shapes.shape[0]
        for lvl in range(L):
            H, W = int(spatial_shapes[lvl, 0]), int(spatial_shapes[lvl, 1])
            ys = (torch.arange(H, device=device, dtype=dtype) + 0.5) / H
            xs = (torch.arange(W, device=device, dtype=dtype) + 0.5) / W
            gy, gx = torch.meshgrid(ys, xs, indexing='ij')
            ref = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # [H*W, 2]
            ref_list.append(ref)
        ref = torch.cat(ref_list, dim=0)  # [S, 2]
        return ref[None, :, None, :].repeat(1, 1, L, 1)

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """Run the deformable encoder over a list of multi-level features.

        Args:
            features: list of NCHW feature maps, one per pyramid level,
                with channel counts matching the ``in_channels_per_level``
                given at construction time.

        Returns:
            List of NCHW feature maps with the same shapes as ``features``
            but with ``d_model`` channels.
        """
        assert len(features) == self.n_levels
        device = features[0].device
        dtype = features[0].dtype

        # Project each level to d_model channels and remember its shape
        projected: List[torch.Tensor] = []
        spatial_shapes_list = []
        for lvl, feat in enumerate(features):
            x = self.input_projs[lvl](feat)
            projected.append(x)
            spatial_shapes_list.append((x.shape[2], x.shape[3]))

        spatial_shapes = torch.tensor(spatial_shapes_list, device=device, dtype=torch.long)
        level_start_index = torch.cat([
            spatial_shapes.new_zeros((1,)),
            spatial_shapes.prod(1).cumsum(0)[:-1],
        ])

        # Flatten + add positional encoding + level embedding
        src_flat_list: List[torch.Tensor] = []
        pos_flat_list: List[torch.Tensor] = []
        for lvl, x in enumerate(projected):
            B, C, H, W = x.shape
            src_l = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
            src_flat_list.append(src_l)
            if self.use_pos_enc:
                pos_l = self.position_encoding(H, W, device, dtype)  # [1, H*W, C]
                pos_l = pos_l + self.level_embed(lvl)
            else:
                pos_l = torch.zeros_like(src_l)
                pos_l = pos_l + self.level_embed(lvl)
            pos_flat_list.append(pos_l.expand(B, -1, -1))
        src = torch.cat(src_flat_list, dim=1)
        pos = torch.cat(pos_flat_list, dim=1)

        reference_points = self._build_reference_points(spatial_shapes, device, dtype)
        reference_points = reference_points.expand(src.shape[0], -1, -1, -1)

        for layer in self.layers:
            src = layer(src, pos, reference_points, spatial_shapes, level_start_index)

        # Split src back into per-level feature maps and reshape to NCHW
        out_feats: List[torch.Tensor] = []
        offset = 0
        for lvl, (H, W) in enumerate(spatial_shapes_list):
            n = H * W
            chunk = src[:, offset : offset + n]
            offset += n
            out_feats.append(
                chunk.transpose(1, 2).reshape(src.shape[0], self.d_model, H, W)
            )
        return out_feats
