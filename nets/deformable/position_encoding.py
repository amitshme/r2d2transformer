"""2D sinusoidal position encoding plus learnable per-level embeddings."""
import math

import torch
import torch.nn as nn


class PositionEmbeddingSine(nn.Module):
    """Sine/cosine position encoding from "Attention Is All You Need",
    extended to 2D as in DETR.
    """

    def __init__(self, num_pos_feats: int = 128, temperature: int = 10000, normalize: bool = True):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 2.0 * math.pi

    def forward(self, h: int, w: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Return ``[1, h*w, 2*num_pos_feats]`` positional encodings."""
        y_embed = torch.arange(h, device=device, dtype=dtype) + 1.0
        x_embed = torch.arange(w, device=device, dtype=dtype) + 1.0
        if self.normalize:
            y_embed = y_embed / (h + 1e-6) * self.scale
            x_embed = x_embed / (w + 1e-6) * self.scale

        dim_t = torch.arange(self.num_pos_feats, device=device, dtype=dtype)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, None] / dim_t  # [w, num_pos_feats]
        pos_y = y_embed[:, None] / dim_t  # [h, num_pos_feats]
        pos_x = torch.stack((pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=2).flatten(1)
        pos_y = torch.stack((pos_y[:, 0::2].sin(), pos_y[:, 1::2].cos()), dim=2).flatten(1)

        # Outer broadcast to (h, w, 2 * num_pos_feats)
        pos = torch.zeros(h, w, 2 * self.num_pos_feats, device=device, dtype=dtype)
        pos[:, :, : self.num_pos_feats] = pos_y[:, None, :]
        pos[:, :, self.num_pos_feats:] = pos_x[None, :, :]
        return pos.flatten(0, 1).unsqueeze(0)  # [1, h*w, 2*num_pos_feats]


class LevelEmbedding(nn.Module):
    """A learned vector per pyramid level, broadcast to every token."""

    def __init__(self, n_levels: int, d_model: int):
        super().__init__()
        self.embed = nn.Parameter(torch.zeros(n_levels, d_model))
        nn.init.normal_(self.embed, std=0.02)

    def forward(self, level: int) -> torch.Tensor:
        return self.embed[level]
