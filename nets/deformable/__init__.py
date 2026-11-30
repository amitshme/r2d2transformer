"""Multi-scale deformable transformer encoder.

Ported from idea1-deformable-epipolar/models/deformable/ on 2026-04-29
for use as the backbone attention mechanism in Chapter 6's
DeformableTransform_Quad_L2Net_ConfCFS. Pure-PyTorch implementation
using F.grid_sample for the bilinear sampling step; no CUDA extension
or mmcv dependency required.
"""
from .ms_deform_attn import MSDeformableAttention, multi_scale_deform_attn_torch
from .encoder import DeformableTransformerEncoder, DeformableEncoderLayer
from .position_encoding import PositionEmbeddingSine, LevelEmbedding
