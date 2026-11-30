"""Epipolar loss for R2D2 training (corrected implementation).

This loss replaces R2D2's optical-flow-based ReliabilityLoss with a weaker
form of supervision: the epipolar constraint between image pairs with known
relative camera poses.

For a query pixel x1 in image 1, the network produces a soft correspondence
xhat2 in image 2 via a differentiable softmax-weighted matching layer. The
loss is the squared perpendicular distance from xhat2 to the ground-truth
epipolar line F x1, where F is the fundamental matrix derived from the known
relative camera pose:

    F = K2^-T [t]_x R K1^-1

The loss requires the data pipeline to provide F (or equivalently the
poses R, t and intrinsics K1, K2) per image pair. See datasets/megadepth.py
for an example dataloader that supplies this information.

This module is fully differentiable end-to-end. Gradients flow from the
epipolar distance back through the soft correspondence to the descriptor
network. There is no SIFT, no OpenCV, no NumPy round-trip.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Geometry helpers
# ============================================================

def skew_symmetric(t):
    """Build a [B, 3, 3] skew-symmetric matrix from a [B, 3] translation."""
    B = t.shape[0]
    zero = torch.zeros(B, device=t.device, dtype=t.dtype)
    tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
    return torch.stack([
        torch.stack([zero, -tz,  ty], dim=-1),
        torch.stack([  tz, zero, -tx], dim=-1),
        torch.stack([ -ty,  tx, zero], dim=-1),
    ], dim=-2)  # [B, 3, 3]


def fundamental_from_pose(R, t, K1, K2):
    """Compute the fundamental matrix F = K2^-T [t]_x R K1^-1.

    Args:
        R: [B, 3, 3] relative rotation (frame 1 -> frame 2)
        t: [B, 3]    relative translation (frame 1 -> frame 2)
        K1, K2: [B, 3, 3] camera intrinsics for image 1 and image 2

    Returns:
        F: [B, 3, 3] fundamental matrix in pixel coordinates.
           Satisfies x2^T F x1 = 0 for true correspondences x1, x2.
    """
    Tx = skew_symmetric(t)                              # [B, 3, 3]
    E  = Tx @ R                                         # [B, 3, 3] essential matrix
    K2_inv_T = torch.linalg.inv(K2).transpose(-2, -1)   # [B, 3, 3]
    K1_inv   = torch.linalg.inv(K1)                     # [B, 3, 3]
    return K2_inv_T @ E @ K1_inv                        # [B, 3, 3]


def epipolar_distance_sq(points2, F_x1, eps=1e-8):
    """Squared perpendicular distance from points2 to the epipolar lines F x1.

    Args:
        points2: [B, N, 2] candidate match locations in image 2 (pixel coords)
        F_x1:    [B, N, 3] epipolar line coefficients (a, b, c) per query

    Returns:
        d2: [B, N] squared perpendicular distances in pixel^2 units.
    """
    a, b, c = F_x1[..., 0], F_x1[..., 1], F_x1[..., 2]
    u, v = points2[..., 0], points2[..., 1]
    num = a * u + b * v + c
    denom = a * a + b * b + eps  # avoid division by zero at the epipole
    return (num * num) / denom


# ============================================================
# Differentiable matching
# ============================================================

def sample_descriptors(desc, points):
    """Bilinearly sample dense feature maps at given pixel coordinates.

    Args:
        desc:   [B, C, H, W] dense descriptor (or reliability) map
        points: [B, N, 2] (x, y) pixel coordinates

    Returns:
        sampled: [B, N, C] features at the requested points. NOT L2 normalized
                 (caller normalizes if needed).
    """
    B, C, H, W = desc.shape
    # Convert pixel coords to grid_sample's normalized [-1, 1] frame.
    # align_corners=True so that pixel (0, 0) maps to (-1, -1) and (W-1, H-1)
    # maps to (1, 1).
    x = 2.0 * points[..., 0] / max(W - 1, 1) - 1.0
    y = 2.0 * points[..., 1] / max(H - 1, 1) - 1.0
    grid = torch.stack([x, y], dim=-1).unsqueeze(2)     # [B, N, 1, 2]
    sampled = F.grid_sample(desc, grid, mode='bilinear',
                            padding_mode='border', align_corners=True)
    # sampled: [B, C, N, 1] -> [B, N, C]
    return sampled.squeeze(-1).transpose(1, 2)


def soft_correspondence(desc1_at_query, desc2, temperature=0.1):
    """Compute soft correspondence locations in image 2 for queries in image 1.

    For each query, we compute a softmax-weighted sum of all pixel coordinates
    in image 2, weighted by the cosine similarity between the query descriptor
    and each pixel's descriptor. This is fully differentiable wrt both inputs.

    Args:
        desc1_at_query: [B, N, C] L2-normalized descriptors at query points
        desc2:          [B, C, H, W] dense descriptor map for image 2
        temperature:    softmax temperature; lower = sharper assignment

    Returns:
        soft_xy: [B, N, 2] expected (x, y) location of each query's match in
                 image 2, in pixel coordinates.
    """
    B, C, H, W = desc2.shape

    # L2 normalize image-2 descriptors per pixel
    desc2_flat = desc2.flatten(2)                       # [B, C, H*W]
    desc2_flat = F.normalize(desc2_flat, p=2, dim=1)

    # Cosine similarity between each query and every pixel in image 2
    sim = torch.bmm(desc1_at_query, desc2_flat) / temperature  # [B, N, H*W]
    prob = F.softmax(sim, dim=-1)                              # [B, N, H*W]

    # Pixel coordinate grid for image 2 in (x, y) order
    ys, xs = torch.meshgrid(
        torch.arange(H, device=desc2.device, dtype=desc2.dtype),
        torch.arange(W, device=desc2.device, dtype=desc2.dtype),
        indexing='ij',
    )
    coords = torch.stack([xs.flatten(), ys.flatten()], dim=-1)  # [H*W, 2]

    # Expected location: sum over pixels of (prob * coord)
    soft_xy = torch.einsum('bnk,kc->bnc', prob, coords)         # [B, N, 2]
    return soft_xy


# ============================================================
# EpipolarLoss module (drops into R2D2's MultiLoss framework)
# ============================================================

class EpipolarLoss(nn.Module):
    """Epipolar loss for R2D2-style training from camera poses.

    Replaces R2D2's ReliabilityLoss in the MultiLoss formulation. Sample
    query points on a regular grid in image 1, look up their descriptors,
    compute soft correspondences in image 2, and penalise the squared
    perpendicular distance from those soft correspondences to the
    ground-truth epipolar lines.

    Args:
        n_query:      target number of query points per image (will be rounded
                      to a perfect square for the regular grid).
        temperature:  softmax temperature for the soft matching layer.
        kappa:        reliability "opt-out" penalty (R2D2's base value).
                      Set to None to disable reliability modulation entirely.
        max_distance: clamp epipolar distance to this many pixels to prevent
                      outliers from dominating the loss. Set to None to disable.
        border:       skip query points within this many pixels of the image
                      border (which are unreliable due to padding).
    """
    def __init__(self, n_query=512, temperature=0.1, kappa=0.5,
                 max_distance=64.0, border=16):
        super().__init__()
        self.name = 'epipolar'
        self.n_query = n_query
        self.temperature = temperature
        self.kappa = kappa
        self.max_distance = max_distance
        self.border = border
        self._missing_F_warned = False

    def _sample_query_grid(self, H, W, device, dtype):
        """Pick approximately n_query query points on a regular grid inside (H, W),
        excluding the image border."""
        n = max(int(round(self.n_query ** 0.5)), 2)
        b = self.border
        ys = torch.linspace(b, H - 1 - b, n, device=device, dtype=dtype)
        xs = torch.linspace(b, W - 1 - b, n, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        return torch.stack([gx.flatten(), gy.flatten()], dim=-1)  # [n*n, 2]

    def forward(self, descriptors=None, reliability=None, F=None, **kw):
        """Compute the epipolar loss.

        Expected variables (passed via **kwargs from MultiLoss):
            descriptors: list of two [B, C, H, W] dense descriptor maps
            reliability: list of two [B, 1, H, W] reliability maps (optional)
            F:           [B, 3, 3] fundamental matrices for the pairs

        If F is not present in the batch (e.g. when training on a dataset
        that does not provide camera poses), the loss returns zero so that
        the rest of the MultiLoss can still train normally. A warning is
        printed once.

        Returns:
            scalar loss tensor.
        """
        assert descriptors is not None and len(descriptors) == 2, \
            "EpipolarLoss expects descriptors=[d1, d2]"

        if F is None:
            if not self._missing_F_warned:
                import sys
                print(
                    "[EpipolarLoss] WARNING: F not present in batch; "
                    "skipping epipolar term. Add a pose-aware dataset "
                    "(e.g. M = MegaDepth) to --train-data to enable it.",
                    file=sys.stderr,
                )
                self._missing_F_warned = True
            d1 = descriptors[0]
            return d1.sum() * 0.0   # zero scalar that preserves the grad graph

        d1, d2 = descriptors[0], descriptors[1]
        B, C, H, W = d1.shape
        device, dtype = d1.device, d1.dtype

        # 1. Sample query points on a regular grid in image 1
        query_xy = self._sample_query_grid(H, W, device, dtype)   # [N, 2]
        query_xy = query_xy.unsqueeze(0).expand(B, -1, -1)        # [B, N, 2]

        # 2. Sample descriptors at those query points (and L2 normalize)
        d1_q = sample_descriptors(d1, query_xy)                   # [B, N, C]
        d1_q = torch.nn.functional.normalize(d1_q, p=2, dim=-1)

        # 3. Compute soft correspondence in image 2
        soft_xy = soft_correspondence(d1_q, d2, temperature=self.temperature)  # [B, N, 2]

        # 4. Compute epipolar lines F x1 in image 2 frame
        ones = torch.ones(B, query_xy.shape[1], 1, device=device, dtype=dtype)
        x1_h = torch.cat([query_xy, ones], dim=-1)                # [B, N, 3]
        # Apply F to each homogeneous query point: F x1 -> line in image 2
        F_x1 = torch.einsum('bij,bnj->bni', F, x1_h)              # [B, N, 3]

        # 5. Squared epipolar distance, optionally clamped
        d2_dist = epipolar_distance_sq(soft_xy, F_x1)             # [B, N]
        if self.max_distance is not None:
            d2_dist = torch.clamp(d2_dist, max=self.max_distance ** 2)

        # 6. Optional reliability modulation (R2D2-style "opt-out")
        if self.kappa is not None and reliability is not None and len(reliability) > 0:
            r1 = sample_descriptors(reliability[0], query_xy).squeeze(-1)  # [B, N]
            r1 = r1.clamp(0.0, 1.0)
            loss = r1 * d2_dist + (1.0 - r1) * (self.kappa ** 2) * (self.max_distance ** 2 if self.max_distance else 1.0)
        else:
            loss = d2_dist

        return loss.mean()


# ============================================================
# Backwards compatibility shim
# ============================================================
# Some older configs may still import EpiLoss; alias to EpipolarLoss so
# imports do not break. The forward signature is the same.
EpiLoss = EpipolarLoss
