"""Focal loss on coarse dual-softmax matches (Chapter 6 Phase 2d).

LoFTR-family supervision (Sun et al. 2021, Eq. 5) adapted to the R2D2
training framework. Unlike idea2-token-merging (where a matcher head
outputs a confidence matrix directly), the R2D2 networks output dense
full-resolution descriptor maps, so this loss builds the coarse
confidence matrix itself:

  1. Average-pool both descriptor maps to a coarse grid
     (stride ``coarse_stride``, LoFTR convention 8) and re-L2-normalise.
  2. Dual-softmax over the all-pairs cosine similarity matrix
     (temperature-scaled) -> Pc in [0, 1], shape [B, M, M].
  3. Ground-truth coarse matches come from the dense ``aflow`` tensor
     sampled at coarse cell centres and quantised to the coarse grid of
     image 2. Invalid flow (NaN, R2D2 convention) yields no positive.
  4. Focal cross-entropy: positives pulled to Pc -> 1, all other cells
     pushed to Pc -> 0.

For every ground-truth match (i*, j*):

    L_pos = -alpha * (1 - Pc[i*, j*])^gamma * log(Pc[i*, j*])

For every (i, j) with no ground-truth match:

    L_neg = -alpha * Pc[i, j]^gamma * log(1 - Pc[i, j])

Total = mean(L_pos over positives) + mean(L_neg over negatives).

Ported from idea2-token-merging/losses/coarse_loss.py (the validity mask
is derived from ``isfinite(aflow)`` here instead of a separate tensor).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def aflow_to_coarse_match_indices(aflow, hw_coarse, coarse_stride):
    """Sample ``aflow`` at coarse cell centres and quantise to coarse cells.

    Shared by ``FocalCoarseLoss`` (which scatters these into a match mask)
    and ``FineWindowLoss`` (which uses the cell centres and the raw sampled
    coordinates to build sub-pixel regression targets). Splitting this out
    keeps one ground-truth derivation and one cell-centre convention across
    both losses -- see the centre-convention note in ``fine_window_loss``.

    Args:
        aflow: [B, 2, H, W] flow, channel order (x, y);
               aflow[b, :, y, x] == (x2, y2) is the image-2 pixel that
               image-1 pixel (x, y) maps to. NaN marks invalid pixels.
        hw_coarse: (H_c, W_c) coarse grid spatial dims.
        coarse_stride: stride between adjacent coarse cells in pixels.

    Returns:
        dict with
          'j_idx'     [B, M] long  -- flattened image-2 cell index per source cell
          'keep'      [B, M] bool  -- flow finite AND target cell in bounds
          'sampled_x' [B, M] float -- image-2 x at the cell centre (NaN -> -1)
          'sampled_y' [B, M] float -- image-2 y at the cell centre (NaN -> -1)
          'centre_x'  [M]   long   -- image-1 cell-centre x, clamped in bounds
          'centre_y'  [M]   long   -- image-1 cell-centre y, clamped in bounds
        At positions where 'keep' is True the sampled coordinates are the
        original (finite) flow values.
    """
    B = aflow.shape[0]
    Hc, Wc = hw_coarse
    device = aflow.device

    # Cell centre in image-pixel coordinates.
    half = coarse_stride // 2
    yy, xx = torch.meshgrid(
        torch.arange(Hc, device=device) * coarse_stride + half,
        torch.arange(Wc, device=device) * coarse_stride + half,
        indexing='ij')
    H_img, W_img = aflow.shape[-2:]
    xx = xx.clamp(0, W_img - 1).long()
    yy = yy.clamp(0, H_img - 1).long()

    # Sample aflow at every coarse cell centre.
    flat_idx = (yy * W_img + xx).view(-1)  # [M]
    aflow_flat = aflow.view(B, 2, -1)
    sampled_x = aflow_flat[:, 0].gather(1, flat_idx[None].expand(B, -1))  # [B, M]
    sampled_y = aflow_flat[:, 1].gather(1, flat_idx[None].expand(B, -1))
    sampled_v = torch.isfinite(sampled_x) & torch.isfinite(sampled_y)

    # NaN-safe: replace invalid coords before integer ops.
    sampled_x = torch.nan_to_num(sampled_x, nan=-1.0)
    sampled_y = torch.nan_to_num(sampled_y, nan=-1.0)

    # Map sampled pixel coordinates to coarse cells in image 2.
    j_x = (sampled_x / coarse_stride).floor().long()
    j_y = (sampled_y / coarse_stride).floor().long()
    in_bounds = (j_x >= 0) & (j_x < Wc) & (j_y >= 0) & (j_y < Hc)
    keep = sampled_v & in_bounds
    j_idx = j_y.clamp(0, Hc - 1) * Wc + j_x.clamp(0, Wc - 1)  # [B, M]

    return dict(j_idx=j_idx, keep=keep,
                sampled_x=sampled_x, sampled_y=sampled_y,
                centre_x=xx.reshape(-1), centre_y=yy.reshape(-1))


def aflow_to_coarse_match_mask(aflow, hw_coarse, coarse_stride):
    """Convert dense pixel-grid flow to a coarse ground-truth match mask.

    Thin wrapper over :func:`aflow_to_coarse_match_indices`; see there for
    the argument semantics.

    Returns:
        [B, H_c * W_c, H_c * W_c] bool tensor; True at ground-truth
        match positions.
    """
    B = aflow.shape[0]
    Hc, Wc = hw_coarse
    M = Hc * Wc
    device = aflow.device

    gt = aflow_to_coarse_match_indices(aflow, hw_coarse, coarse_stride)
    keep, j_idx = gt['keep'], gt['j_idx']

    mask = torch.zeros(B, M, M, dtype=torch.bool, device=device)
    i_idx = torch.arange(M, device=device)[None].expand(B, -1)
    b_idx = torch.arange(B, device=device)[:, None].expand(-1, M)
    if keep.any():
        mask[b_idx[keep], i_idx[keep], j_idx[keep]] = True
    return mask


class FocalCoarseLoss (nn.Module):
    """LoFTR-style focal loss on a coarse dual-softmax confidence matrix
    built from the network's dense descriptor maps.

    Args:
        alpha:         focal alpha for the positive term.
        alpha_neg:     focal alpha for the negative term (default = alpha).
        gamma:         focal focusing exponent.
        temperature:   dual-softmax temperature on cosine similarities.
        coarse_stride: coarse grid stride in pixels (8 = LoFTR convention).
        eps:           clamp on Pc to avoid log(0).
    """

    def __init__(self, alpha=0.25, alpha_neg=None, gamma=2.0,
                 temperature=0.1, coarse_stride=8, eps=1e-6):
        nn.Module.__init__(self)
        self.alpha = alpha
        self.alpha_neg = alpha if alpha_neg is None else alpha_neg
        self.gamma = gamma
        self.temperature = temperature
        self.coarse_stride = coarse_stride
        self.eps = eps
        self.name = 'fcoarse'

    def _pool(self, desc):
        # [B, D, H, W] -> [B, D, Hc, Wc], re-normalised so pooled cells
        # are unit vectors again (average of unit vectors is not).
        pooled = F.avg_pool2d(desc, self.coarse_stride, self.coarse_stride)
        return F.normalize(pooled, p=2, dim=1)

    def forward(self, descriptors, aflow, **kw):
        desc1, desc2 = descriptors      # each [B, D, H, W]
        d1 = self._pool(desc1)
        d2 = self._pool(desc2)
        B, D, Hc, Wc = d1.shape
        M = Hc * Wc

        # Dual-softmax confidence matrix (LoFTR Eq. 4).
        sim = torch.einsum('bdm,bdn->bmn',
                           d1.view(B, D, M), d2.view(B, D, M)) / self.temperature
        Pc = F.softmax(sim, dim=1) * F.softmax(sim, dim=2)
        Pc = Pc.clamp(self.eps, 1 - self.eps)

        gt = aflow_to_coarse_match_mask(aflow, (Hc, Wc), self.coarse_stride)

        pos = gt
        neg = ~gt
        n_pos = pos.sum().clamp_min(1).float()
        n_neg = neg.sum().clamp_min(1).float()

        L_pos = -self.alpha * (1 - Pc) ** self.gamma * Pc.log()
        L_neg = -self.alpha_neg * Pc ** self.gamma * (1 - Pc).log()

        loss = (L_pos * pos.float()).sum() / n_pos \
             + (L_neg * neg.float()).sum() / n_neg
        return loss
