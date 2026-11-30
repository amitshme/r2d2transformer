"""Fine-window sub-pixel descriptor loss (Chapter 6, Phase 2d follow-up "E2").

Phase 2d established that ``FocalCoarseLoss`` teaches the descriptor map real
cross-view correspondence, but only at the stride-8 granularity it supervises:
HPatches MMA recovers to 85% of the w1-margin0.1 bar at a 10-pixel threshold
while reaching only 52% at 1 pixel, and MegaDepth-1500 pose AUC lands at 25%
of bar because stride-8 quantisation is a *systematic* error that biases
essential-matrix estimation instead of averaging out across correspondences.

This loss supplies the missing sub-cell signal, using the LoFTR / Efficient-
LoFTR fine stage (ported from ``idea2-token-merging/models/matcher/fine_module.py``
and ``idea2-token-merging/losses/fine_loss.py``):

  1. Take each ground-truth coarse cell pair (i, j) -- the same GT that
     ``FocalCoarseLoss`` builds, shared via ``aflow_to_coarse_match_indices``.
  2. Gather the descriptor at cell i's centre in image 1, and a
     ``window x window`` patch of descriptors around cell j's centre in image 2.
  3. Correlate, softmax, take the expectation -> a sub-pixel offset.
  4. Regress that offset onto ``aflow(centre_i) - centre_j`` with a masked L2.

Why this is not another sub-pixel head
--------------------------------------
``SubPixelLocLoss`` and the ``subpix`` conv head failed in Exp 2, Exp 3a,
Exp 3b and again in Phase 2d, flatlining at ~0.167 -- the variance of the
target distribution. That head predicts (dx, dy) from *one* image's features
at *one* location, so it has no input that disambiguates the sign of the
offset; the L2-optimal constant output is zero, and zero is what it learned.

The offset here is produced by *comparing the two images*. The only way to
reduce this loss is to sharpen the correlation peak at the correct location,
which pushes gradient back into the full-resolution descriptor map. That is
the signal average-pooling to stride 8 destroys.

The refinement operator is PARAMETER-FREE (a constant offset buffer is its
only state), so this is a pure loss addition: no architecture change, no
checkpoint-format change, no ``param_groups`` routing, and nothing to disable
at extraction time.

Deviations from the idea2 source, each load-bearing at this stride ratio
-----------------------------------------------------------------------
  * ``temperature`` defaults to 0.1, not 1.0. idea2's fine features are not
    L2-normalised; R2D2 descriptors are, so window similarities lie in
    [-1, 1] and a softmax over w^2 cells at T=1 is nearly uniform -- the
    expectation would collapse toward 0 and mimic the dead subpix head.
  * ``window_size`` defaults to 9, not 5. Fine stride here is 1 and coarse
    stride 8, so ground-truth offsets span +/-4 pixels; a 5-wide window
    (+/-2) silently drops over half the targets via the in-window mask.
  * Cell centres use ``j * stride + stride // 2``, matching
    ``aflow_to_coarse_match_mask`` exactly. idea2 used
    ``j * ratio + ratio / 2 - 0.5``, a half-pixel disagreement that would
    bias every regression target.

Monitoring
----------
The expectation starts near zero while correlations are flat, so early
training looks identical to the subpix flatline. ``forward`` therefore also
reports ``fwin_absoff`` (mean |offset|) and ``fwin_ent`` (mean window-attention
entropy, in nats). Falling entropy with rising |offset| means the descriptors
are sharpening; flat high entropy means they are not, and it is visible at
epoch 0 rather than epoch 3.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nets.focal_coarse_loss import aflow_to_coarse_match_indices

__all__ = ['extract_windows', 'gather_descriptors', 'FineRefinement',
           'FineWindowLoss']


def extract_windows(feat, centres, window):
    """Extract ``window x window`` patches from ``feat`` at integer centres.

    Args:
        feat:    [B, C, H, W] feature map.
        centres: [B, K, 2] integer (x, y) centres in pixel coords.
        window:  odd window size.

    Returns:
        [B, K, C, window, window]; out-of-bounds cells are zero-padded.
    """
    if window % 2 == 0:
        raise ValueError(f'window must be odd, got {window}')
    B, C, H, Wfeat = feat.shape
    K = centres.shape[1]
    half = window // 2

    # Pad by `half` on each side so boundary centres need no special case.
    padded = F.pad(feat, [half, half, half, half], mode='constant', value=0.0)

    dx = torch.arange(window, device=feat.device) - half
    dy = torch.arange(window, device=feat.device) - half
    grid_y, grid_x = torch.meshgrid(dy, dx, indexing='ij')
    grid_x = grid_x[None, None, :, :] + centres[:, :, 0:1, None] + half
    grid_y = grid_y[None, None, :, :] + centres[:, :, 1:2, None] + half

    pad_w = Wfeat + 2 * half
    flat = padded.view(B, C, -1)
    lin_idx = (grid_y * pad_w + grid_x).long()
    lin_idx = lin_idx.view(B, 1, K * window * window).expand(B, C, -1)
    gathered = flat.gather(dim=2, index=lin_idx)
    return gathered.view(B, C, K, window, window).permute(0, 2, 1, 3, 4).contiguous()


def gather_descriptors(feat, coords):
    """Gather single-pixel descriptors at integer coords.

    Args:
        feat:   [B, C, H, W] feature map.
        coords: [B, K, 2] integer (x, y) coordinates.

    Returns:
        [B, K, C]; out-of-bounds coords are clamped.
    """
    B, C, H, W = feat.shape
    K = coords.shape[1]
    # NOTE: non-in-place clamp (the idea2 source used clamp_, which mutates
    # the caller's coords tensor through the view).
    x = coords[..., 0].clamp(0, W - 1).long()
    y = coords[..., 1].clamp(0, H - 1).long()
    flat_idx = (y * W + x).view(B, 1, K).expand(B, C, K)
    flat = feat.view(B, C, -1)
    return flat.gather(dim=2, index=flat_idx).transpose(1, 2).contiguous()


class FineRefinement (nn.Module):
    """Parameter-free sub-pixel refinement of coarse matches.

    Correlates the image-1 descriptor at each match against a window of
    image-2 descriptors, then takes the softmax expectation as the offset.

    Args:
        window_size: odd window size.
        temperature: softmax temperature on the correlation scores.
    """

    def __init__(self, window_size=9, temperature=0.1):
        nn.Module.__init__(self)
        if window_size % 2 == 0:
            raise ValueError(f'window_size must be odd, got {window_size}')
        self.window_size = window_size
        self.temperature = temperature
        offsets = torch.arange(window_size, dtype=torch.float32) - (window_size // 2)
        self.register_buffer('offsets', offsets)

    def forward(self, fine1, fine2, coords1, coords2, return_attn=False):
        """Refine coarse matches.

        Args:
            fine1:   [B, C, H, W] descriptors for image 1.
            fine2:   [B, C, H, W] descriptors for image 2.
            coords1: [B, K, 2] integer (x, y) source coords in image 1.
            coords2: [B, K, 2] integer (x, y) window centres in image 2.

        Returns:
            offsets [B, K, 2] in (-half, half], refined [B, K, 2] = coords2 +
            offsets, and (if ``return_attn``) the [B, K, w, w] attention.
        """
        desc1 = gather_descriptors(fine1, coords1)                  # [B, K, C]
        win = extract_windows(fine2, coords2, self.window_size)     # [B, K, C, w, w]

        sim = torch.einsum('bkc,bkcij->bkij', desc1, win) / self.temperature
        attn = F.softmax(sim.flatten(-2), dim=-1).view_as(sim)      # [B, K, w, w]

        ox = (attn.sum(dim=-2) * self.offsets[None, None, :]).sum(dim=-1)
        oy = (attn.sum(dim=-1) * self.offsets[None, None, :]).sum(dim=-1)
        offsets = torch.stack([ox, oy], dim=-1)                     # [B, K, 2]

        refined = coords2.float() + offsets
        if return_attn:
            return offsets, refined, attn
        return offsets, refined


class FineWindowLoss (nn.Module):
    """Masked L2 on window-expectation sub-pixel offsets at GT coarse matches.

    Args:
        window_size:   odd window size; must span +/- coarse_stride/2 to reach
                       every reachable ground-truth offset (>= 9 at stride 8).
        temperature:   softmax temperature; 0.1 for L2-normalised descriptors.
        coarse_stride: coarse grid stride in pixels; match FocalCoarseLoss.
    """

    def __init__(self, window_size=9, temperature=0.1, coarse_stride=8):
        nn.Module.__init__(self)
        self.refine = FineRefinement(window_size=window_size,
                                     temperature=temperature)
        self.window_size = window_size
        self.half = window_size // 2
        self.coarse_stride = coarse_stride
        self.name = 'fwin'

    def _empty(self, anchor):
        """Zero loss that still carries a graph, plus inert diagnostics."""
        zero = anchor.sum() * 0.0
        return zero, {self.name: zero,
                      self.name + '_absoff': 0.0,
                      self.name + '_ent': 0.0}

    def forward(self, descriptors, aflow, **kw):
        desc1, desc2 = descriptors                  # each [B, D, H, W]
        B, D, H, W = desc1.shape
        stride = self.coarse_stride
        Hc, Wc = H // stride, W // stride
        if Hc < 1 or Wc < 1:
            return self._empty(desc1)

        gt = aflow_to_coarse_match_indices(aflow, (Hc, Wc), stride)
        keep = gt['keep']                            # [B, M] bool
        s_half = stride // 2

        # Source coords: cell i centres in image 1 (identical for every b).
        M = Hc * Wc
        coords1 = torch.stack([gt['centre_x'], gt['centre_y']], dim=-1)
        coords1 = coords1[None].expand(B, M, 2)      # [B, M, 2]

        # Window centres: the GT cell j's centre in image 2.
        j_x = (gt['j_idx'] % Wc) * stride + s_half
        j_y = (gt['j_idx'] // Wc) * stride + s_half
        coords2 = torch.stack([j_x, j_y], dim=-1)    # [B, M, 2]

        offsets, _, attn = self.refine(desc1, desc2, coords1, coords2,
                                       return_attn=True)

        # Ground-truth offset from the window centre, in pixels.
        delta = torch.stack([gt['sampled_x'] - j_x.float(),
                             gt['sampled_y'] - j_y.float()], dim=-1)

        # Only targets the window can actually reach contribute.
        valid = keep & (delta.abs() <= self.half).all(dim=-1)
        if not bool(valid.any()):
            return self._empty(offsets)

        loss = F.mse_loss(offsets[valid], delta[valid], reduction='mean')

        with torch.no_grad():
            absoff = offsets[valid].abs().mean()
            p = attn[valid].flatten(-2).clamp_min(1e-12)
            ent = -(p * p.log()).sum(dim=-1).mean()
        return loss, {self.name: loss,
                      self.name + '_absoff': absoff,
                      self.name + '_ent': ent}
