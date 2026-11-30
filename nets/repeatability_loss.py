# Copyright 2019-present NAVER Corp.
# CC BY-NC-SA 3.0
# Available only for non-commercial use

import pdb

import torch
import torch.nn as nn
import torch.nn.functional as F

from nets.sampler import FullSampler


class HardTripletLoss(nn.Module):
    """ Margin-based triplet loss with online hard-negative mining.

    For each subsampled query pixel in image 1, the positive is its
    ground-truth correspondence in image 2 (looked up via aflow with
    bilinear sampling).  The hardest negative is the most-similar
    non-matching pixel in a subsampled grid of image 2, excluding
    any database point within ``pos_radius`` pixels of the GT match.
    """
    def __init__(self, margin=0.2, stride=16, pos_radius=16.0):
        super().__init__()
        self.margin = margin
        self.stride = stride
        self.pos_radius = pos_radius
        self.name = 'htriplet'

    def forward(self, descriptors, aflow, **kw):
        feat1, feat2 = descriptors
        B, C, H, W = feat1.shape
        dev = feat1.device
        s = self.stride

        # ---- query points (subsampled grid in image 1) ----
        gy = torch.arange(0, H, s, device=dev)
        gx = torch.arange(0, W, s, device=dev)
        yy, xx = torch.meshgrid(gy, gx, indexing='ij')
        yy = yy.reshape(-1)
        xx = xx.reshape(-1)

        q_feat = feat1[:, :, yy, xx]              # B, C, Nq
        q_flow = aflow[:, :, yy, xx]              # B, 2, Nq  (x2, y2)

        # ---- positive similarity via bilinear sampling ----
        grid_pos = q_flow.permute(0, 2, 1).unsqueeze(1)   # B, 1, Nq, 2
        grid_norm = grid_pos.clone()
        grid_norm[..., 0] = 2.0 * grid_norm[..., 0] / (W - 1) - 1.0
        grid_norm[..., 1] = 2.0 * grid_norm[..., 1] / (H - 1) - 1.0
        pos_feat = F.grid_sample(feat2, grid_norm, mode='bilinear',
                                 padding_mode='border', align_corners=True).squeeze(2)   # B, C, Nq
        pos_sim = (q_feat * pos_feat).sum(dim=1)                     # B, Nq

        # ---- validity mask (flow inside image and not NaN) ----
        valid = ((q_flow[:, 0] >= 0) & (q_flow[:, 0] < W) &
                 (q_flow[:, 1] >= 0) & (q_flow[:, 1] < H) &
                 ~torch.isnan(q_flow[:, 0]))

        # ---- database points (subsampled grid in image 2) ----
        d_feat = feat2[:, :, ::s, ::s].reshape(B, C, -1)  # B, C, Nd
        h2, w2 = feat2[:, :, ::s, ::s].shape[2:]
        Nd = h2 * w2

        # database pixel coordinates
        d_y = torch.arange(0, H, s, device=dev).float()
        d_x = torch.arange(0, W, s, device=dev).float()
        d_yy, d_xx = torch.meshgrid(d_y, d_x, indexing='ij')
        d_coords_x = d_xx.reshape(1, 1, Nd)               # 1, 1, Nd
        d_coords_y = d_yy.reshape(1, 1, Nd)

        # ---- similarity matrix  B, Nq, Nd ----
        sim = torch.bmm(q_feat.transpose(1, 2), d_feat)

        # ---- mask out positives (within pos_radius of GT match) ----
        gt_x = q_flow[:, 0:1, :].transpose(1, 2)           # B, Nq, 1
        gt_y = q_flow[:, 1:2, :].transpose(1, 2)
        dist2 = (gt_x - d_coords_x) ** 2 + (gt_y - d_coords_y) ** 2   # B, Nq, Nd
        sim[dist2 < self.pos_radius ** 2] = -float('inf')

        # ---- hardest negative per query ----
        hardest_neg_sim = sim.max(dim=2)[0]                 # B, Nq

        # ---- triplet loss with margin ----
        loss = F.relu(self.margin - pos_sim + hardest_neg_sim)
        loss = loss[valid]

        if loss.numel() == 0:
            return torch.tensor(0.0, device=dev, requires_grad=True)
        return loss.mean()

class CosimLoss (nn.Module):
    """ Try to make the repeatability repeatable from one image to the other.
    """
    def __init__(self, N=16):
        nn.Module.__init__(self)
        self.name = f'cosim{N}'
        self.patches = nn.Unfold(N, padding=0, stride=N//2)

    def extract_patches(self, sal):
        patches = self.patches(sal).transpose(1,2) # flatten
        patches = F.normalize(patches, p=2, dim=2) # norm
        return patches
        
    def forward(self, repeatability, aflow, **kw):
        B,two,H,W = aflow.shape
        assert two == 2
        # normalize
        sali1, sali2 = repeatability
        grid = FullSampler._aflow_to_grid(aflow)
        sali2 = F.grid_sample(sali2, grid, mode='bilinear', padding_mode='border', align_corners=True)

        patches1 = self.extract_patches(sali1)
        patches2 = self.extract_patches(sali2)
        cosim = (patches1 * patches2).sum(dim=2)
        
        return 1 - cosim.mean()


class PeakyLoss (nn.Module):
    """ Try to make the repeatability locally peaky.

    Mechanism: we maximize, for each pixel, the difference between the local mean
               and the local max.
    """
    def __init__(self, N=16):
        nn.Module.__init__(self)
        self.name = f'peaky{N}'
        assert N % 2 == 0, 'N must be pair'
        self.preproc = nn.AvgPool2d(3, stride=1, padding=1)
        self.maxpool = nn.MaxPool2d(N+1, stride=1, padding=N//2)
        self.avgpool = nn.AvgPool2d(N+1, stride=1, padding=N//2)

    def forward_one(self, sali):
        sali = self.preproc(sali) # remove super high frequency
        return 1 - (self.maxpool(sali) - self.avgpool(sali)).mean()

    def forward(self, repeatability, **kw):
        sali1, sali2 = repeatability
        return (self.forward_one(sali1) + self.forward_one(sali2)) /2


class SubPixelLocLoss (nn.Module):
    """Sub-pixel keypoint localization loss (Phase 3: dedicated head).

    Uses the model's dedicated ``subpix_offsets`` output (a 2-channel
    ``[B, 2, H, W]`` tensor of per-pixel ``(dx, dy)`` in ``[-0.5, 0.5]``)
    rather than soft-argmax of the repeatability map. This decouples the
    sub-pixel training signal from the peakiness loss, which Phase 2
    showed was critical.

    For each sampled query pixel ``p1`` in image 1, looks up the float
    ground-truth correspondence ``p2 = aflow[p1]`` in image 2. The
    target offset is ``frac(p2) = p2 - round(p2)``. The predicted
    offset is read directly from ``subpix_offsets_img2[round(p2)]``.
    Loss is L2 between predicted and target offsets.

    Args:
        sample_n:  number of query pixels per image. Negative means
                   ``n = (H-2*border) * (W-2*border) // sample_n^2``,
                   matching R2D2's NghSampler2 ``sub_q`` convention.
        border:    pixels excluded from sampling at the image boundary.
    """

    def __init__(self, sample_n=-8, border=16, **kw):
        nn.Module.__init__(self)
        self.sample_n = sample_n
        self.border = border
        self.name = 'subpix'

    def forward(self, subpix_offsets, aflow, **kw):
        off1, off2 = subpix_offsets     # each [B, 2, H, W]
        B, _, H, W = off2.shape
        device = off2.device
        b = self.border

        # Sample query positions in img1.
        if self.sample_n < 0:
            n_per = max(1, (H - 2*b) * (W - 2*b) // (self.sample_n ** 2))
        else:
            n_per = self.sample_n
        x1 = torch.randint(b, W - b, (n_per,), device=device)
        y1 = torch.randint(b, H - b, (n_per,), device=device)
        b_idx = torch.arange(B, device=device)
        b1 = b_idx[:, None].expand(B, n_per).reshape(-1)
        y1 = y1[None, :].expand(B, n_per).reshape(-1)
        x1 = x1[None, :].expand(B, n_per).reshape(-1)

        # Look up float aflow position in img2.
        p2_x = aflow[b1, 0, y1, x1]
        p2_y = aflow[b1, 1, y1, x1]

        # Filter NaN and out-of-bounds. The upper bound is W-0.5 (not W)
        # because p2_x in [W-0.5, W) rounds to W, which the clamp below
        # pulls back to W-1, making target_dx = p2_x-(W-1) >= 0.5 — outside
        # the range the tanh*0.5 head can ever produce. Excluding that half
        # pixel keeps every surviving target inside [-0.5, 0.5].
        valid = (
            torch.isfinite(p2_x) & torch.isfinite(p2_y) &
            (p2_x >= 0) & (p2_x < W - 0.5) &
            (p2_y >= 0) & (p2_y < H - 0.5)
        )
        if not valid.any():
            return off2.sum() * 0.0

        b1 = b1[valid]
        p2_x = p2_x[valid]
        p2_y = p2_y[valid]

        # Round to integer; target is the fractional part.
        p2_x_int = p2_x.round().long().clamp(0, W - 1)
        p2_y_int = p2_y.round().long().clamp(0, H - 1)
        target_dx = p2_x - p2_x_int.float()        # in (-0.5, 0.5]
        target_dy = p2_y - p2_y_int.float()

        # Read predicted offset from the dedicated head at round(p2).
        pred_dx = off2[b1, 0, p2_y_int, p2_x_int]  # (N,)
        pred_dy = off2[b1, 1, p2_y_int, p2_x_int]

        # L2 between predicted and target sub-pixel offsets.
        loss = ((pred_dx - target_dx) ** 2 + (pred_dy - target_dy) ** 2).mean()
        return loss





