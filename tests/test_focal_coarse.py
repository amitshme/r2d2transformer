"""Sanity tests for Chapter 6 Phase 2d: FocalCoarseLoss (focal_coarse recipe).

Verifies:
  1. aflow_to_coarse_match_mask: identity flow -> diagonal mask.
  2. aflow shifted by exactly +coarse_stride px in x -> mask at column
     j = i+1; last coarse column drops out of bounds.
  3. All-NaN aflow -> zero positives (R2D2 invalid-flow convention).
  4. Partially-NaN aflow -> positives only at finite cell centres.
  5. Aligned descriptors give lower loss than shuffled descriptors.
  6. Loss decreases under Adam optimization of raw descriptor tensors.
  7. Gradients flow to both descriptor maps.
  8. Non-divisible image sizes (H, W not multiples of coarse_stride) work.
  9. Full focal_coarse MultiLoss recipe (FocalCoarseLoss + SubPixelLocLoss
     + PeakyLoss) computes a finite scalar and backprops, fed with the
     exact kwarg set MyTrainer.forward_backward provides.
 10. The focal_coarse_loss template string in train.py eval()s to the same
     recipe after the `N` substitution train.py performs.
 11. SubPixelLocLoss boundary regression: correspondences in the last half
     pixel are rejected rather than clamped into unreachable targets, and
     the interior predict-zero floor stays at 1/6 (added 2026-08-11).
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nets.losses import (MultiLoss, PeakyLoss, SubPixelLocLoss,
                         FocalCoarseLoss)
from nets.focal_coarse_loss import aflow_to_coarse_match_mask

B, D, H, W = 2, 16, 64, 64
STRIDE = 8
HC, WC = H // STRIDE, W // STRIDE
M = HC * WC


def identity_aflow(b=B, h=H, w=W):
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                            torch.arange(w, dtype=torch.float32),
                            indexing='ij')
    return torch.stack([xx, yy], dim=0)[None].expand(b, -1, -1, -1).clone()


def coarse_codes_to_full(codes):
    """[B, D, HC, WC] unit codes -> upsampled [B, D, H, W] so that
    avg_pool2d(STRIDE) recovers them exactly."""
    return F.interpolate(codes, scale_factor=STRIDE, mode='nearest')


def make_aligned_descriptors(seed=0):
    torch.manual_seed(seed)
    codes = F.normalize(torch.randn(B, D, HC, WC), p=2, dim=1)
    full = coarse_codes_to_full(codes)
    return full.clone(), full.clone()


def test_identity_aflow_diagonal_mask():
    mask = aflow_to_coarse_match_mask(identity_aflow(), (HC, WC), STRIDE)
    expected = torch.eye(M, dtype=torch.bool)[None].expand(B, -1, -1)
    assert torch.equal(mask, expected)


def test_shifted_aflow_mask():
    aflow = identity_aflow()
    aflow[:, 0] += STRIDE  # shift x by exactly one coarse cell
    mask = aflow_to_coarse_match_mask(aflow, (HC, WC), STRIDE)
    # Cell i (not in the last column) must match cell i+1; last column
    # falls out of bounds and has no positive.
    assert mask.sum().item() == B * HC * (WC - 1)
    for i in range(M):
        col = i % WC
        if col < WC - 1:
            assert mask[0, i, i + 1]
        else:
            assert not mask[0, i].any()


def test_nan_aflow_no_positives():
    aflow = torch.full((B, 2, H, W), float('nan'))
    mask = aflow_to_coarse_match_mask(aflow, (HC, WC), STRIDE)
    assert mask.sum().item() == 0


def test_partial_nan_aflow():
    aflow = identity_aflow()
    aflow[:, :, :, : W // 2] = float('nan')  # left half invalid
    mask = aflow_to_coarse_match_mask(aflow, (HC, WC), STRIDE)
    # Only cells whose centre lies in the right half keep a positive.
    assert mask.sum().item() == B * HC * (WC // 2)


def test_aligned_beats_shuffled():
    desc1, desc2 = make_aligned_descriptors()
    loss_fn = FocalCoarseLoss(coarse_stride=STRIDE)
    aflow = identity_aflow()
    aligned = loss_fn(descriptors=[desc1, desc2], aflow=aflow)
    perm = torch.randperm(M)
    codes2 = F.avg_pool2d(desc2, STRIDE, STRIDE)
    shuffled = coarse_codes_to_full(
        codes2.view(B, D, M)[:, :, perm].view(B, D, HC, WC))
    mismatched = loss_fn(descriptors=[desc1, shuffled], aflow=aflow)
    assert aligned.item() < mismatched.item()


def test_loss_decreases_under_optimization():
    torch.manual_seed(1)
    desc1 = torch.randn(B, D, H, W, requires_grad=True)
    desc2 = torch.randn(B, D, H, W, requires_grad=True)
    loss_fn = FocalCoarseLoss(coarse_stride=STRIDE)
    aflow = identity_aflow()
    opt = torch.optim.Adam([desc1, desc2], lr=0.1)
    first = None
    for _ in range(30):
        opt.zero_grad()
        loss = loss_fn(descriptors=[F.normalize(desc1, p=2, dim=1),
                                    F.normalize(desc2, p=2, dim=1)],
                       aflow=aflow)
        if first is None:
            first = loss.item()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first, (first, loss.item())


def test_gradient_flow():
    desc1, desc2 = make_aligned_descriptors()
    desc1.requires_grad_(True)
    desc2.requires_grad_(True)
    loss = FocalCoarseLoss(coarse_stride=STRIDE)(
        descriptors=[desc1, desc2], aflow=identity_aflow())
    loss.backward()
    assert desc1.grad is not None and desc1.grad.abs().sum() > 0
    assert desc2.grad is not None and desc2.grad.abs().sum() > 0


def test_non_divisible_size():
    h, w = 100, 92  # not multiples of 8 -> Hc, Wc = 12, 11
    desc1 = F.normalize(torch.randn(B, D, h, w), p=2, dim=1)
    desc2 = F.normalize(torch.randn(B, D, h, w), p=2, dim=1)
    loss = FocalCoarseLoss(coarse_stride=STRIDE)(
        descriptors=[desc1, desc2], aflow=identity_aflow(B, h, w))
    assert torch.isfinite(loss)


def _trainer_kwargs():
    """The kwarg set MyTrainer.forward_backward passes to the loss."""
    desc1, desc2 = make_aligned_descriptors()
    rep = [torch.rand(B, 1, H, W) * 0.5 + 0.25 for _ in range(2)]
    rel = [torch.rand(B, 1, H, W) * 0.5 + 0.25 for _ in range(2)]
    off = [(torch.rand(B, 2, H, W) - 0.5).clamp(-0.5, 0.5).requires_grad_(True)
           for _ in range(2)]
    return dict(descriptors=[desc1, desc2], reliability=rel,
                repeatability=rep, subpix_offsets=off,
                aflow=identity_aflow(), imgs=[torch.rand(B, 3, H, W)] * 2)


def test_multiloss_recipe():
    loss_fn = MultiLoss(
        1, FocalCoarseLoss(alpha=0.25, gamma=2.0, temperature=0.1,
                           coarse_stride=8),
        1, SubPixelLocLoss(),
        0.1, PeakyLoss(N=16))
    kw = _trainer_kwargs()
    kw['descriptors'][0].requires_grad_(True)
    loss, details = loss_fn(**kw)
    assert torch.isfinite(loss) and loss.dim() == 0
    assert any('fcoarse' in k for k in details)
    loss.backward()
    assert kw['descriptors'][0].grad is not None


def test_train_template_evals():
    import train as train_module
    template = train_module.focal_coarse_loss
    materialized = template.replace('`N`', '16').replace('\n', '')
    # Eval in train.py's OWN namespace, replicating its `eval(loss)` line —
    # this catches a missing re-export from nets/losses.py (the exact
    # failure job 3199 hit on the server), which evaluating in this test's
    # namespace would mask.
    loss_fn = eval(materialized, dict(vars(train_module)))
    assert isinstance(loss_fn, MultiLoss)
    assert len(loss_fn.losses) == 3
    assert loss_fn.weights == [1.0, 1.0, 0.1]
    loss, details = loss_fn(**_trainer_kwargs())
    assert torch.isfinite(loss)


def test_subpix_boundary_targets_stay_in_head_range():
    """SubPixelLocLoss must not emit targets the tanh*0.5 head cannot reach.

    Correspondences landing in the last half pixel, p2_x in [W-0.5, W),
    round to W and were clamped back to W-1, making the target
    p2_x-(W-1) >= 0.5 — outside (-0.5, 0.5). Fixed 2026-08-11 by bounding
    the validity mask at W-0.5 instead of W.
    """
    loss_fn = SubPixelLocLoss(sample_n=-8, border=16)
    zero_head = torch.zeros(B, 2, H, W, requires_grad=True)

    # Every correspondence inside the danger band -> all must be rejected,
    # so the empty-batch path returns exactly zero. Pre-fix this was ~1.125
    # (two axes at (0.75)^2).
    danger = torch.empty(B, 2, H, W)
    danger[:, 0] = W - 0.25
    danger[:, 1] = H - 0.25
    assert loss_fn(subpix_offsets=[zero_head, zero_head],
                   aflow=danger).item() == 0.0

    # Worst still-legal offset: a zero-predicting head scores mean(dx^2+dy^2),
    # which cannot exceed 2*0.5^2 if every surviving target is in range.
    worst = torch.empty(B, 2, H, W)
    worst[:, 0] = W - 1.5 + 1e-4
    worst[:, 1] = H - 1.5 + 1e-4
    assert loss_fn(subpix_offsets=[zero_head, zero_head],
                   aflow=worst).item() <= 0.5 + 1e-6

    # Interior correspondences are untouched: a zero-predicting head sits at
    # the theoretical floor Var(dx)+Var(dy) = 1/12+1/12 = 1/6, which is why
    # this objective is unlearnable (see memory/subpixel_loss_unlearnable.md).
    torch.manual_seed(0)
    interior = torch.empty(B, 2, H, W)
    interior[:, 0] = torch.rand(B, H, W) * (W - 2) + 0.5
    interior[:, 1] = torch.rand(B, H, W) * (H - 2) + 0.5
    floor = sum(loss_fn(subpix_offsets=[zero_head, zero_head],
                        aflow=interior).item() for _ in range(50)) / 50
    assert abs(floor - 1 / 6) < 0.02


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'{name} OK')
    print('All tests passed.')
