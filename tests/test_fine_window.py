"""Sanity tests for Chapter 6 Phase 2d follow-up "E2": FineWindowLoss.

The first three tests jointly validate the three port decisions that would
otherwise fail silently on the GPU (see the module docstring of
nets/fine_window_loss.py):

  * temperature 0.1 rather than idea2's 1.0 (test_temperature_collapse),
  * window 9 rather than idea2's 5 (test_window_too_small_drops_targets),
  * cell centre j*stride + stride//2 rather than j*ratio + ratio/2 - 0.5
    (test_refinement_recovers_known_offset / test_loss_near_zero_on_exact_shift
    would both be biased by half a pixel under the other convention).

Also verifies gradient flow into the descriptor maps, learnability against a
fractional target, R2D2 NaN-flow conventions, non-divisible sizes, that the
focal-coarse GT refactor is behaviour-preserving, and MultiLoss integration.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nets.losses import (MultiLoss, PeakyLoss, FocalCoarseLoss,
                         FineWindowLoss, FineRefinement)
from nets.focal_coarse_loss import (aflow_to_coarse_match_mask,
                                    aflow_to_coarse_match_indices)

B, D, H, W = 2, 64, 64, 64
STRIDE = 8
HC, WC = H // STRIDE, W // STRIDE
M = HC * WC


def identity_aflow(b=B, h=H, w=W):
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                            torch.arange(w, dtype=torch.float32),
                            indexing='ij')
    return torch.stack([xx, yy], dim=0)[None].expand(b, -1, -1, -1).clone()


def pixelwise_descriptors(seed=0, b=B, d=D, h=H, w=W):
    """Per-pixel random unit descriptors.

    NOTE: unlike the focal-coarse tests, these must be distinct *within* a
    coarse cell -- upsampled coarse codes give a flat correlation window and
    cannot exercise sub-pixel behaviour at all.
    """
    torch.manual_seed(seed)
    return F.normalize(torch.randn(b, d, h, w), p=2, dim=1)


def shifted_pair(dx, dy, seed=0):
    """desc2 is desc1 translated by (dx, dy); aflow encodes that translation."""
    desc1 = pixelwise_descriptors(seed)
    desc2 = torch.roll(desc1, shifts=(dy, dx), dims=(2, 3))
    aflow = identity_aflow()
    aflow[:, 0] += dx
    aflow[:, 1] += dy
    return desc1, desc2, aflow


def test_refinement_recovers_known_offset():
    """FineRefinement alone must localise a planted peak to sub-pixel accuracy."""
    dx, dy = 3, -2
    desc1, desc2, _ = shifted_pair(dx, dy)
    # One match per coarse cell, centred at the cell centre in both images.
    cx = torch.arange(WC) * STRIDE + STRIDE // 2
    cy = torch.arange(HC) * STRIDE + STRIDE // 2
    gy, gx = torch.meshgrid(cy, cx, indexing='ij')
    coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    coords = coords[None].expand(B, M, 2)

    refine = FineRefinement(window_size=9, temperature=0.1)
    offsets, refined = refine(desc1, desc2, coords, coords)

    # Interior cells only: near the border the window is zero-padded and the
    # roll wraps content, so the planted peak is not present.
    interior = ((coords[0, :, 0] >= STRIDE) & (coords[0, :, 0] < W - STRIDE) &
                (coords[0, :, 1] >= STRIDE) & (coords[0, :, 1] < H - STRIDE))
    got = offsets[0][interior]
    assert torch.allclose(got[:, 0], torch.full_like(got[:, 0], float(dx)),
                          atol=0.15), got[:, 0]
    assert torch.allclose(got[:, 1], torch.full_like(got[:, 1], float(dy)),
                          atol=0.15), got[:, 1]
    assert torch.allclose(refined, coords.float() + offsets)


def test_loss_near_zero_on_exact_shift():
    desc1, desc2, aflow = shifted_pair(3, -2)
    loss, details = FineWindowLoss(window_size=9, temperature=0.1,
                                   coarse_stride=STRIDE)(
        descriptors=[desc1, desc2], aflow=aflow)
    assert torch.isfinite(loss)
    assert loss.item() < 0.1, loss.item()
    # Offsets are genuinely non-zero (not the subpix head's collapse-to-zero).
    assert details['fwin_absoff'] > 1.0, details['fwin_absoff']


def test_window_too_small_drops_targets():
    """idea2's default window=5 cannot reach a +/-4 px target at stride 8."""
    desc1, desc2, aflow = shifted_pair(4, 0)
    desc1.requires_grad_(True)  # so the zero-fallback's graph is observable
    small = FineWindowLoss(window_size=5, temperature=0.1,
                           coarse_stride=STRIDE)
    loss_small, _ = small(descriptors=[desc1, desc2], aflow=aflow)
    # Every target is out of window -> zero-with-graph fallback.
    assert loss_small.item() == 0.0
    assert loss_small.grad_fn is not None

    big = FineWindowLoss(window_size=9, temperature=0.1, coarse_stride=STRIDE)
    loss_big, _ = big(descriptors=[desc1, desc2], aflow=aflow)
    assert loss_big.item() > 0.0  # targets retained and actually regressed


def test_gradient_flow():
    desc1, desc2, aflow = shifted_pair(3, -2)
    desc1.requires_grad_(True)
    desc2.requires_grad_(True)
    loss, _ = FineWindowLoss(coarse_stride=STRIDE)(
        descriptors=[desc1, desc2], aflow=aflow)
    loss.backward()
    assert desc1.grad is not None and desc1.grad.abs().sum() > 0
    assert desc2.grad is not None and desc2.grad.abs().sum() > 0


def test_loss_decreases_under_optimization():
    """Fractional target: the window expectation must split mass to reach 2.5."""
    torch.manual_seed(1)
    raw1 = torch.randn(B, D, H, W, requires_grad=True)
    raw2 = torch.randn(B, D, H, W, requires_grad=True)
    aflow = identity_aflow()
    aflow[:, 0] += 2.5
    aflow[:, 1] += -1.5
    loss_fn = FineWindowLoss(window_size=9, temperature=0.1,
                             coarse_stride=STRIDE)
    opt = torch.optim.Adam([raw1, raw2], lr=0.1)
    first = None
    for _ in range(30):
        opt.zero_grad()
        loss, _ = loss_fn(descriptors=[F.normalize(raw1, p=2, dim=1),
                                       F.normalize(raw2, p=2, dim=1)],
                          aflow=aflow)
        if first is None:
            first = loss.item()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first, (first, loss.item())


def test_all_nan_aflow_zero_with_graph():
    desc1, desc2, _ = shifted_pair(3, -2)
    desc1.requires_grad_(True)
    aflow = torch.full((B, 2, H, W), float('nan'))
    loss, details = FineWindowLoss(coarse_stride=STRIDE)(
        descriptors=[desc1, desc2], aflow=aflow)
    assert loss.item() == 0.0
    assert loss.grad_fn is not None
    loss.backward()  # must not raise
    assert details['fwin_absoff'] == 0.0


def test_partial_nan_aflow_finite():
    desc1, desc2, aflow = shifted_pair(3, -2)
    aflow[:, :, :, : W // 2] = float('nan')
    loss, _ = FineWindowLoss(coarse_stride=STRIDE)(
        descriptors=[desc1, desc2], aflow=aflow)
    assert torch.isfinite(loss)


def test_non_divisible_size():
    h, w = 100, 92  # Hc, Wc = 12, 11
    desc1 = pixelwise_descriptors(0, B, D, h, w)
    desc2 = torch.roll(desc1, shifts=(0, 3), dims=(2, 3))
    aflow = identity_aflow(B, h, w)
    aflow[:, 0] += 3
    loss, _ = FineWindowLoss(coarse_stride=STRIDE)(
        descriptors=[desc1, desc2], aflow=aflow)
    assert torch.isfinite(loss)


def test_temperature_collapse():
    """T=1.0 on unit descriptors flattens the window -> offsets collapse to 0.

    This is the trap that would make FineWindowLoss look exactly like the
    dead subpix head. Keep the default at 0.1.
    """
    desc1, desc2, aflow = shifted_pair(3, -2)
    kw = dict(descriptors=[desc1, desc2], aflow=aflow)
    sharp_loss, sharp = FineWindowLoss(window_size=9, temperature=0.1,
                                       coarse_stride=STRIDE)(**kw)
    flat_loss, flat = FineWindowLoss(window_size=9, temperature=1.0,
                                     coarse_stride=STRIDE)(**kw)
    assert flat['fwin_absoff'] < 0.5 * sharp['fwin_absoff']
    assert flat_loss.item() > sharp_loss.item()
    # Entropy is the diagnostic that distinguishes the two regimes.
    assert flat['fwin_ent'] > sharp['fwin_ent']


def test_indices_mask_consistency():
    """The GT refactor must not perturb FocalCoarseLoss numerics."""
    for aflow in (identity_aflow(),
                  identity_aflow() + STRIDE,
                  torch.full((B, 2, H, W), float('nan'))):
        mask = aflow_to_coarse_match_mask(aflow, (HC, WC), STRIDE)
        gt = aflow_to_coarse_match_indices(aflow, (HC, WC), STRIDE)
        rebuilt = torch.zeros(B, M, M, dtype=torch.bool)
        i_idx = torch.arange(M)[None].expand(B, -1)
        b_idx = torch.arange(B)[:, None].expand(-1, M)
        keep = gt['keep']
        if keep.any():
            rebuilt[b_idx[keep], i_idx[keep], gt['j_idx'][keep]] = True
        assert torch.equal(mask, rebuilt)
    # Cell centres follow the coarse-mask convention, not idea2's -0.5 one.
    gt = aflow_to_coarse_match_indices(identity_aflow(), (HC, WC), STRIDE)
    assert gt['centre_x'][0].item() == STRIDE // 2
    assert gt['centre_x'][1].item() == STRIDE + STRIDE // 2


def _trainer_kwargs():
    """The kwarg set MyTrainer.forward_backward passes to the loss."""
    desc1, desc2, aflow = shifted_pair(3, -2)
    rep = [torch.rand(B, 1, H, W) * 0.5 + 0.25 for _ in range(2)]
    rel = [torch.rand(B, 1, H, W) * 0.5 + 0.25 for _ in range(2)]
    off = [(torch.rand(B, 2, H, W) - 0.5).clamp(-0.5, 0.5).requires_grad_(True)
           for _ in range(2)]
    return dict(descriptors=[desc1, desc2], reliability=rel,
                repeatability=rep, subpix_offsets=off,
                aflow=aflow, imgs=[torch.rand(B, 3, H, W)] * 2)


def test_multiloss_recipe():
    loss_fn = MultiLoss(
        1, FocalCoarseLoss(alpha=0.25, gamma=2.0, temperature=0.1,
                           coarse_stride=8),
        1, FineWindowLoss(window_size=9, temperature=0.1, coarse_stride=8),
        0.1, PeakyLoss(N=16))
    kw = _trainer_kwargs()
    kw['descriptors'][0].requires_grad_(True)
    loss, details = loss_fn(**kw)
    assert torch.isfinite(loss) and loss.dim() == 0
    assert any('fcoarse' in k for k in details)
    assert any('fwin' in k for k in details)
    # Diagnostics must survive MultiLoss's detail merging (which prefixes
    # every reported key with 'loss_').
    assert 'loss_fwin_absoff' in details and 'loss_fwin_ent' in details
    loss.backward()
    assert kw['descriptors'][0].grad is not None


def test_train_template_evals():
    """The focal_fine_additive template must eval() in train.py's namespace.

    Evaluating in train.py's OWN namespace replicates its `eval(loss)` line
    and catches a missing re-export from nets/losses.py — the exact failure
    job 3199 hit on the server when its copy of losses.py was stale.
    """
    import train as train_module
    materialized = (train_module.focal_fine_additive_loss
                    .replace('`sampler`', train_module.default_sampler)
                    .replace('`N`', '16')
                    .replace('`LFC`', '0.5')
                    .replace('`LFW`', '0.1')
                    .replace('\n', ''))
    loss_fn = eval(materialized, dict(vars(train_module)))
    assert isinstance(loss_fn, MultiLoss)
    assert len(loss_fn.losses) == 6
    assert loss_fn.weights == [1.0, 1.0, 1.0, 1.0, 0.5, 0.1]
    # The R2D2 terms are retained — this is the additive recipe, and that is
    # what keeps the reliability head supervised for extraction.
    names = [l.name for l in loss_fn.losses]
    assert 'fcoarse' in names and 'fwin' in names
    loss, details = loss_fn(**_trainer_kwargs())
    assert torch.isfinite(loss)


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'{name} OK')
    print('All tests passed.')
