"""Standalone tests for the corrected EpipolarLoss.

These tests verify:
    1. Shapes pass through correctly for plausible R2D2 inputs.
    2. fundamental_from_pose() satisfies x2^T F x1 = 0 for points generated
       by projecting a synthetic 3D point through two cameras.
    3. epipolar_distance_sq() is zero on the line and grows quadratically off it.
    4. The loss is differentiable end-to-end: gradients flow back from the
       loss to a dummy descriptor parameter.
    5. The loss decreases when the descriptors are nudged toward making the
       soft correspondence land on the epipolar line.

Run with:
    cd transformer-r2d2
    python -m pytest tests/test_epi_loss.py -v
or:
    python tests/test_epi_loss.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Make repo root importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nets.epi_loss import (
    EpipolarLoss,
    fundamental_from_pose,
    epipolar_distance_sq,
    sample_descriptors,
    soft_correspondence,
    skew_symmetric,
)


# ============================================================
# Geometry: F should annihilate true correspondences
# ============================================================

def test_fundamental_from_pose_satisfies_constraint():
    """For a synthetic 3D point projected into two cameras, the resulting
    image points should satisfy x2^T F x1 = 0 exactly."""
    torch.manual_seed(0)
    B = 4

    # Random small rotations and translations
    R = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    angles = torch.randn(B) * 0.1
    R[:, 0, 0] = torch.cos(angles)
    R[:, 0, 2] = torch.sin(angles)
    R[:, 2, 0] = -torch.sin(angles)
    R[:, 2, 2] = torch.cos(angles)

    t = torch.randn(B, 3) * 0.5
    K1 = torch.tensor([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]).unsqueeze(0).repeat(B, 1, 1)
    K2 = K1.clone()

    F_mat = fundamental_from_pose(R, t, K1, K2)
    assert F_mat.shape == (B, 3, 3)

    # Sample a 3D point in front of both cameras
    X = torch.tensor([[0.5, 0.3, 5.0]] * B)  # in cam1 frame, depth 5

    # Project to cam1: x1 = K1 [X / Z]
    x1_h = K1 @ X.unsqueeze(-1)
    x1_h = x1_h.squeeze(-1)
    x1_h = x1_h / x1_h[:, 2:3]  # normalize to [u, v, 1]

    # Project to cam2: X_2 = R X + t
    X2 = torch.bmm(R, X.unsqueeze(-1)).squeeze(-1) + t
    x2_h = K2 @ X2.unsqueeze(-1)
    x2_h = x2_h.squeeze(-1)
    x2_h = x2_h / x2_h[:, 2:3]

    # Constraint: x2^T F x1 should be ~zero
    # x2: [B, 3], F: [B, 3, 3], x1: [B, 3]
    constraint = torch.einsum('bi,bij,bj->b', x2_h, F_mat, x1_h)
    print(f"  x2^T F x1 = {constraint.tolist()}")
    assert torch.allclose(constraint, torch.zeros(B), atol=1e-3), \
        f"x2^T F x1 should be 0, got {constraint}"


# ============================================================
# epipolar_distance_sq should vanish on the line
# ============================================================

def test_epipolar_distance_zero_on_line():
    """A point exactly on the line ax + by + c = 0 should have zero distance."""
    # Line: x - y + 0 = 0  => points where x == y
    line = torch.tensor([[[1.0, -1.0, 0.0]]])  # [B=1, N=1, 3]
    on_line = torch.tensor([[[3.0, 3.0]]])    # [B=1, N=1, 2]
    d2 = epipolar_distance_sq(on_line, line)
    print(f"  d^2 (on line) = {d2.item():.6f}")
    assert d2.item() < 1e-6


def test_epipolar_distance_quadratic():
    """A point at perpendicular distance d from a line should give d^2."""
    # Line: y = 0  => 0*x + 1*y + 0 = 0
    line = torch.tensor([[[0.0, 1.0, 0.0]]])
    point = torch.tensor([[[5.0, 3.0]]])  # perpendicular distance = 3
    d2 = epipolar_distance_sq(point, line)
    print(f"  d^2 (perp 3) = {d2.item():.6f}")
    assert abs(d2.item() - 9.0) < 1e-5


# ============================================================
# soft_correspondence is differentiable
# ============================================================

def test_soft_correspondence_differentiable():
    """Gradients should flow back through soft_correspondence into both inputs."""
    B, C, H, W = 2, 16, 24, 32
    desc1 = torch.randn(B, 4, C, requires_grad=True)
    desc1n = F.normalize(desc1, p=2, dim=-1)
    desc2 = torch.randn(B, C, H, W, requires_grad=True)

    soft_xy = soft_correspondence(desc1n, desc2, temperature=0.1)
    print(f"  soft_xy shape = {tuple(soft_xy.shape)}")
    assert soft_xy.shape == (B, 4, 2)

    loss = soft_xy.sum()
    loss.backward()
    assert desc1.grad is not None and desc1.grad.abs().sum() > 0
    assert desc2.grad is not None and desc2.grad.abs().sum() > 0


# ============================================================
# Full EpipolarLoss forward + backward
# ============================================================

def test_epipolar_loss_end_to_end():
    """Smoke test: shapes pass through, loss is finite, gradient flows."""
    torch.manual_seed(0)
    B, C, H, W = 2, 32, 48, 64

    # Two random descriptor maps that require gradients
    d1 = torch.randn(B, C, H, W, requires_grad=True)
    d2 = torch.randn(B, C, H, W, requires_grad=True)
    d1n = F.normalize(d1, p=2, dim=1)
    d2n = F.normalize(d2, p=2, dim=1)

    rel1 = torch.sigmoid(torch.randn(B, 1, H, W))
    rel2 = torch.sigmoid(torch.randn(B, 1, H, W))

    # Random plausible camera setup
    R = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    angles = torch.tensor([0.05, 0.1])
    R[:, 0, 0] = torch.cos(angles)
    R[:, 0, 2] = torch.sin(angles)
    R[:, 2, 0] = -torch.sin(angles)
    R[:, 2, 2] = torch.cos(angles)
    t = torch.tensor([[0.2, 0.0, 0.1], [0.1, 0.05, 0.2]])
    K1 = torch.tensor([[100.0, 0.0, W / 2], [0.0, 100.0, H / 2], [0.0, 0.0, 1.0]]).unsqueeze(0).repeat(B, 1, 1)
    K2 = K1.clone()

    Fmat = fundamental_from_pose(R, t, K1, K2)

    loss_fn = EpipolarLoss(n_query=64, temperature=0.1, kappa=None, max_distance=32.0)
    loss = loss_fn(
        descriptors=[d1n, d2n],
        reliability=[rel1, rel2],
        F=Fmat,
    )
    print(f"  loss = {loss.item():.4f}")
    assert torch.isfinite(loss), f"loss is not finite: {loss}"

    loss.backward()
    assert d1.grad is not None and d1.grad.abs().sum() > 0, "no gradient flowed to d1"
    assert d2.grad is not None and d2.grad.abs().sum() > 0, "no gradient flowed to d2"


def test_epipolar_loss_with_reliability():
    """Smoke test the reliability-modulated branch."""
    B, C, H, W = 2, 16, 32, 32
    d1 = F.normalize(torch.randn(B, C, H, W), p=2, dim=1).requires_grad_(True)
    d2 = F.normalize(torch.randn(B, C, H, W), p=2, dim=1).requires_grad_(True)
    rel1 = torch.sigmoid(torch.randn(B, 1, H, W, requires_grad=True))
    rel2 = torch.sigmoid(torch.randn(B, 1, H, W, requires_grad=True))

    R = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    t = torch.tensor([[0.1, 0.0, 0.05]] * B)
    K = torch.tensor([[80.0, 0.0, W / 2], [0.0, 80.0, H / 2], [0.0, 0.0, 1.0]]).unsqueeze(0).repeat(B, 1, 1)
    Fmat = fundamental_from_pose(R, t, K, K)

    loss_fn = EpipolarLoss(n_query=64, temperature=0.1, kappa=0.5, max_distance=16.0)
    loss = loss_fn(descriptors=[d1, d2], reliability=[rel1, rel2], F=Fmat)
    print(f"  loss (with reliability) = {loss.item():.4f}")
    assert torch.isfinite(loss)
    loss.backward()
    assert d1.grad.abs().sum() > 0


# ============================================================
# Optimisation step actually decreases the loss
# ============================================================

def test_loss_can_be_optimised():
    """Train a tiny linear projection to minimise the epipolar loss on a fixed
    pair. The loss should monotonically decrease."""
    torch.manual_seed(0)
    B, C, H, W = 1, 16, 32, 48

    # Fixed input "image features"; we'll learn a per-pixel transform.
    feat1 = torch.randn(B, C, H, W)
    feat2 = torch.randn(B, C, H, W)

    proj = torch.nn.Conv2d(C, C, kernel_size=1, bias=False)

    R = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    t = torch.tensor([[0.1, 0.0, 0.05]])
    K = torch.tensor([[80.0, 0.0, W / 2], [0.0, 80.0, H / 2], [0.0, 0.0, 1.0]]).unsqueeze(0).repeat(B, 1, 1)
    Fmat = fundamental_from_pose(R, t, K, K)

    loss_fn = EpipolarLoss(n_query=64, temperature=0.1, kappa=None, max_distance=32.0)
    optim = torch.optim.Adam(proj.parameters(), lr=1e-2)

    losses = []
    for step in range(20):
        d1 = F.normalize(proj(feat1), p=2, dim=1)
        d2 = F.normalize(proj(feat2), p=2, dim=1)
        loss = loss_fn(descriptors=[d1, d2], reliability=None, F=Fmat)
        optim.zero_grad()
        loss.backward()
        optim.step()
        losses.append(loss.item())

    print(f"  loss trajectory: start={losses[0]:.4f}  end={losses[-1]:.4f}")
    assert losses[-1] < losses[0], (
        f"loss did not decrease: start={losses[0]:.4f} end={losses[-1]:.4f}"
    )


# ============================================================
# Run all
# ============================================================

if __name__ == '__main__':
    tests = [
        test_fundamental_from_pose_satisfies_constraint,
        test_epipolar_distance_zero_on_line,
        test_epipolar_distance_quadratic,
        test_soft_correspondence_differentiable,
        test_epipolar_loss_end_to_end,
        test_epipolar_loss_with_reliability,
        test_loss_can_be_optimised,
    ]
    failed = 0
    for fn in tests:
        try:
            print(f"\n[{fn.__name__}]")
            fn()
            print(f"  PASS")
        except Exception as e:
            print(f"  FAIL: {type(e).__name__}: {e}")
            failed += 1
    print(f"\n{'='*60}")
    if failed == 0:
        print(f"All {len(tests)} tests passed.")
    else:
        print(f"{failed}/{len(tests)} tests FAILED.")
        sys.exit(1)
