"""Unit tests for the deformable transformer encoder."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nets.deformable import DeformableTransformerEncoder


def _make_random_features(batch=2):
    return [
        torch.randn(batch, 64, 32, 32),
        torch.randn(batch, 128, 16, 16),
        torch.randn(batch, 320, 8, 8),
        torch.randn(batch, 512, 4, 4),
        torch.randn(batch, 256, 2, 2),
    ]


def test_encoder_shapes():
    enc = DeformableTransformerEncoder(
        in_channels_per_level=[64, 128, 320, 512, 256],
        d_model=64,
        n_heads=4,
        n_points=4,
        n_layers=2,
        ffn_dim=256,
    )
    feats = _make_random_features(batch=2)
    out = enc(feats)
    assert len(out) == len(feats)
    expected_shapes = [(2, 64, 32, 32), (2, 64, 16, 16), (2, 64, 8, 8), (2, 64, 4, 4), (2, 64, 2, 2)]
    for o, e in zip(out, expected_shapes):
        assert tuple(o.shape) == e, f'expected {e}, got {tuple(o.shape)}'
    print('  encoder output shapes:', [tuple(o.shape) for o in out])


def test_encoder_gradient_flow():
    enc = DeformableTransformerEncoder(
        in_channels_per_level=[64, 128, 320, 512, 256],
        d_model=64,
        n_heads=4,
        n_points=4,
        n_layers=2,
        ffn_dim=256,
    )
    feats = [f.requires_grad_(True) for f in _make_random_features(batch=1)]
    out = enc(feats)
    loss = sum(o.mean() for o in out)
    loss.backward()
    assert all(f.grad is not None and f.grad.abs().sum() > 0 for f in feats)
    print('  gradients reach all input feature maps')


if __name__ == '__main__':
    tests = [test_encoder_shapes, test_encoder_gradient_flow]
    failed = 0
    for fn in tests:
        try:
            print(f'\n[{fn.__name__}]')
            fn()
            print('  PASS')
        except Exception as e:
            print(f'  FAIL: {type(e).__name__}: {e}')
            failed += 1
    print(f"\n{'='*60}")
    if failed == 0:
        print(f'All {len(tests)} tests passed.')
    else:
        print(f'{failed}/{len(tests)} tests FAILED.')
        sys.exit(1)
