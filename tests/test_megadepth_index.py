"""Smoke tests for the MegaDepthIndex dataset port (Phase 2b, Chapter 6).

These tests assume the user's MegaDepth_v1 indices and phoenix tree are
present at ``D:/MegaDepth_v1/`` (the layout described in the README).
On a machine without that data the tests skip rather than
fail, so the canonical test sweep stays green.

Run with:
    cd transformer-r2d2
    python -m pytest tests/test_megadepth_index.py -v
or:
    python tests/test_megadepth_index.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

# Make repo root importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

INDICES_ROOT = Path('D:/MegaDepth_v1/megadepth_indices')
PHOENIX_ROOT = Path('D:/MegaDepth_v1')


def _data_available() -> bool:
    return (
        (INDICES_ROOT / 'scene_info_0.1_0.7').is_dir()
        and (PHOENIX_ROOT / 'phoenix' / 'S6' / 'zl548' / 'MegaDepth_v1').is_dir()
    )


pytestmark = pytest.mark.skipif(
    not _data_available(),
    reason='MegaDepth_v1 indices and phoenix tree not present at D:/MegaDepth_v1',
)


# ============================================================
# Construction + index resolution
# ============================================================

def _make_small_index(overlap_range=(0.3, 0.7), max_pairs_per_scene=50):
    """Build a small index by restricting to two known scenes and capping
    per-scene pairs, so the test runs in seconds rather than minutes."""
    from datasets.megadepth_index import MegaDepthIndex
    return MegaDepthIndex(
        indices_root=str(INDICES_ROOT),
        phoenix_root=str(PHOENIX_ROOT),
        scenes=['0000', '0001'],
        overlap_bins=('0.3_0.5', '0.5_0.7'),
        overlap_range=overlap_range,
        max_pairs_per_scene=max_pairs_per_scene,
        image_size_max=512,
        seed=42,
    )


def test_construction_and_pair_count():
    """The dataset constructs without error and produces a non-zero pair count
    after the overlap filter."""
    ds = _make_small_index()
    assert ds.npairs > 0, 'expected > 0 pairs'
    assert ds.nimg > 0
    assert len(ds._scene_data) >= 1, 'expected at least one resolved scene'
    print(f'  npairs = {ds.npairs}, nimg = {ds.nimg}, scenes = {len(ds._scene_data)}')


def test_overlap_filter_actually_filters():
    """Comparing two index builds with different overlap ranges, the wider
    range must produce at least as many pairs as the narrower range."""
    narrow = _make_small_index(overlap_range=(0.5, 0.7), max_pairs_per_scene=10000)
    wide = _make_small_index(overlap_range=(0.3, 0.7), max_pairs_per_scene=10000)
    assert wide.npairs >= narrow.npairs, (
        f'wide ({wide.npairs}) should have >= narrow ({narrow.npairs}) pairs'
    )
    print(f'  narrow [0.5, 0.7] = {narrow.npairs}, wide [0.3, 0.7] = {wide.npairs}')


# ============================================================
# get_pair returns the right schema
# ============================================================

def test_get_pair_schema():
    """The metadata dict returned by get_pair has the K1/K2/R/t/F/aflow/scene
    keys with the expected shapes and dtypes."""
    ds = _make_small_index()
    img1, img2, meta = ds.get_pair(0)

    # Image type
    from PIL import Image
    assert isinstance(img1, Image.Image)
    assert isinstance(img2, Image.Image)

    # Camera metadata
    for k in ('K1', 'K2', 'F'):
        assert k in meta, f'missing {k}'
        assert meta[k].shape == (3, 3), f'{k} shape {meta[k].shape} != (3, 3)'
        assert meta[k].dtype == np.float32
    assert meta['R'].shape == (3, 3)
    assert meta['t'].shape == (3,)
    assert meta['aflow'].shape == (img1.size[1], img1.size[0], 2), (
        f'aflow shape {meta["aflow"].shape} doesn\'t match img1 (H, W, 2)'
    )
    assert isinstance(meta['scene'], str)


# ============================================================
# F is geometrically correct
# ============================================================

def test_F_satisfies_epipolar_constraint():
    """For a synthetic 3D point projected through the pair's K1/K2/R/t,
    the resulting (x1, x2) image points must satisfy x2^T F x1 = 0."""
    ds = _make_small_index()

    # Verify on the first 5 pairs to catch any per-pair regression.
    for idx in range(min(5, ds.npairs)):
        _, _, meta = ds.get_pair(idx)
        K1, K2, R, t, F = meta['K1'], meta['K2'], meta['R'], meta['t'], meta['F']

        # Pick a 3D point in front of cam1, project to cam1 and cam2.
        X = np.array([0.4, 0.2, 4.0], dtype=np.float64)
        x1_h = K1 @ X
        x1_h = x1_h / x1_h[2]
        X2 = R @ X + t
        x2_h = K2 @ X2
        x2_h = x2_h / x2_h[2]

        constraint = float(x2_h @ F @ x1_h)
        assert abs(constraint) < 1e-3, (
            f'pair {idx}: |x2^T F x1| = {constraint:.2e}, expected ~0'
        )


# ============================================================
# Dataset interface plays nicely with R2D2's PairDataset base
# ============================================================

def test_dataset_base_interface():
    """get_filename, get_image, get_key all behave per the R2D2 Dataset/PairDataset
    contract."""
    from datasets.pair_dataset import PairDataset
    ds = _make_small_index()
    assert isinstance(ds, PairDataset)

    fname = ds.get_filename(0)
    assert isinstance(fname, str)
    assert Path(fname).exists(), f'image path does not exist: {fname}'

    img = ds.get_image(0)
    from PIL import Image
    assert isinstance(img, Image.Image)

    key = ds.get_key(0)
    assert isinstance(key, str) and 'megadepth' in key


# ============================================================
# Run all
# ============================================================

if __name__ == '__main__':
    if not _data_available():
        print(
            'SKIP: MegaDepth_v1 data not present at D:/MegaDepth_v1; '
            'these tests require the user\'s phoenix tree + indices.'
        )
        sys.exit(0)

    tests = [
        test_construction_and_pair_count,
        test_overlap_filter_actually_filters,
        test_get_pair_schema,
        test_F_satisfies_epipolar_constraint,
        test_dataset_base_interface,
    ]
    failed = 0
    for fn in tests:
        try:
            print(f'\n[{fn.__name__}]')
            fn()
            print('  PASS')
        except Exception as e:
            print(f'  FAIL: {type(e).__name__}: {e}')
            failed += 1
    print('\n' + '=' * 60)
    if failed == 0:
        print(f'All {len(tests)} tests passed.')
    else:
        print(f'{failed}/{len(tests)} tests FAILED.')
        sys.exit(1)
