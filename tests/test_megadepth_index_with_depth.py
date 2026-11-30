"""Smoke tests for the MegaDepthIndexWithDepth dataset (Phase 2c, Chapter 6).

These tests assume the user's MegaDepth_v1 indices, phoenix tree, and
phoenix depths are present at ``D:/MegaDepth_v1/``. On a machine without
that data the tests skip rather than fail, so the canonical sweep stays
green. h5py must also be installed.

Run with:
    cd transformer-r2d2
    python -m pytest tests/test_megadepth_index_with_depth.py -v
or:
    python tests/test_megadepth_index_with_depth.py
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


def _h5py_available() -> bool:
    try:
        import h5py  # noqa: F401
        return True
    except ImportError:
        return False


pytestmark = [
    pytest.mark.skipif(
        not _data_available(),
        reason='MegaDepth_v1 indices and phoenix tree not present at D:/MegaDepth_v1',
    ),
    pytest.mark.skipif(
        not _h5py_available(),
        reason='h5py not installed in this venv',
    ),
]


# ============================================================
# Construction + depth filter
# ============================================================

def _make_small_index(require_depth=True, max_pairs_per_scene=50):
    from datasets.megadepth_index import MegaDepthIndexWithDepth
    return MegaDepthIndexWithDepth(
        indices_root=str(INDICES_ROOT),
        phoenix_root=str(PHOENIX_ROOT),
        scenes=['0000', '0001'],
        overlap_bins=('0.3_0.5', '0.5_0.7'),
        overlap_range=(0.3, 0.7),
        max_pairs_per_scene=max_pairs_per_scene,
        image_size_max=512,
        seed=42,
        require_depth=require_depth,
    )


def test_construction_with_require_depth():
    """The dataset constructs and produces > 0 pairs after the depth filter."""
    ds = _make_small_index(require_depth=True)
    assert ds.npairs > 0, 'expected > 0 pairs after depth filter'
    print(f'  npairs = {ds.npairs}, nimg = {ds.nimg}')


def test_require_depth_reduces_pair_count():
    """require_depth=True can only remove pairs, never add; the filtered count
    must be <= the unfiltered count."""
    keep_all = _make_small_index(require_depth=False, max_pairs_per_scene=10000)
    filtered = _make_small_index(require_depth=True, max_pairs_per_scene=10000)
    assert filtered.npairs <= keep_all.npairs, (
        f'filtered ({filtered.npairs}) must be <= unfiltered ({keep_all.npairs})'
    )
    # Both endpoints in the kept pairs must have depth_path resolved.
    for scene_idx, pair_idx in filtered._global_pairs[:20]:
        sd = filtered._scene_data[scene_idx]
        idx0, idx1, _ = sd['pairs'][pair_idx]
        assert sd['resolved'][idx0]['depth_path'] is not None
        assert sd['resolved'][idx1]['depth_path'] is not None
    print(f'  unfiltered = {keep_all.npairs}, depth-filtered = {filtered.npairs}')


# ============================================================
# get_pair returns the right schema
# ============================================================

def test_get_pair_schema():
    """The metadata dict has aflow (H, W, 2), mask (H, W), and the camera
    metadata that PairLoader passes through."""
    ds = _make_small_index()
    img1, img2, meta = ds.get_pair(0)

    from PIL import Image
    assert isinstance(img1, Image.Image)
    assert isinstance(img2, Image.Image)

    H1, W1 = img1.size[1], img1.size[0]

    # aflow shape and dtype must match what PairLoader expects
    # (transformer-r2d2/tools/dataloader.py line 121).
    assert meta['aflow'].shape == (H1, W1, 2), (
        f'aflow shape {meta["aflow"].shape} != ({H1}, {W1}, 2)'
    )
    assert meta['aflow'].dtype == np.float32

    # mask: present, (H, W), uint8.
    assert 'mask' in meta, 'depth-aware get_pair must return mask'
    assert meta['mask'].shape == (H1, W1), (
        f'mask shape {meta["mask"].shape} != ({H1}, {W1})'
    )
    assert meta['mask'].dtype == np.uint8

    for k in ('K1', 'K2', 'F'):
        assert meta[k].shape == (3, 3) and meta[k].dtype == np.float32
    assert meta['R'].shape == (3, 3)
    assert meta['t'].shape == (3,)
    assert isinstance(meta['scene'], str)


def test_aflow_values_lie_inside_img2():
    """Where mask is True, aflow[y,x] must point inside img2's bounds."""
    ds = _make_small_index()
    for idx in range(min(3, ds.npairs)):
        img1, img2, meta = ds.get_pair(idx)
        W2, H2 = img2.size
        aflow = meta['aflow']
        mask = meta['mask'].astype(bool)
        if not mask.any():
            continue
        valid_x = aflow[..., 0][mask]
        valid_y = aflow[..., 1][mask]
        assert (valid_x >= 0).all() and (valid_x < W2).all(), (
            f'pair {idx}: x out of [0, {W2})'
        )
        assert (valid_y >= 0).all() and (valid_y < H2).all(), (
            f'pair {idx}: y out of [0, {H2})'
        )
        # Also require that the depth filter actually accepted some pixels.
        assert mask.sum() > 100, (
            f'pair {idx}: only {mask.sum()} valid pixels — depth filter too strict?'
        )


def test_aflow_satisfies_epipolar_constraint():
    """For a sample of valid (x, y) pairs from the depth-warp, the resulting
    cross-image correspondence must satisfy x2^T F x1 ~= 0 (within RANSAC
    tolerance — the depth maps have noise and PINHOLE-K is an approximation)."""
    ds = _make_small_index()
    for idx in range(min(3, ds.npairs)):
        _, _, meta = ds.get_pair(idx)
        aflow, mask, F = meta['aflow'], meta['mask'].astype(bool), meta['F']
        if not mask.any():
            continue
        ys, xs = np.nonzero(mask)
        sample = np.linspace(0, len(ys) - 1, num=min(50, len(ys)), dtype=int)
        x1 = np.stack([xs[sample], ys[sample], np.ones_like(xs[sample])], axis=1).astype(np.float64)
        x2_xy = aflow[ys[sample], xs[sample]]
        x2 = np.concatenate([x2_xy, np.ones((len(sample), 1), dtype=np.float64)], axis=1)
        residuals = np.einsum('ij,jk,ik->i', x2, F, x1)
        # The threshold here is generous: depth noise + PINHOLE approximation
        # vs published intrinsics can give residuals in the low 1e0 range.
        median_res = float(np.median(np.abs(residuals)))
        assert median_res < 5.0, (
            f'pair {idx}: median |x2^T F x1| = {median_res:.2f}, expected < 5'
        )


# ============================================================
# Plays nicely with PairLoader downstream
# ============================================================

def test_dataset_base_interface():
    """get_filename, get_image, get_key all behave per the R2D2 contract."""
    from datasets.pair_dataset import PairDataset
    from datasets.megadepth_index import MegaDepthIndex
    ds = _make_small_index()
    assert isinstance(ds, PairDataset)
    assert isinstance(ds, MegaDepthIndex)  # subclass relationship preserved
    assert Path(ds.get_filename(0)).exists()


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
    if not _h5py_available():
        print('SKIP: h5py not installed.')
        sys.exit(0)

    tests = [
        test_construction_with_require_depth,
        test_require_depth_reduces_pair_count,
        test_get_pair_schema,
        test_aflow_values_lie_inside_img2,
        test_aflow_satisfies_epipolar_constraint,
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
