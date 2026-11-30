"""MegaDepth pair dataset that reads LoFTR-style ``scene_info_*.npz`` indices.

Ported from ``idea1-deformable-epipolar/datasets/megadepth_index.py`` for
Phase 2b of Chapter 6 (deformable + epipolar supervision).

Differences from the idea1 version:

* Inherits from ``transformer-r2d2/datasets/pair_dataset.py::PairDataset``
  (the R2D2-lineage base) rather than idea1's slim base, so the dataset
  plugs straight into ``tools/dataloader.py::PairLoader``.
* Inlines ``_fundamental_from_pose`` so no pycolmap dependency is pulled in.
* Adds an explicit ``overlap_range`` filter applied at index-build time.
  Phase 2b default is ``(0.3, 0.7)`` per the locked plan.

The npz format (LoFTR / RoMa / DKM redistribution) gives us, per scene:

* ``image_paths``  - sparse object array indexed by image local id;
                     entries are paths under ``Undistorted_SfM/<scene>/images/``.
* ``depth_paths``  - same shape; paths under ``phoenix/S6/zl548/...``.
* ``intrinsics``   - same shape; 3x3 PINHOLE K per image.
* ``poses``        - same shape; 4x4 world->camera per image.
* ``pair_infos``   - list of ``(np.array([idx0, idx1]), overlap, bbox)``.

The user holds the indices at::

    D:/MegaDepth_v1/megadepth_indices/scene_info_0.1_0.7/<scene>_<lo>_<hi>.npz
    D:/MegaDepth_v1/megadepth_indices/scene_info_val_1500/<scene>_<lo>_<hi>.npz
    D:/MegaDepth_v1/megadepth_indices/trainvaltest_list/{train,val,test}_list.txt

The npz ``image_paths`` reference ``Undistorted_SfM/...`` which the user
does not have. Every image basename is re-routed to the equivalent
``phoenix/S6/zl548/MegaDepth_v1/<scene>/dense{N}/imgs/<basename>.jpg``
that the user *does* have, from the original ``MegaDepth_v1.tar``. Depth
paths in the npz already point under ``phoenix/...`` and resolve as-is.
The depth maps were computed for the original (slightly distorted)
phoenix images, so pairing them with phoenix images is *more*
pixel-accurate than the published Undistorted_SfM pairing. The PINHOLE
intrinsics in the npz are an excellent approximation for most MegaDepth
scenes (which have negligible radial distortion).
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .pair_dataset import PairDataset


# ====================================================================
# Geometry helper (inlined; mirrors nets/epi_loss.py::fundamental_from_pose
# but operates on numpy arrays at dataset-build time, batch dim absent)
# ====================================================================

def _fundamental_from_pose(R: np.ndarray, t: np.ndarray,
                           K1: np.ndarray, K2: np.ndarray) -> np.ndarray:
    """Compute the fundamental matrix F = K2^{-T} [t]_x R K1^{-1}.

    Args:
        R:  (3, 3) relative rotation cam1 -> cam2.
        t:  (3,) relative translation cam1 -> cam2.
        K1, K2: (3, 3) camera intrinsics.

    Returns:
        F: (3, 3) fundamental matrix in pixel coordinates.
    """
    tx, ty, tz = float(t[0]), float(t[1]), float(t[2])
    Tx = np.array([
        [0.0, -tz,  ty],
        [ tz, 0.0, -tx],
        [-ty,  tx, 0.0],
    ], dtype=np.float64)
    E = Tx @ R.astype(np.float64)
    K2_inv_T = np.linalg.inv(K2.astype(np.float64)).T
    K1_inv = np.linalg.inv(K1.astype(np.float64))
    return K2_inv_T @ E @ K1_inv


# ====================================================================
# Filesystem helpers
# ====================================================================

def _read_scene_list(path: Path) -> List[str]:
    """Read a train/val/test list file. Each line is a stem like '0446_0.5_0.7'."""
    entries = []
    for raw in path.read_text().splitlines():
        s = raw.strip()
        if s and not s.startswith('#'):
            entries.append(s)
    return entries


def _build_image_lookup(phoenix_root: Path, scene: str) -> Dict[str, Path]:
    """Walk every ``dense{N}/imgs/`` for a scene, return basename(stem) -> Path."""
    scene_dir = phoenix_root / 'phoenix' / 'S6' / 'zl548' / 'MegaDepth_v1' / scene
    out: Dict[str, Path] = {}
    if not scene_dir.is_dir():
        return out
    for dense_dir in sorted(scene_dir.iterdir()):
        if not dense_dir.is_dir() or not dense_dir.name.startswith('dense'):
            continue
        imgs_dir = dense_dir / 'imgs'
        if not imgs_dir.is_dir():
            continue
        for img_path in imgs_dir.iterdir():
            if img_path.is_file():
                out.setdefault(img_path.stem, img_path)
    return out


# ====================================================================
# Dataset
# ====================================================================

class MegaDepthIndex(PairDataset):
    """LoFTR-style indexed MegaDepth pairs with epipolar metadata.

    Returns ``(img1, img2, metadata)`` from :meth:`get_pair`, with
    metadata = ``{aflow, K1, K2, R, t, F, scene}``. ``aflow`` is an
    identity placeholder (this class does not load depth) so that the
    standard ``PairLoader`` augmentation path can run through unchanged;
    the epipolar loss only consumes K1/K2/R/t/F.

    Args:
        indices_root:
            Directory containing ``scene_info_0.1_0.7/`` and
            ``trainvaltest_list/``. Default: ``D:/MegaDepth_v1/megadepth_indices``.
        phoenix_root:
            Directory containing ``phoenix/S6/zl548/MegaDepth_v1/``.
            Default: ``D:/MegaDepth_v1``.
        split:
            ``'train'``, ``'val'``, ``'test'``, or ``None``. When given,
            reads the list file from ``trainvaltest_list/`` and loads the
            matching npz files. When ``None``, falls back to
            ``scenes`` and ``overlap_bins``.
        scenes:
            Optional list of scene IDs. Used only when ``split`` is None.
        overlap_bins:
            Tuple of overlap-bin suffixes (e.g. ``('0.3_0.5', '0.5_0.7')``).
            Used only when ``split`` is None and ``scenes`` is given.
        overlap_range:
            ``(lo, hi)`` filter applied at the per-pair level using each
            pair's ``overlap`` field. Phase 2b default ``(0.3, 0.7)``.
            Set to ``None`` to disable.
        max_pairs_per_scene:
            Cap on pairs sampled from each (scene, bin) npz file.
        image_size_max:
            Resize so the longer image side does not exceed this.
        seed:
            RNG seed for the per-scene pair subsampling.
    """

    name = 'megadepth_index'

    def __init__(
        self,
        indices_root='D:/MegaDepth_v1/megadepth_indices',
        phoenix_root='D:/MegaDepth_v1',
        split: Optional[str] = None,
        scenes: Optional[List[str]] = None,
        overlap_bins: Tuple[str, ...] = ('0.1_0.3', '0.3_0.5', '0.5_0.7'),
        overlap_range: Optional[Tuple[float, float]] = (0.3, 0.7),
        max_pairs_per_scene: int = 2000,
        image_size_max: int = 1024,
        seed: int = 42,
    ):
        super().__init__()
        self.indices_root = Path(indices_root)
        self.phoenix_root = Path(phoenix_root)
        self.image_size_max = image_size_max
        self.overlap_range = overlap_range
        self._lookup_img_cache: Dict[str, Dict[str, Path]] = {}

        npz_files = self._resolve_npz_files(split, scenes, overlap_bins)
        if not npz_files:
            raise AssertionError(
                f'No npz files found for split={split}, scenes={scenes}, '
                f'bins={overlap_bins} under {self.indices_root}'
            )
        if split == 'train':
            # Refuse to train on any scene of LoFTR's val list (= the MegaDepth-1500 test scenes
            # 0015/0022, named explicitly as well) or its test list. Added 2026-10-11: every
            # earlier MD run loaded all 441 index files, test scenes included.
            list_dir = self.indices_root / 'trainvaltest_list'
            held_out = {'0015', '0022'} | {
                s.split('_')[0] for f in ('val_list.txt', 'test_list.txt')
                for s in _read_scene_list(list_dir / f)}
            leaked = sorted({p.stem.split('_')[0] for p in npz_files} & held_out)
            if leaked:
                raise AssertionError(f'split=train would load held-out scenes {leaked}')
            print(
                f'  [MegaDepthIndex] split=train: {len(npz_files)} index files; '
                f'held-out scenes {sorted(held_out)} not loaded',
                file=sys.stderr,
            )

        rng = np.random.RandomState(seed)
        self._scene_data: List[Dict] = []
        self._global_pairs: List[Tuple[int, int]] = []  # (scene_data_index, pair_index_within_scene)

        skipped_no_phoenix = 0
        dropped_overlap = 0
        for npz_path in npz_files:
            scene = npz_path.stem.split('_')[0]
            try:
                npz = np.load(npz_path, allow_pickle=True)
            except Exception as e:
                warnings.warn(f'Failed to load {npz_path}: {e}')
                continue

            image_lookup = self._image_lookup(scene)
            if not image_lookup:
                skipped_no_phoenix += 1
                continue

            ip = npz['image_paths']
            intr = npz['intrinsics']
            poses = npz['poses']
            pair_infos = npz['pair_infos']

            # Resolve every populated index to a phoenix image path + K + pose.
            resolved: Dict[int, Dict] = {}
            for i in range(len(ip)):
                rel = ip[i]
                if rel is None:
                    continue
                stem = os.path.splitext(os.path.basename(rel))[0]
                img_path = image_lookup.get(stem)
                if img_path is None or not img_path.exists():
                    continue
                K = intr[i]
                pose = poses[i]
                if K is None or pose is None:
                    continue
                resolved[i] = {
                    'image_path': img_path,
                    'K': np.asarray(K, dtype=np.float64),
                    'pose': np.asarray(pose, dtype=np.float64),
                    'stem': stem,
                }

            if not resolved:
                continue

            # Build the per-scene pair list, applying the overlap-range filter
            # at this stage so the count we report is post-filter.
            valid_pairs: List[Tuple[int, int, float]] = []
            for pair in pair_infos:
                idx0, idx1 = int(pair[0][0]), int(pair[0][1])
                if idx0 not in resolved or idx1 not in resolved:
                    continue
                overlap = float(pair[1]) if len(pair) > 1 else 0.0
                if self.overlap_range is not None:
                    lo, hi = self.overlap_range
                    if overlap < lo or overlap > hi:
                        dropped_overlap += 1
                        continue
                valid_pairs.append((idx0, idx1, overlap))
            if not valid_pairs:
                continue

            if len(valid_pairs) > max_pairs_per_scene:
                idxs = rng.choice(len(valid_pairs), max_pairs_per_scene, replace=False)
                valid_pairs = [valid_pairs[i] for i in idxs]

            scene_data = {
                'scene': scene,
                'npz_path': str(npz_path),
                'resolved': resolved,
                'pairs': valid_pairs,
            }
            scene_idx = len(self._scene_data)
            self._scene_data.append(scene_data)
            for k in range(len(valid_pairs)):
                self._global_pairs.append((scene_idx, k))

        if skipped_no_phoenix:
            print(
                f'  [MegaDepthIndex] skipped {skipped_no_phoenix} npz files '
                f'whose phoenix scene tree is missing',
                file=sys.stderr,
            )
        if dropped_overlap:
            print(
                f'  [MegaDepthIndex] dropped {dropped_overlap} pairs outside '
                f'overlap_range={self.overlap_range}',
                file=sys.stderr,
            )

        self.npairs = len(self._global_pairs)
        self.nimg = sum(len(s['resolved']) for s in self._scene_data)
        # Required by R2D2's Dataset base class.
        self.root = str(self.phoenix_root)
        self.img_dir = ''
        if self.npairs == 0:
            raise AssertionError(
                f'MegaDepthIndex resolved 0 pairs; checked {len(npz_files)} npz files '
                f'against phoenix root {self.phoenix_root}'
            )
        print(
            f'  [MegaDepthIndex] {len(self._scene_data)} scenes, '
            f'{self.nimg} images, {self.npairs} pairs '
            f'(overlap_range={self.overlap_range})',
            file=sys.stderr,
        )

    # ---- npz file resolution -----------------------------------------

    def _resolve_npz_files(
        self,
        split: Optional[str],
        scenes: Optional[List[str]],
        overlap_bins: Tuple[str, ...],
    ) -> List[Path]:
        train_dir = self.indices_root / 'scene_info_0.1_0.7'
        val_dir = self.indices_root / 'scene_info_val_1500'
        list_dir = self.indices_root / 'trainvaltest_list'

        if split is not None:
            if split == 'train':
                stems = _read_scene_list(list_dir / 'train_list.txt')
                base = train_dir
            elif split == 'val':
                stems = _read_scene_list(list_dir / 'val_list.txt')
                base = val_dir
            elif split == 'test':
                stems = _read_scene_list(list_dir / 'test_list.txt')
                base = train_dir
            else:
                raise ValueError(f'unknown split: {split}')
            files = [base / f'{s}.npz' for s in stems]
            return [f for f in files if f.exists()]

        if scenes is None:
            return sorted(train_dir.glob('*.npz'))
        out: List[Path] = []
        for s in scenes:
            for b in overlap_bins:
                cand = train_dir / f'{s}_{b}.npz'
                if cand.exists():
                    out.append(cand)
        return out

    def _image_lookup(self, scene: str) -> Dict[str, Path]:
        if scene not in self._lookup_img_cache:
            self._lookup_img_cache[scene] = _build_image_lookup(self.phoenix_root, scene)
        return self._lookup_img_cache[scene]

    # ---- R2D2 Dataset interface --------------------------------------

    def get_key(self, img_idx):
        return f'megadepth-index/{img_idx}'

    def get_filename(self, img_idx, root=None):
        if isinstance(img_idx, tuple):
            return tuple(self.get_filename(i) for i in img_idx)
        scene_idx, pair_idx = self._global_pairs[img_idx]
        scene_data = self._scene_data[scene_idx]
        idx0, _idx1, _ = scene_data['pairs'][pair_idx]
        return str(scene_data['resolved'][idx0]['image_path'])

    def get_image(self, img_idx):
        if isinstance(img_idx, tuple):
            return tuple(self.get_image(i) for i in img_idx)
        return Image.open(self.get_filename(img_idx)).convert('RGB')

    def _resize(self, img, K):
        w, h = img.size
        scale = min(self.image_size_max / max(w, h), 1.0)
        if scale >= 1.0:
            return img, K
        new_w, new_h = round(w * scale), round(h * scale)
        try:
            img = img.resize((new_w, new_h), Image.LANCZOS)
        except AttributeError:
            img = img.resize((new_w, new_h), Image.BICUBIC)
        K_scaled = K.copy()
        K_scaled[0, 0] *= new_w / w
        K_scaled[1, 1] *= new_h / h
        K_scaled[0, 2] *= new_w / w
        K_scaled[1, 2] *= new_h / h
        return img, K_scaled

    def get_pair(self, idx, output=()):
        scene_idx, pair_idx = self._global_pairs[idx]
        scene_data = self._scene_data[scene_idx]
        idx0, idx1, _overlap = scene_data['pairs'][pair_idx]
        info0 = scene_data['resolved'][idx0]
        info1 = scene_data['resolved'][idx1]

        img1 = Image.open(info0['image_path']).convert('RGB')
        img2 = Image.open(info1['image_path']).convert('RGB')
        K1 = info0['K'].astype(np.float32)
        K2 = info1['K'].astype(np.float32)
        pose1 = info0['pose']  # world -> cam1
        pose2 = info1['pose']  # world -> cam2

        img1, K1 = self._resize(img1, K1)
        img2, K2 = self._resize(img2, K2)

        # Relative pose cam1 -> cam2:  T_12 = pose2 @ inv(pose1)
        T_12 = pose2 @ np.linalg.inv(pose1)
        R = T_12[:3, :3].astype(np.float32)
        t = T_12[:3, 3].astype(np.float32)
        F = _fundamental_from_pose(R, t, K1, K2).astype(np.float32)

        # Identity placeholder aflow so the existing PairLoader path works.
        # Epipolar loss does not consume aflow; only K1/K2/R/t/F.
        # Shape convention here is (H, W, 2) — what transformer-r2d2's
        # PairLoader expects on input. The loader transposes to (2, H, W)
        # internally before returning.
        H, W = img1.size[1], img1.size[0]
        yy, xx = np.mgrid[0:H, 0:W]
        aflow = np.stack(
            [xx.astype(np.float32), yy.astype(np.float32)], axis=-1
        )  # (H, W, 2) holding (x, y)

        return img1, img2, dict(
            aflow=aflow,
            K1=K1,
            K2=K2,
            R=R,
            t=t,
            F=F,
            scene=scene_data['scene'],
        )


# ====================================================================
# Depth helpers (Phase 2c — depth-warped correspondence supervision)
# ====================================================================

def _build_depth_lookup(phoenix_root: Path, scene: str) -> Dict[str, Path]:
    """Walk every ``dense{N}/depths/`` for a scene, return basename(stem) -> Path."""
    scene_dir = phoenix_root / 'phoenix' / 'S6' / 'zl548' / 'MegaDepth_v1' / scene
    out: Dict[str, Path] = {}
    if not scene_dir.is_dir():
        return out
    for dense_dir in sorted(scene_dir.iterdir()):
        if not dense_dir.is_dir() or not dense_dir.name.startswith('dense'):
            continue
        depths_dir = dense_dir / 'depths'
        if not depths_dir.is_dir():
            continue
        for d_path in depths_dir.iterdir():
            if d_path.is_file() and d_path.suffix == '.h5':
                out.setdefault(d_path.stem, d_path)
    return out


def _read_megadepth_depth(path):
    """Load a MegaDepth ``.h5`` depth map. Returns ``None`` on missing/failure."""
    try:
        import h5py
    except ImportError:
        raise ImportError(
            'h5py is required for MegaDepthIndexWithDepth. '
            'Install with: pip install h5py'
        )
    if path is None or not Path(path).exists():
        return None
    try:
        with h5py.File(path, 'r') as f:
            key = 'depth' if 'depth' in f else list(f.keys())[0]
            depth = np.asarray(f[key], dtype=np.float32)
        return depth
    except Exception as e:
        warnings.warn(f'failed to read {path}: {e}')
        return None


def compute_aflow_from_depth(
    depth1: np.ndarray,
    depth2: np.ndarray,
    K1: np.ndarray,
    K2: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    consistency_thresh: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project image-1 pixels into image 2 via depth and the rigid pose.

    Returns ``(aflow [2, H1, W1], valid [H1, W1])`` — note the channel-first
    aflow convention; callers transpose to ``(H, W, 2)`` if needed.
    """
    H1, W1 = depth1.shape
    H2, W2 = depth2.shape

    yy, xx = np.meshgrid(
        np.arange(H1, dtype=np.float32),
        np.arange(W1, dtype=np.float32),
        indexing='ij',
    )
    z1 = depth1
    valid = np.isfinite(z1) & (z1 > 0)

    fx1, fy1, cx1, cy1 = K1[0, 0], K1[1, 1], K1[0, 2], K1[1, 2]
    X1 = (xx - cx1) * z1 / fx1
    Y1 = (yy - cy1) * z1 / fy1
    Z1 = z1
    P = np.stack([X1, Y1, Z1], axis=0)
    P_flat = P.reshape(3, -1)
    Q_flat = R @ P_flat + t[:, None]
    Q = Q_flat.reshape(3, H1, W1)

    fx2, fy2, cx2, cy2 = K2[0, 0], K2[1, 1], K2[0, 2], K2[1, 2]
    z2_proj = Q[2]
    in_front = z2_proj > 1e-6
    u = fx2 * Q[0] / np.where(in_front, z2_proj, 1.0) + cx2
    v = fy2 * Q[1] / np.where(in_front, z2_proj, 1.0) + cy2
    in_bounds = (u >= 0) & (u < W2) & (v >= 0) & (v < H2)
    valid = valid & in_front & in_bounds

    if np.any(valid):
        u_int = np.clip(np.round(u), 0, W2 - 1).astype(np.int64)
        v_int = np.clip(np.round(v), 0, H2 - 1).astype(np.int64)
        d2 = depth2[v_int, u_int]
        consistent = np.isfinite(d2) & (d2 > 0)
        if np.any(consistent):
            rel_err = np.abs(z2_proj - d2) / np.where(d2 > 0, d2, 1.0)
            consistent = consistent & (rel_err < consistency_thresh)
        valid = valid & consistent

    aflow = np.stack(
        [np.where(valid, u, 0.0), np.where(valid, v, 0.0)], axis=0
    ).astype(np.float32)
    return aflow, valid.astype(bool)


# ====================================================================
# Depth-aware variant
# ====================================================================

class MegaDepthIndexWithDepth(MegaDepthIndex):
    """LoFTR-style indexed MegaDepth pairs WITH depth-warped dense ``aflow``.

    Used by Chapter 6 Phase 2c (depth-warped correspondence supervision)
    in conjunction with the default ``r2d2_multi`` loss recipe. The
    contrast against Phase 2b's :class:`MegaDepthIndex` is purely the
    supervision signal: same pair sampling, same hyper-config, but the
    ``aflow`` returned here is computed from real ground-truth depth and
    the rigid relative pose, so ``ReliabilityLoss / CosimLoss / PeakyLoss
    / HardTripletLoss`` see real cross-image correspondences instead of
    synthetic-warp identity placeholders.

    The metadata dict additionally carries a ``mask`` field consumed by
    ``tools/dataloader.py::PairLoader`` (line 78) so that pixels with no
    valid depth back-projection are correctly nan'd out before the loss
    samplers run.

    Args:
        require_depth:
            If ``True`` (Phase 2c locked default), pairs whose either
            endpoint has no resolved ``.h5`` depth file are dropped at
            index-build time. If ``False``, those pairs are kept and the
            ``get_pair`` fallback returns an identity placeholder
            ``aflow`` + an all-zero ``valid`` mask, which means the
            R2D2 loss samplers reject every pixel — effectively wasted
            batches.
        consistency_thresh:
            Relative depth-consistency threshold used inside
            :func:`compute_aflow_from_depth` to drop occluded pixels.
            Default 0.05 follows LoFTR / RoMa.
        *args, **kwargs:
            Forwarded to :class:`MegaDepthIndex`. The Phase 2b defaults
            (``indices_root``, ``phoenix_root``, ``overlap_range=(0.3,
            0.7)``, ``image_size_max=1024``) apply here too.
    """

    name = 'megadepth_index_with_depth'

    def __init__(
        self,
        *args,
        require_depth: bool = True,
        consistency_thresh: float = 0.05,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.consistency_thresh = consistency_thresh
        self._lookup_depth_cache: Dict[str, Dict[str, Path]] = {}

        # Resolve depth_path for every entry in _scene_data[*]['resolved'].
        # The parent class only resolves images; we walk the depths/ tree
        # here so the parent stays untouched for Phase 2b.
        for sd in self._scene_data:
            scene = sd['scene']
            depth_lookup = self._depth_lookup(scene)
            for info in sd['resolved'].values():
                info['depth_path'] = depth_lookup.get(info['stem'])

        if require_depth:
            kept: List[Tuple[int, int]] = []
            for scene_idx, pair_idx in self._global_pairs:
                sd = self._scene_data[scene_idx]
                idx0, idx1, _ = sd['pairs'][pair_idx]
                d0 = sd['resolved'][idx0].get('depth_path')
                d1 = sd['resolved'][idx1].get('depth_path')
                if d0 is not None and d1 is not None:
                    kept.append((scene_idx, pair_idx))
            dropped = len(self._global_pairs) - len(kept)
            if dropped:
                print(
                    f'  [MegaDepthIndexWithDepth] dropped {dropped} pairs '
                    f'with missing depth files',
                    file=sys.stderr,
                )
            self._global_pairs = kept
            self.npairs = len(self._global_pairs)
            if self.npairs == 0:
                raise AssertionError(
                    'MegaDepthIndexWithDepth(require_depth=True) kept 0 pairs '
                    'after dropping missing-depth pairs; verify the phoenix '
                    'depths/ tree is present'
                )
            print(
                f'  [MegaDepthIndexWithDepth] {self.npairs} pairs survive '
                f'depth filter',
                file=sys.stderr,
            )

    def _depth_lookup(self, scene: str) -> Dict[str, Path]:
        if scene not in self._lookup_depth_cache:
            self._lookup_depth_cache[scene] = _build_depth_lookup(self.phoenix_root, scene)
        return self._lookup_depth_cache[scene]

    def get_pair(self, idx, output=()):
        scene_idx, pair_idx = self._global_pairs[idx]
        scene_data = self._scene_data[scene_idx]
        idx0, idx1, _overlap = scene_data['pairs'][pair_idx]
        info0 = scene_data['resolved'][idx0]
        info1 = scene_data['resolved'][idx1]

        img1 = Image.open(info0['image_path']).convert('RGB')
        img2 = Image.open(info1['image_path']).convert('RGB')
        K1 = info0['K'].astype(np.float64)
        K2 = info1['K'].astype(np.float64)
        pose1 = info0['pose']  # world -> cam1
        pose2 = info1['pose']  # world -> cam2

        depth1 = _read_megadepth_depth(info0.get('depth_path'))
        depth2 = _read_megadepth_depth(info1.get('depth_path'))

        T_12 = pose2 @ np.linalg.inv(pose1)
        R = T_12[:3, :3].astype(np.float32)
        t = T_12[:3, 3].astype(np.float32)

        if depth1 is None or depth2 is None:
            # require_depth=False fallback: identity-like aflow + all-zero mask
            # means the R2D2 samplers reject every pixel, so this batch is
            # effectively skipped without crashing the loader.
            W1, H1 = img1.size
            yy, xx = np.mgrid[0:H1, 0:W1]
            aflow_chw = np.stack(
                [xx.astype(np.float32), yy.astype(np.float32)], axis=0
            )  # (2, H, W) channel-first
            valid = np.zeros((H1, W1), dtype=bool)
        else:
            aflow_chw, valid = compute_aflow_from_depth(
                depth1, depth2, K1, K2, R, t,
                consistency_thresh=self.consistency_thresh,
            )

        # Resize images + intrinsics to image_size_max (matches parent class).
        img1, K1_scaled = self._resize(img1, K1)
        img2, K2_scaled = self._resize(img2, K2)
        W1_new, H1_new = img1.size
        W2_new, H2_new = img2.size

        # Resample aflow + mask to resized img1 grid; rescale aflow values
        # so they index into the resized img2 grid.
        if depth1 is not None and depth2 is not None:
            ax_native = aflow_chw[0]
            ay_native = aflow_chw[1]
            H1_native, W1_native = ax_native.shape

            if (H1_native, W1_native) != (H1_new, W1_new):
                ax = np.asarray(
                    Image.fromarray(ax_native).resize((W1_new, H1_new), Image.NEAREST),
                    dtype=np.float32,
                )
                ay = np.asarray(
                    Image.fromarray(ay_native).resize((W1_new, H1_new), Image.NEAREST),
                    dtype=np.float32,
                )
                v_img = Image.fromarray(valid.astype(np.uint8)).resize(
                    (W1_new, H1_new), Image.NEAREST
                )
                valid = np.asarray(v_img).astype(bool)
            else:
                ax = ax_native.astype(np.float32)
                ay = ay_native.astype(np.float32)

            sx = W2_new / max(1, depth2.shape[1])
            sy = H2_new / max(1, depth2.shape[0])
            ax = ax * sx
            ay = ay * sy
        else:
            # Fallback path: identity aflow already at (W1, H1) of the
            # original image; resize parent already capped the image size.
            yy, xx = np.mgrid[0:H1_new, 0:W1_new]
            ax = xx.astype(np.float32)
            ay = yy.astype(np.float32)
            valid = np.zeros((H1_new, W1_new), dtype=bool)

        # PairLoader expects (H, W, 2) aflow with (x, y) ordering.
        aflow = np.stack([ax, ay], axis=-1).astype(np.float32)
        # mask is consumed by PairLoader.__getitem__ (line 78) — uint8 bool.
        mask = valid.astype(np.uint8)

        K1_f32 = K1_scaled.astype(np.float32)
        K2_f32 = K2_scaled.astype(np.float32)
        F = _fundamental_from_pose(R, t, K1_f32, K2_f32).astype(np.float32)

        return img1, img2, dict(
            aflow=aflow,
            mask=mask,
            K1=K1_f32,
            K2=K2_f32,
            R=R,
            t=t,
            F=F,
            scene=scene_data['scene'],
        )
