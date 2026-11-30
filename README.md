# r2d2transformer

Transformer backbones for [R2D2](https://github.com/naver/r2d2) local feature learning.

This repository is a modified version of NAVER's R2D2 (Revaud et al., NeurIPS 2019). It replaces
R2D2's fully convolutional backbone with a MiT-B2 (SegFormer) transformer encoder, adds variants
built on multi-scale deformable attention, and adds a MegaDepth training source with
depth-warped pairs. It is the code for Amit Sharma, *Supervision, Not Architecture: A Controlled
Study of Transformer Backbones for Local Feature Learning*, VISAPP 2027.

## Networks

All networks are in `nets/patchnet.py` and are chosen with `--net`.

| `--net` | Description |
|---|---|
| `Transform_Quad_L2Net_ConfCFS()` (default) | MiT-B2 encoder with a convolutional stem, multi-scale fusion and learned upsampling back to full resolution. Options: `stem_stride` (4, 2 or 1) and `learned_upsample` (True or False). |
| `Hybrid_ConvDet_TransDesc_ConfCFS()` | R2D2's convolutional network for the detector and the transformer for the descriptor. |
| `DeformableTransform_Quad_L2Net_ConfCFS()` | Multi-scale deformable attention (as in Deformable DETR) in place of MiT-B2, trained from scratch. |
| `DeformableRefinedTransform_Quad_L2Net_ConfCFS()` | MiT-B2 followed by a deformable-attention encoder. |
| `Quad_L2Net_ConfCFS()` | The original R2D2 network. |

The deformable attention is written in plain PyTorch, so no compiled CUDA extension is needed.
The other classes in `nets/patchnet.py` (PVT, ViT, DINOv2, full SegFormer) are earlier
experiments and are less tested.

## Setup

Tested with Python 3.11, PyTorch 2.11, torchvision 0.26, timm 1.0, mmcv-lite 2.2 and
mmengine 0.10:

```bash
pip install torch torchvision timm mmcv-lite mmengine numpy pillow tqdm matplotlib h5py
```

Full `mmcv` and `mmsegmentation` are needed only for `TransformerFeatureExtractorSeg`.

**Pretrained MiT-B2 weights.** Download the SegFormer MiT-B2 ADE20K checkpoint from OpenMMLab:

```
https://download.openmmlab.com/mmsegmentation/v0.5/segformer/segformer_mit-b2_512x512_160k_ade20k/segformer_mit-b2_512x512_160k_ade20k_20210726_112103-cbd414ac.pth
```

By default `train.py` looks for it in a folder called `mmseg_config_checkpoint` next to the
repository:

```
parent/
├── r2d2transformer/
└── mmseg_config_checkpoint/
    └── segformer_mit-b2_512x512_160k_ade20k_20210726_112103-cbd414ac.pth
```

You can point to another location with `--pretrained-backbone-path`. The stem is not loaded
because its shape differs from SegFormer's; it is trained from scratch.

## Training data

- **R2D2 data (`W A S F`).** Create a `data/` folder (or a link to one with at least 15 GB free)
  and run `bash download_training_data.sh`, the script from R2D2.
- **MegaDepth (`MD`, depth-warped pairs).** Needs the MegaDepth v1 images and depth maps
  (`phoenix/S6/zl548/MegaDepth_v1/<scene>/dense*/`) and LoFTR's scene indices
  (`scene_info_0.1_0.7/` and `trainvaltest_list/`). Pass their locations with
  `--megadepth-phoenix-root` and `--megadepth-indices-root`. With the default
  `--megadepth-split train`, only LoFTR's training scenes are loaded, and training stops if a
  validation or test scene would be loaded. This keeps out scenes 0015 and 0022, which make up
  the MegaDepth-1500 test set.

## Training

Checkpoints are saved once per epoch as `<save-path><epoch>`, e.g. `model.pt0`, `model.pt1`, ...

R2D2 data, 50 epochs:

```bash
python train.py --train-data W A S F --save-path models/base/model.pt --epochs 50 --bs 16 --gpu 0
```

Depth-warped MegaDepth, 3 epochs:

```bash
python train.py --train-data MD \
    --megadepth-indices-root /path/to/MegaDepth_v1/megadepth_indices \
    --megadepth-phoenix-root /path/to/MegaDepth_v1 \
    --megadepth-max-pairs-per-scene 2700 \
    --save-path models/depthflow/model.pt --epochs 3 --bs 16 --gpu 0
```

Resume an interrupted run with `--resume <checkpoint>`.

The default loss is R2D2's (reliability/AP, cosine similarity and peakiness) **plus a hard
triplet loss** (weight 0.5, margin 0.2), which the original R2D2 does not use. `--loss` takes
a different loss string, and `--loss-recipe` selects experimental alternatives (see
`python train.py --help`).

`Hybrid_ConvDet_TransDesc_ConfCFS` has no sub-pixel head, so train it with a loss that leaves
out the (zero-weight) `SubPixelLocLoss` term:

```bash
python train.py --net "Hybrid_ConvDet_TransDesc_ConfCFS()" --train-data W A S F \
    --save-path models/hybrid/model.pt --epochs 50 --bs 16 --gpu 0 \
    --loss "MultiLoss(1, ReliabilityLoss(\`sampler\`, base=0.5, nq=20), 1, CosimLoss(N=\`N\`), 1, PeakyLoss(N=\`N\`), 0.5, HardTripletLoss(margin=0.2))"
```

## Extracting features

```bash
python extract.py --model models/base/model.pt49 --images path/to/image.jpg --top-k 5000
```

For each image this writes `<image>.<tag>` next to it (`--tag` defaults to `transformer`): a
NumPy `.npz` file with `keypoints` (x, y, scale), `descriptors` (128-d), `scores` and `imsize`.
NAVER's original R2D2 model is included as `models/r2d2_WASF_N16.pt` and works with the same
command. Trained transformer checkpoints are not included.

Evaluation scripts (HPatches, MegaDepth-1500, Aachen Day-Night) are not part of this repository.

## Tests

```bash
python -m pytest tests/
```

Tests that need the MegaDepth data or a trained checkpoint are skipped when those are missing.

## Licence

R2D2 is copyright NAVER Corp. and released under
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) (non-commercial use only).
This modified version is released under the same licence; see `LICENSE`. Code taken from other
projects keeps its own licence; see `NOTICE`.

## Citation

```bibtex
@inproceedings{sharma2027supervision,
  author    = {Amit Sharma},
  title     = {Supervision, Not Architecture: A Controlled Study of Transformer Backbones
               for Local Feature Learning},
  booktitle = {Proceedings of the 22nd International Conference on Computer Vision Theory
               and Applications (VISAPP)},
  year      = {2027},
}

@inproceedings{r2d2,
  author    = {Jerome Revaud and Philippe Weinzaepfel and C{\'{e}}sar Roberto de Souza and
               Martin Humenberger},
  title     = {{R2D2:} Repeatable and Reliable Detector and Descriptor},
  booktitle = {NeurIPS},
  year      = {2019},
}
```
