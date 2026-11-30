# Copyright 2019-present NAVER Corp.
# CC BY-NC-SA 3.0
# Available only for non-commercial use

import os, pdb
from pathlib import Path
import torch
import torch.optim as optim


from tools import common, trainer
from tools.dataloader import *
from nets.patchnet import *
from nets.losses import *

# default_net = "Quad_L2Net_ConfCFS()"
# default_net = "Dino_V2_ConfCFS()"
# default_net = "TransformerFeatureExtractorSeg()"
default_net = "Transform_Quad_L2Net_ConfCFS()"

toy_db_debug = """SyntheticPairDataset(
    ImgFolder('imgs'), 
            'RandomScale(256,1024,can_upscale=True)', 
            'RandomTilting(0.5), PixelNoise(25)')"""

db_web_images = """SyntheticPairDataset(
    web_images, 
        'RandomScale(256,1024,can_upscale=True)',
        'RandomTilting(0.5), PixelNoise(25)')"""

db_aachen_images = """SyntheticPairDataset(
    aachen_db_images, 
        'RandomScale(256,1024,can_upscale=True)', 
        'RandomTilting(0.5), PixelNoise(25)')"""

db_aachen_style_transfer = """TransformedPairs(
    aachen_style_transfer_pairs,
            'RandomScale(256,1024,can_upscale=True), RandomTilting(0.5), PixelNoise(25)')"""

db_aachen_flow = "aachen_flow_pairs"

# MegaDepth pose-supervised pairs (Chapter 6 Phase 2b). Real image pairs
# with relative camera poses, used together with the EpipolarLoss. The
# constructor kwargs reference local variables defined below in __main__
# so that --megadepth-* CLI args control the dataset configuration.
db_megadepth_pairs = """MegaDepthIndex(
    indices_root=megadepth_indices_root,
    phoenix_root=megadepth_phoenix_root,
    split=megadepth_split,
    overlap_range=megadepth_overlap_range,
    max_pairs_per_scene=megadepth_max_pairs_per_scene,
    image_size_max=1024,
)"""

# MegaDepth pairs WITH depth-warped dense aflow + valid mask (Chapter 6 Phase 2c).
# Same indices/phoenix tree/overlap range as 'M', but get_pair() additionally
# loads .h5 depths and projects img1 pixels through depth + relative pose into
# img2, producing real ground-truth correspondences for the R2D2 multi-loss
# samplers. require_depth=True drops pairs whose either endpoint has no depth
# file at index-build time.
db_megadepth_with_depth = """MegaDepthIndexWithDepth(
    indices_root=megadepth_indices_root,
    phoenix_root=megadepth_phoenix_root,
    split=megadepth_split,
    overlap_range=megadepth_overlap_range,
    max_pairs_per_scene=megadepth_max_pairs_per_scene,
    image_size_max=1024,
    require_depth=True,
)"""

data_sources = dict(
    D = toy_db_debug,
    W = db_web_images,
    A = db_aachen_images,
    F = db_aachen_flow,
    S = db_aachen_style_transfer,
    M = db_megadepth_pairs,
    MD = db_megadepth_with_depth,
    )

default_dataloader = """PairLoader(CatPairDataset(`data`),
    scale   = 'RandomScale(256,1024,can_upscale=True)',
    distort = 'ColorJitter(0.2,0.2,0.2,0.1)',
    crop    = 'RandomCrop(192,192)')"""

default_sampler = """NghSampler2(ngh=7, subq=-8, subd=1, pos_d=3, neg_d=5, border=16,
                            subd_neg=-8,maxpool_pos=True)"""

default_loss = """MultiLoss(
        1, ReliabilityLoss(`sampler`, base=0.5, nq=20),
        1, CosimLoss(N=`N`),
        1, PeakyLoss(N=`N`),
        0.5, HardTripletLoss(margin=0.2),
        0.0, SubPixelLocLoss())"""

# Pure-epipolar loss recipe (Chapter 6 Phase 2b). Descriptors are trained
# only via the soft-argmax matcher inside EpipolarLoss (kappa=1.0 enables
# reliability-head modulation). PeakyLoss is kept as a survival floor for
# the repeatability head — without it the detector heads receive no
# gradient at all and collapse. NO AP/cosim/triplet — that is the whole
# point of the experiment.
pure_epi_loss = """MultiLoss(
        1, EpipolarLoss(kappa=1.0, n_query=512, temperature=0.1, max_distance=64.0, border=16),
        1, PeakyLoss(N=`N`))"""

# LoFTR-style focal-on-coarse-matches recipe (Chapter 6 Phase 2d).
# Descriptors are trained via focal cross-entropy on the coarse (stride-8)
# dual-softmax confidence matrix, with ground-truth matches quantised from
# depth-warped aflow — the loss family used by LoFTR / Efficient LoFTR /
# RoMa / RDD. SubPixelLocLoss is ACTIVE (weight 1, unlike r2d2_multi where
# it is 0.0): it is the fine-level refinement term of the recipe and owns
# the dedicated 3x3 subpix head exclusively (no gradient contention).
# PeakyLoss is kept as a survival floor for the repeatability head, same
# rationale as pure_epi. NO reliability/AP, cosim, or triplet terms — the
# focal coarse-match loss replaces them.
focal_coarse_loss = """MultiLoss(
        1, FocalCoarseLoss(alpha=0.25, gamma=2.0, temperature=0.1, coarse_stride=8),
        1, SubPixelLocLoss(),
        0.1, PeakyLoss(N=`N`))"""

# Additive focal + fine-window recipe (Chapter 6 Phase 2d follow-up, "E2").
# Unlike pure_epi and focal_coarse, this does NOT replace the R2D2 losses —
# it layers the LoFTR-style coarse and fine terms ON TOP of the Phase 2h
# w1-margin0.1 configuration (HardTripletLoss margin 0.1 at weight 1.0), the
# chapter's best transformer recipe.
#
# Rationale: Phase 2b (pure_epi) and Phase 2d (focal_coarse) both collapsed
# as pure *replacements*, while Chapter 4's epipolar term worked as an
# additive *regulariser* — a 3-point pattern. Keeping ReliabilityLoss and
# the detector heads supervised also avoids the extraction starvation that
# blocked Phase 2d's standard eval (reliability map was pure noise).
#
# FocalCoarseLoss adds cross-view coarse consistency; FineWindowLoss adds
# the sub-cell sharpening that stride-8 pooling cannot supply, via a
# parameter-free window-expectation operator rather than the inert 3x3
# subpix head (which learned to predict zero in Exp 2, 3a, 3b and 2d).
# SubPixelLocLoss is dropped entirely — FineWindowLoss supersedes it.
#
# Weight scale note: at init FineWindowLoss ~= E[delta^2] ~= 5.3 (targets are
# roughly uniform over +/-4 px) and FocalCoarseLoss ~= 1.5 falling to ~0.65,
# against an r2d2_multi total of ~0.475. The `--lambda-fine` / `--lambda-focal`
# defaults below are set so each new term contributes on the order of the
# existing total rather than swamping it; both are the first things to sweep.
focal_fine_additive_loss = """MultiLoss(
        1, ReliabilityLoss(`sampler`, base=0.5, nq=20),
        1, CosimLoss(N=`N`),
        1, PeakyLoss(N=`N`),
        1.0, HardTripletLoss(margin=0.1),
        `LFC`, FocalCoarseLoss(alpha=0.25, gamma=2.0, temperature=0.1, coarse_stride=8),
        `LFW`, FineWindowLoss(window_size=9, temperature=0.1, coarse_stride=8))"""


class MyTrainer(trainer.Trainer):
    """ This class implements the network training.
        Below is the function I need to overload to explain how to do the backprop.
    """
    def forward_backward(self, inputs):
        output = self.net(imgs=[inputs.pop('img1'),inputs.pop('img2')])
        allvars = dict(inputs, **output)
        loss, details = self.loss_func(**allvars)
        if torch.is_grad_enabled(): loss.backward()
        return loss, details



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser("Train R2D2")

    parser.add_argument("--data-loader", type=str, default=default_dataloader)
    parser.add_argument("--train-data", type=str, default=list('WASF'), nargs='+', 
        choices = set(data_sources.keys()))
    parser.add_argument("--net", type=str, default=default_net, help='network architecture')

    parser.add_argument("--pretrained", type=str, default="", help='pretrained model path')
    parser.add_argument("--pretrained-backbone-path", type=str, default="",
        help="Path to the pretrained MiT backbone .pth (mmseg format). "
             "Empty (default) resolves to the bundled MiT-B2 checkpoint at "
             "../mmseg_config_checkpoint/segformer_mit-b2_*.pth. "
             "For MiT-B3 etc., point this at the matching checkpoint.")
    parser.add_argument("--save-path", type=str, required=True, help='model save_path path')
    parser.add_argument("--resume", type=str, default="", help='resume from a full checkpoint (model + optimizer + scheduler + epoch)')
    
    parser.add_argument("--loss", type=str, default=default_loss, help="loss function")
    parser.add_argument("--loss-recipe", type=str, default="r2d2_multi",
        choices=["r2d2_multi", "pure_epi", "focal_coarse", "focal_fine_additive"],
        help="Preset loss recipe. 'r2d2_multi' (default) uses --loss as-is. "
             "'pure_epi' (Ch6 Phase 2b) overrides --loss with EpipolarLoss + "
             "PeakyLoss only — descriptors trained via the epipolar matcher, "
             "detector heads kept alive by the peaky-loss survival floor. "
             "'focal_coarse' (Ch6 Phase 2d) overrides --loss with the "
             "LoFTR-style FocalCoarseLoss + SubPixelLocLoss + PeakyLoss "
             "survival floor — no reliability/cosim/triplet terms. "
             "'focal_fine_additive' (Ch6 Phase 2d follow-up) ADDS "
             "FocalCoarseLoss + FineWindowLoss on top of the Phase 2h "
             "w1-margin0.1 recipe — all R2D2 losses retained, so extraction "
             "stays viable; weights via --lambda-focal / --lambda-fine.")
    parser.add_argument("--lambda-focal", type=float, default=0.5,
        help="Weight on FocalCoarseLoss in the 'focal_fine_additive' recipe "
             "(ignored otherwise). Primary hyperparameter to sweep.")
    parser.add_argument("--lambda-fine", type=float, default=0.1,
        help="Weight on FineWindowLoss in the 'focal_fine_additive' recipe "
             "(ignored otherwise). The term starts near 5.3 (mean squared "
             "sub-cell offset), so this is scaled down accordingly.")
    parser.add_argument("--sampler", type=str, default=default_sampler, help="AP sampler")
    parser.add_argument("--N", type=int, default=16, help="patch size for repeatability")

    # MegaDepth dataset configuration (used only when --train-data includes 'M').
    parser.add_argument("--megadepth-indices-root", type=str,
        default="D:/MegaDepth_v1/megadepth_indices",
        help="Path to MegaDepth indices (scene_info_*.npz directories). "
             "Default targets the local D: drive; override on the server.")
    parser.add_argument("--megadepth-phoenix-root", type=str,
        default="D:/MegaDepth_v1",
        help="Path containing phoenix/S6/zl548/MegaDepth_v1/<scene>/dense*/ "
             "tree. Override to e.g. /path/to/MegaDepth_v1/.")
    parser.add_argument("--megadepth-overlap-min", type=float, default=0.3,
        help="Minimum pair overlap to keep (Phase 2b default 0.3).")
    parser.add_argument("--megadepth-overlap-max", type=float, default=0.7,
        help="Maximum pair overlap to keep (Phase 2b default 0.7).")
    parser.add_argument("--megadepth-max-pairs-per-scene", type=int, default=2000,
        help="Cap on pairs sampled per (scene, bin) npz file.")
    parser.add_argument("--megadepth-split", choices=["train", "all"], default="train",
        help="'train' (default since 2026-10-11) loads only LoFTR's train_list and aborts if any "
             "val/test scene (incl. the MegaDepth-1500 scenes 0015/0022) would be loaded. 'all' "
             "loads every index file, test scenes included: it reproduces runs before 2026-10-11.")

    parser.add_argument("--epochs", type=int, default=50, help='number of training epochs')
    parser.add_argument("--batch-size", "--bs", type=int, default=16, help="batch size")  # changed batch_size from 8 to 16.
    # parser.add_argument("--learning-rate", "--lr", type=str, default=6e-4)
    # parser.add_argument("--weight-decay", "--wd", type=float, default=0.0005)
    
    parser.add_argument("--threads", type=int, default=8, help='number of worker threads')
    parser.add_argument("--gpu", type=int, nargs='+', default=[0], help='-1 for CPU')
    
    args = parser.parse_args()
    
    iscuda = common.torch_set_gpu(args.gpu)
    common.mkdir_for(args.save_path)

    # Apply loss recipe override (Phase 2b / Phase 2d).
    if args.loss_recipe == 'pure_epi':
        print(">> Loss recipe 'pure_epi': overriding --loss with EpipolarLoss + PeakyLoss")
        args.loss = pure_epi_loss
    elif args.loss_recipe == 'focal_coarse':
        print(">> Loss recipe 'focal_coarse': overriding --loss with "
              "FocalCoarseLoss + SubPixelLocLoss + PeakyLoss")
        args.loss = focal_coarse_loss
    elif args.loss_recipe == 'focal_fine_additive':
        print(">> Loss recipe 'focal_fine_additive': overriding --loss with "
              "r2d2_multi (w1-margin0.1) + "
              f"{args.lambda_focal}*FocalCoarseLoss + "
              f"{args.lambda_fine}*FineWindowLoss")
        args.loss = focal_fine_additive_loss

    # Create data loader. MegaDepth dataset locals must exist before eval()
    # so the db_megadepth_pairs template can reference them.
    from datasets import *
    megadepth_indices_root = args.megadepth_indices_root
    megadepth_phoenix_root = args.megadepth_phoenix_root
    megadepth_overlap_range = (args.megadepth_overlap_min, args.megadepth_overlap_max)
    megadepth_max_pairs_per_scene = args.megadepth_max_pairs_per_scene
    megadepth_split = None if args.megadepth_split == 'all' else args.megadepth_split
    db = [data_sources[key] for key in args.train_data]
    db = eval(args.data_loader.replace('`data`',','.join(db)).replace('\n',''))
    print("Training image database =", db)
    loader = threaded_loader(db, iscuda, args.threads, args.batch_size, shuffle=True)

    # create network
    print("\n>> Creating net = " + args.net) 
    net = eval(args.net)
    print(f" ( Model size: {common.model_size(net)/1000:.0f}K parameters )")

    # initialization
    if args.pretrained:
        checkpoint = torch.load(args.pretrained, lambda a,b:a)
        net.load_pretrained(checkpoint['state_dict'])
    # MiT-B2 pretrained loading: only architectures with the per-stage
    # `self.layers` ModuleList can absorb these weights (Transform_Quad_L2Net_ConfCFS,
    # Hybrid_ConvDet_TransDesc_ConfCFS). DeformableTransform_Quad_L2Net_ConfCFS
    # uses a different attention operator (deformable, not SR) and trains from
    # scratch. The hasattr check is the structural marker.
    if hasattr(net, 'layers'):
        if args.pretrained_backbone_path:
            checkpoint_path = args.pretrained_backbone_path
        else:
            checkpoint_path = str(Path(__file__).resolve().parent.parent / 'mmseg_config_checkpoint' / 'segformer_mit-b2_512x512_160k_ade20k_20210726_112103-cbd414ac.pth')
        from load_checkpoint import load_pretrained_mit_b2
        net = load_pretrained_mit_b2(net, pretrained_path=checkpoint_path)
        # ============ Freeze Dead Weights ============
        for name, param in net.named_parameters():
            if name.startswith('ops.'):
                param.requires_grad = False
        # 1. Verify forward pass works
        x = [torch.randn(1, 3, 256, 256)]
        net.eval()
        with torch.no_grad():
            output = net(x)
            desc, rel, rep = output['descriptors'], output['reliability'], output['repeatability']
        print(f"Output shapes: desc={desc[0].shape}, rel={rel[0].shape}, rep={rep[0].shape}")
        print(f"Desc norm: {desc[0].norm(dim=1).mean():.4f}")  # Should be ~1.0

        # 2. Verify pretrained layers have non-trivial weights
        # (random init has small std, pretrained has larger magnitudes)
        stage1_block0_qkv = net.state_dict()['layers.1.1.0.attn.attn.in_proj_weight']
        print(f"Stage1 QKV weight std: {stage1_block0_qkv.std():.6f}")
        # Should be ~0.02-0.05, NOT ~0.001 (which would indicate random init)

        # 3. Verify stem is still random (NOT pretrained)
        stem_w = net.state_dict()['stem.0.weight']
        print(f"Stem weight std: {stem_w.std():.6f}")
        # Should be ~0.2-0.4 (kaiming init range for 3x3 conv)

        # 4. Verify ops are frozen
        for name, param in net.named_parameters():
            if name.startswith('ops.'):
                assert not param.requires_grad, f"{name} should be frozen!"
        print("All ops params frozen ✓")
    else:
        # Architectures without self.layers (Chapter 6's
        # DeformableTransform_Quad_L2Net_ConfCFS) train fully from scratch.
        # MiT-B2 weights have different attention operator shapes and don't
        # transfer.
        print(">> Skipping MiT-B2 pretrained loading: model has no `self.layers` "
              "(architecture trains from scratch).")
        # Forward pass smoke test
        x = [torch.randn(1, 3, 256, 256)]
        net.eval()
        with torch.no_grad():
            output = net(x)
            desc, rel, rep = output['descriptors'], output['reliability'], output['repeatability']
        print(f"Output shapes: desc={desc[0].shape}, rel={rel[0].shape}, rep={rep[0].shape}")
        print(f"Desc norm: {desc[0].norm(dim=1).mean():.4f}")  # Should be ~1.0
        # Verify stem is randomly initialised
        if 'stem.0.weight' in net.state_dict():
            stem_w = net.state_dict()['stem.0.weight']
            print(f"Stem weight std: {stem_w.std():.6f}")
    # create losses
    loss = args.loss.replace('`sampler`',args.sampler).replace('`N`',str(args.N))
    loss = loss.replace('`LFC`',str(args.lambda_focal)).replace('`LFW`',str(args.lambda_fine))
    print("\n>> Creating loss = " + loss)
    loss = eval(loss.replace('\n',''))
    print(args)

    from param_groups import get_param_groups
    param_groups = get_param_groups(net)
    optimizer = optim.AdamW(param_groups, betas=(0.9, 0.999))
    # Hyperparameters
    num_training_steps = args.epochs*len(loader)
    print('length of dataloader:\n',len(loader))
    num_warmup_steps = int(0.05 * num_training_steps)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.001,
        end_factor=1.0,
        total_iters=num_warmup_steps
    )

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_training_steps - num_warmup_steps,
        eta_min=1e-6
    )

    # scheduler = torch.optim.lr_scheduler.SequentialLR(
    #     optimizer,
    #     schedulers=[warmup, cosine],
    #     milestones=[num_warmup_steps]
    # )

    train = MyTrainer(net, loader, loss, optimizer=optimizer, 
                      scheduler1=warmup, scheduler2=cosine, num_warmup_steps=num_warmup_steps)
    if iscuda: train = train.cuda()

    # Resume from a full checkpoint (model + optimizer + schedulers + epoch)
    start_epoch = 0
    if args.resume:
        print(f"\n>> Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location='cpu')
        net.load_state_dict(ckpt['state_dict'])
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        if 'warmup' in ckpt:
            warmup.load_state_dict(ckpt['warmup'])
        if 'cosine' in ckpt:
            cosine.load_state_dict(ckpt['cosine'])
        if 'epoch' in ckpt:
            start_epoch = ckpt['epoch'] + 1
            train.current_step = start_epoch * len(loader)
        print(f"   Resumed at epoch {start_epoch}")

    # Training loop #
    for epoch in range(start_epoch, args.epochs):
        print(f"\n>> Starting epoch {epoch}...")
        train()
        print(f"\n>> Saving model to {args.save_path}")
        torch.save({
            'net': args.net,
            'state_dict': net.state_dict(),
            'optimizer': optimizer.state_dict(),
            'warmup': warmup.state_dict(),
            'cosine': cosine.state_dict(),
            'epoch': epoch,
        }, args.save_path + str(epoch))


