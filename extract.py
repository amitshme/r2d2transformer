# Copyright 2019-present NAVER Corp.
# CC BY-NC-SA 3.0
# Available only for non-commercial use


import os, pdb, re
from PIL import Image
import numpy as np
import torch

from tools import common
from tools.dataloader import norm_RGB
from nets.patchnet import *


def load_network(model_fn):
    checkpoint = torch.load(model_fn)
    net_str = checkpoint['net']
    # *_pretrained kwargs in the Hybrid class are training-time bootstraps.
    # The state_dict load below overrides those weights, so strip the kwargs
    # to avoid failing on embedded relative paths that don't resolve from
    # the caller's CWD at inference (e.g. when hloc_extract.py runs from
    # visual-localization/ instead of transformer-r2d2/).
    net_str = re.sub(r",?\s*(det|desc)_pretrained\s*=\s*'[^']*'", "", net_str)
    net_str = re.sub(r"\(\s*,\s*", "(", net_str)
    print("\n>> Creating net = " + net_str)
    net = eval(net_str)
    nb_of_weights = common.model_size(net)
    print(f" ( Model size: {nb_of_weights/1000:.0f}K parameters )")

    # initialization (strict=False so old checkpoints without the subpix
    # head still load — the missing keys get random init)
    weights = checkpoint['state_dict']
    net.load_state_dict({k.replace('module.',''):v for k,v in weights.items()}, strict=False)
    return net.eval()


def _soft_argmax_at(score_map, y, x, window=3):
    """Compute sub-pixel (offset_y, offset_x) at sparse integer positions.

    Args:
        score_map: ``[1, 1, H, W]`` repeatability or reliability map.
        y, x:      integer position tensors of shape ``(N,)`` from NMS.
        window:    odd window size (3 or 5 recommended).

    Returns:
        offset_y, offset_x: float tensors of shape ``(N,)``, values in
        approximately ``(-half, half)`` where ``half = window // 2``.
        Border positions are clamped (the soft-argmax over a window that
        extends past the image boundary will be biased toward the
        interior, which is the desired behaviour).
    """
    half = window // 2
    H, W = score_map.shape[-2:]
    device = score_map.device

    dy_grid = torch.arange(-half, half + 1, device=device)
    dx_grid = torch.arange(-half, half + 1, device=device)

    # Build (N, window, window) coordinate grids around each (y, x).
    yy = (y.view(-1, 1, 1) + dy_grid.view(1, -1, 1)).expand(-1, window, window).clamp(0, H - 1)
    xx = (x.view(-1, 1, 1) + dx_grid.view(1, 1, -1)).expand(-1, window, window).clamp(0, W - 1)

    patches = score_map[0, 0, yy, xx]                          # (N, window, window)
    weights = F.softmax(patches.view(-1, window * window), dim=1).view_as(patches)

    dy_f = dy_grid.float()
    dx_f = dx_grid.float()
    offset_y = (weights.sum(dim=2) * dy_f).sum(dim=1)          # (N,)
    offset_x = (weights.sum(dim=1) * dx_f).sum(dim=1)
    return offset_y, offset_x


class NonMaxSuppression (torch.nn.Module):
    def __init__(self, rel_thr=0.7, rep_thr=0.7):
        nn.Module.__init__(self)
        self.max_filter = torch.nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.rel_thr = rel_thr
        self.rep_thr = rep_thr
    
    def forward(self, reliability, repeatability, **kw):
        assert len(reliability) == len(repeatability) == 1
        reliability, repeatability = reliability[0], repeatability[0]

        # local maxima
        maxima = (repeatability == self.max_filter(repeatability))

        # remove low peaks
        maxima *= (repeatability >= self.rep_thr)
        maxima *= (reliability   >= self.rel_thr)

        return maxima.nonzero().t()[2:4]


def extract_multiscale( net, img, detector, scale_f=2**0.25,
                        min_scale=0.0, max_scale=1,
                        min_size=256, max_size=1024,
                        subpixel=False, subpixel_window=3,
                        verbose=False):
    old_bm = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False # speedup

    # extract keypoints at multiple scales
    B, three, H, W = img.shape
    assert B == 1 and three == 3, "should be a batch with a single RGB image"

    assert max_scale <= 1
    s = 1.0 # current scale factor

    X,Y,S,C,Q,D = [],[],[],[],[],[]
    while  s+0.001 >= max(min_scale, min_size / max(H,W)):
        if s-0.001 <= min(max_scale, max_size / max(H,W)):
            nh, nw = img.shape[2:]
            if verbose: print(f"extracting at scale x{s:.02f} = {nw:4d}x{nh:3d}")
            # extract descriptors
            with torch.no_grad():
                res = net(imgs=[img])

            # get output and reliability map
            descriptors = res['descriptors'][0]
            reliability = res['reliability'][0]
            repeatability = res['repeatability'][0]

            # normalize the reliability for nms
            # extract maxima and descs
            y,x = detector(**res) # nms
            c = reliability[0,0,y,x]
            q = repeatability[0,0,y,x]
            d = descriptors[0,:,y,x].t()
            n = d.shape[0]

            # Sub-pixel refinement. Two modes:
            #  1. If the model has a dedicated subpix head (Phase 3),
            #     read the (dx, dy) offsets directly from its output.
            #  2. Else fall back to soft-argmax of repeatability (Phase 1).
            if subpixel and n > 0:
                if 'subpix_offsets' in res and len(res['subpix_offsets']) > 0:
                    sp = res['subpix_offsets'][0]    # [1, 2, H, W]
                    offset_x = sp[0, 0, y, x]
                    offset_y = sp[0, 1, y, x]
                else:
                    offset_y, offset_x = _soft_argmax_at(
                        repeatability, y, x, window=subpixel_window
                    )
                x_sub = x.float() + offset_x
                y_sub = y.float() + offset_y
            else:
                x_sub = x.float()
                y_sub = y.float()

            # accumulate multiple scales
            X.append(x_sub * W/nw)
            Y.append(y_sub * H/nh)
            S.append((32/s) * torch.ones(n, dtype=torch.float32, device=d.device))
            C.append(c)
            Q.append(q)
            D.append(d)
        s /= scale_f
        
        # down-scale the image for next iteration
        nh, nw = round(H*s), round(W*s)
        img = F.interpolate(img, (nh,nw), mode='bilinear', align_corners=False)

    # restore value
    torch.backends.cudnn.benchmark = old_bm

    Y = torch.cat(Y)
    X = torch.cat(X)
    S = torch.cat(S) # scale
    scores = torch.cat(C) * torch.cat(Q) # scores = reliability * repeatability
    XYS = torch.stack([X,Y,S], dim=-1)
    D = torch.cat(D)
    return XYS, D, scores


def extract_keypoints(args):
    iscuda = common.torch_set_gpu(args.gpu)

    # load the network...
    net = load_network(args.model)
    if iscuda: net = net.cuda()

    # create the non-maxima detector
    detector = NonMaxSuppression(
        rel_thr = args.reliability_thr, 
        rep_thr = args.repeatability_thr)

    while args.images:
        img_path = args.images.pop(0)
        
        if img_path.endswith('.txt'):
            args.images = open(img_path).read().splitlines() + args.images
            continue
        
        print(f"\nExtracting features for {img_path}")
        img = Image.open(img_path).convert('RGB')
        W, H = img.size
        img = norm_RGB(img)[None] 
        if iscuda: img = img.cuda()
        
        # extract keypoints/descriptors for a single image
        xys, desc, scores = extract_multiscale(net, img, detector,
            scale_f   = args.scale_f,
            min_scale = args.min_scale,
            max_scale = args.max_scale,
            min_size  = args.min_size,
            max_size  = args.max_size,
            subpixel  = args.subpixel,
            subpixel_window = args.subpixel_window,
            verbose = True)

        xys = xys.cpu().numpy()
        desc = desc.cpu().numpy()
        scores = scores.cpu().numpy()
        idxs = scores.argsort()[-args.top_k or None:]
        
        outpath = img_path + '.' + args.tag
        print(f"Saving {len(idxs)} keypoints to {outpath}")
        np.savez(open(outpath,'wb'), 
            imsize = (W,H),
            keypoints = xys[idxs], 
            descriptors = desc[idxs], 
            scores = scores[idxs])



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser("Extract keypoints for a given image")
    parser.add_argument("--model", type=str, required=True, help='model path')
    
    parser.add_argument("--images", type=str, required=True, nargs='+', help='images / list')
    parser.add_argument("--tag", type=str, default='transformer', help='output file tag')
    
    parser.add_argument("--top-k", type=int, default=10000, help='number of keypoints')

    parser.add_argument("--scale-f", type=float, default=2**0.25)
    parser.add_argument("--min-size", type=int, default=256)
    parser.add_argument("--max-size", type=int, default=1024)
    parser.add_argument("--min-scale", type=float, default=0)
    parser.add_argument("--max-scale", type=float, default=1)
    
    parser.add_argument("--reliability-thr", type=float, default=0.7)
    parser.add_argument("--repeatability-thr", type=float, default=0.7)

    parser.add_argument("--subpixel", action='store_true',
        help='apply soft-argmax sub-pixel refinement to NMS maxima')
    parser.add_argument("--subpixel-window", type=int, default=3,
        help='odd window size for soft-argmax refinement (3 or 5)')

    parser.add_argument("--gpu", type=int, nargs='+', default=[0], help='use -1 for CPU')
    args = parser.parse_args()

    extract_keypoints(args)
