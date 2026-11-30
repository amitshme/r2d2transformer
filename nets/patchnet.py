# Copyright 2019-present NAVER Corp.
# CC BY-NC-SA 3.0
# Available only for non-commercial use

import pdb
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from .ViT import VisionTransformer

class BaseNet (nn.Module):
    """ Takes a list of images as input, and returns for each image:
        - a pixelwise descriptor
        - a pixelwise confidence
    """
    def softmax(self, ux):
        if ux.shape[1] == 1:
            x = F.softplus(ux)
            return x / (1 + x)  # for sure in [0,1], much less plateaus than softmax
        elif ux.shape[1] == 2:
            return F.softmax(ux, dim=1)[:,1:2]

    def normalize(self, x, ureliability, urepeatability):
        return dict(descriptors = F.normalize(x, p=2, dim=1),
                    repeatability = self.softmax( urepeatability ),
                    reliability = self.softmax( ureliability ))

    def forward_one(self, x):
        raise NotImplementedError()

    def forward(self, imgs, **kw):
        res = [self.forward_one(img) for img in imgs]
        # merge all dictionaries into one
        res = {k:[r[k] for r in res if k in r] for k in {k for r in res for k in r}}
        return dict(res, imgs=imgs, **kw)
    def load_pretrained(self, pretrained_dict):
        model_dict = self.state_dict()
        # filter out unmatch dict 
        print(pretrained_dict.keys())
        # pretrained_dict = {k[7:]: v for k, v in pretrained_dict.items() if k[7:] in model_dict}
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        self.load_state_dict(pretrained_dict)



class PatchNet (BaseNet):
    """ Helper class to construct a fully-convolutional network that
        extract a l2-normalized patch descriptor.
    """
    def __init__(self, inchan=3, dilated=True, dilation=1, bn=True, bn_affine=False):
        BaseNet.__init__(self)
        self.inchan = inchan
        self.curchan = inchan
        self.dilated = dilated
        self.dilation = dilation
        self.bn = bn
        self.bn_affine = bn_affine
        self.ops = nn.ModuleList([])

    def _make_bn(self, outd):
        return nn.BatchNorm2d(outd, affine=self.bn_affine)

    def _add_conv(self, outd, k=3, stride=1, dilation=1, bn=True, relu=True, k_pool = 1, pool_type='max'):
        # as in the original implementation, dilation is applied at the end of layer, so it will have impact only from next layer
        d = self.dilation * dilation
        if self.dilated: 
            conv_params = dict(padding=((k-1)*d)//2, dilation=d, stride=1)
            self.dilation *= stride
        else:
            conv_params = dict(padding=((k-1)*d)//2, dilation=d, stride=stride)
        self.ops.append( nn.Conv2d(self.curchan, outd, kernel_size=k, **conv_params) )
        if bn and self.bn: self.ops.append( self._make_bn(outd) )
        if relu: self.ops.append( nn.ReLU(inplace=True) )
        self.curchan = outd
        
        if k_pool > 1:
            if pool_type == 'avg':
                self.ops.append(torch.nn.AvgPool2d(kernel_size=k_pool))
            elif pool_type == 'max':
                self.ops.append(torch.nn.MaxPool2d(kernel_size=k_pool))
            else:
                print(f"Error, unknown pooling type {pool_type}...")
    
    def forward_one(self, x):
        assert self.ops, "You need to add convolutions first"
        for n,op in enumerate(self.ops):
            x = op(x)
        return self.normalize(x)


class L2_Net (PatchNet):
    """ Compute a 128D descriptor for all overlapping 32x32 patches.
        From the L2Net paper (CVPR'17).
    """
    def __init__(self, dim=128, **kw ):
        PatchNet.__init__(self, **kw)
        add_conv = lambda n,**kw: self._add_conv((n*dim)//128,**kw)
        add_conv(32)
        add_conv(32)
        add_conv(64, stride=2)
        add_conv(64)
        add_conv(128, stride=2)
        add_conv(128)
        add_conv(128, k=7, stride=8, bn=False, relu=False)
        self.out_dim = dim


class Quad_L2Net (PatchNet):
    """ Same than L2_Net, but replace the final 8x8 conv by 3 successive 2x2 convs.
    """
    def __init__(self, dim=128, mchan=4, relu22=False, **kw ):
        PatchNet.__init__(self, **kw)
        self._add_conv(  8*mchan)
        self._add_conv(  8*mchan)
        self._add_conv( 16*mchan, stride=2)
        self._add_conv( 16*mchan)
        self._add_conv( 32*mchan, stride=2)
        self._add_conv( 32*mchan)
        # replace last 8x8 convolution with 3 2x2 convolutions
        self._add_conv( 32*mchan, k=2, stride=2, relu=relu22)
        self._add_conv( 32*mchan, k=2, stride=2, relu=relu22)
        self._add_conv(dim, k=2, stride=2, bn=False, relu=False)
        self.out_dim = dim



class Quad_L2Net_ConfCFS (Quad_L2Net):
    """ Same than Quad_L2Net, with 2 confidence maps for repeatability and reliability.
    """
    def __init__(self, **kw ):
        Quad_L2Net.__init__(self, **kw)
        # reliability classifier
        self.clf = nn.Conv2d(self.out_dim, 2, kernel_size=1)
        # repeatability classifier: for some reasons it's a softplus, not a softmax!
        # Why? I guess it's a mistake that was left unnoticed in the code for a long time...
        self.sal = nn.Conv2d(self.out_dim, 1, kernel_size=1) 

    def forward_one(self, x):
        assert self.ops, "You need to add convolutions first"
        for op in self.ops:
            x = op(x)
        # compute the confidence maps
        ureliability = self.clf(x**2)
        urepeatability = self.sal(x**2)
        return self.normalize(x, ureliability, urepeatability)


class Fast_Quad_L2Net (PatchNet):
    """ Faster version of Quad l2 net, replacing one dilated conv with one pooling to diminish image resolution thus increase inference time
    Dilation  factors and pooling:
        1,1,1, pool2, 1,1, 2,2, 4, 8, upsample2
    """
    def __init__(self, dim=128, mchan=4, relu22=False, downsample_factor=2, **kw ):

        PatchNet.__init__(self, **kw)
        self._add_conv(  8*mchan)
        self._add_conv(  8*mchan)
        self._add_conv( 16*mchan, k_pool = downsample_factor) # added avg pooling to decrease img resolution
        self._add_conv( 16*mchan)
        self._add_conv( 32*mchan, stride=2)
        self._add_conv( 32*mchan)
        
        # replace last 8x8 convolution with 3 2x2 convolutions
        self._add_conv( 32*mchan, k=2, stride=2, relu=relu22)
        self._add_conv( 32*mchan, k=2, stride=2, relu=relu22)
        self._add_conv(dim, k=2, stride=2, bn=False, relu=False)
        
        # Go back to initial image resolution with upsampling
        self.ops.append(torch.nn.Upsample(scale_factor=downsample_factor, mode='bilinear', align_corners=False))
        
        self.out_dim = dim
        
        
class Fast_Quad_L2Net_ConfCFS (Fast_Quad_L2Net):
    """ Fast r2d2 architecture
    """
    def __init__(self, **kw ):
        Fast_Quad_L2Net.__init__(self, **kw)
        # reliability classifier
        self.clf = nn.Conv2d(self.out_dim, 2, kernel_size=1)
        
        # repeatability classifier: for some reasons it's a softplus, not a softmax!
        # Why? I guess it's a mistake that was left unnoticed in the code for a long time...
        self.sal = nn.Conv2d(self.out_dim, 1, kernel_size=1) 
        
    def forward_one(self, x):
        assert self.ops, "You need to add convolutions first"
        for op in self.ops:
            x = op(x)
        # compute the confidence maps
        ureliability = self.clf(x**2)
        urepeatability = self.sal(x**2)
        return self.normalize(x, ureliability, urepeatability)

class Dino_V2_ConfCFS(PatchNet):
    def __init__(self):
        super().__init__()
        self.dinov2_vits14 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        self.dinov2_vits14.cuda()
        # Freeze DINO layers
        # for param in self.dinov2_vits14.parameters():
            # param.requires_grad = False
        self.conv1 = torch.nn.Conv2d(384,512,(1,1))
        n = 512
        self.desc = nn.Sequential(
            nn.Conv2d(n,n,kernel_size=3,stride=1,padding=1,bias=False),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(n,n//2,kernel_size=3,stride=1,padding=1,bias=False),
            nn.BatchNorm2d(n//2),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(n//2,n//2,kernel_size=3,stride=1,padding=1,bias=False),
            nn.BatchNorm2d(n//2),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(n//2,n//4,kernel_size=3,stride=1,padding=1,bias=False),
            nn.BatchNorm2d(n//4),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(n//4,n//4,kernel_size=3,stride=1,padding=1,bias=False),
            nn.ReLU(inplace=True))
        self.out_dim = 128
        # reliability classifier
        self.clf = nn.Conv2d(self.out_dim, 2, kernel_size=1)
        # repeatability classifier:
        self.sal = nn.Conv2d(self.out_dim, 1, kernel_size=1) 
    def forward_one(self, x):
        batch_size = x.shape[0]
        H = x.shape[2]
        W = x.shape[3]
        # with torch.no_grad():
        #     x = self.dinov2_vits14.forward_features(x.cuda())
        #     x = x['x_norm_patchtokens']
        #     x = x.permute(0,2,1)
        #     x = x.reshape(batch_size,384,H//14,W//14)
        x = self.dinov2_vits14.forward_features(x.cuda())
        x = x['x_norm_patchtokens']
        x = x.permute(0,2,1)
        x = x.reshape(batch_size,384,H//14,W//14)
        x = self.conv1(x)
        x = self.desc(x)
        x = torch.nn.functional.interpolate(x, size=(H, W), mode='bilinear', align_corners=False)
        # compute the confidence maps
        ureliability = self.clf(x**2)
        urepeatability = self.sal(x**2)   
        return self.normalize(x, ureliability, urepeatability)   

from .pvt import Block, PatchEmbed
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from functools import partial
from .segformerNets.utils import resize
class PVT_Quad_L2Net_ConfCFS (Fast_Quad_L2Net):
    # pvt_small config:
    # patch_size=4, embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8], mlp_ratios=[8, 8, 4, 4],
    #     qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), depths=[3, 4, 6, 3],
    #     sr_ratios=[8, 4, 2, 1], drop_rate=0.0, drop_path_rate=0.1)
    def __init__(self, img_size=96,embed_dim=[64, 128, 320, 512], num_heads=[1, 2, 4, 8],mlp_ratios=[8, 8, 4, 4], qkv_bias=True,
                        depths=[3,4,6,3], qk_scale=None, sr_ratio=[8, 4, 2, 1], 
                        num_stages=4, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.1, **kw ):
        Fast_Quad_L2Net.__init__(self, dim=embed_dim[0],**kw)
        self.num_stages = num_stages
        patch_size=2
        self.embed_dim = embed_dim
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule
        cur = 0
        for i in range(num_stages):
            patch_embed = PatchEmbed(img_size=img_size if i == 0 else img_size // (2 ** (i + 1)),
                                     patch_size=patch_size if i == 0 else 2,
                                     in_chans=64 if i == 0 else embed_dim[i - 1],
                                     embed_dim=embed_dim[i])
            num_patches = patch_embed.num_patches if i != num_stages - 1 else patch_embed.num_patches + 1
            pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim[i]))
            pos_drop = nn.Dropout(p=drop_rate)
            blocks = nn.ModuleList([Block(dim=embed_dim[i], num_heads=num_heads[i], sr_ratio=sr_ratio[i], 
                mlp_ratio=mlp_ratios[i], qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate, 
                attn_drop=attn_drop_rate, drop_path=dpr[cur + j],
                norm_layer=partial(nn.LayerNorm, eps=1e-6)) for j in range(depths[i])])
            cur += depths[i]
            setattr(self, f"block{i + 1}", blocks)
            setattr(self, f"patch_embed{i + 1}", patch_embed)
            setattr(self, f"pos_embed{i + 1}", pos_embed)
            setattr(self, f"pos_drop{i + 1}", pos_drop)
            trunc_normal_(pos_embed, std=.02)
        self.apply(self._init_weights)
        desc_dim = embed_dim[1] # 128
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False),
            nn.Conv2d(desc_dim, desc_dim, kernel_size=1),
            nn.BatchNorm2d(desc_dim, affine = False),
            # do we need ReLU? Train without ReLU and check performance
            # nn.ReLU(inplace=True)
            )
        self.convs = nn.ModuleList()
        for i in range(num_stages):
            self.convs.append(nn.Sequential(nn.Conv2d(in_channels=embed_dim[(-i-1)], 
            out_channels = embed_dim[0], kernel_size=1, stride=1),
            nn.BatchNorm2d(embed_dim[0], affine = False)),
            nn.ReLU(inplace=True))

        self.fusion_conv = nn.Sequential(nn.Conv2d(in_channels=embed_dim[0] * num_stages, out_channels=desc_dim,
                                        kernel_size=1), nn.BatchNorm2d(desc_dim, affine = False))
        # reliability classifier
        self.clf = nn.Conv2d(desc_dim, 2, kernel_size=1)
        # repeatability classifier: for some reasons it's a softplus, not a softmax!
        # Why? I guess it's a mistake that was left unnoticed in the code for a long time...
        self.sal = nn.Conv2d(desc_dim, 1, kernel_size=1)
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    def _get_pos_embed(self, pos_embed, patch_embed, H, W):
        if H * W == self.patch_embed1.num_patches:
            return pos_embed
        else:
            return F.interpolate(
                pos_embed.reshape(1, patch_embed.H, patch_embed.W, -1).permute(0, 3, 1, 2),
                size=(H, W), mode="bilinear").reshape(1, -1, H * W).permute(0, 2, 1)
    def forward_one(self, x):
        assert self.ops, "You need to add convolutions first"
        for op in self.ops[:-1]:
            x = op(x)
        B = x.size(0)
        C = x.size(1)
        H = x.size(2)
        W = x.size(3)
        # print('feat:', x.shape)
        # --- Transformer Encoder with SRA ---
        outs = []
        for i in range(self.num_stages):
            patch_embed = getattr(self, f"patch_embed{i + 1}")
            pos_embed = getattr(self, f"pos_embed{i + 1}")
            pos_drop = getattr(self, f"pos_drop{i + 1}")
            block = getattr(self, f"block{i + 1}")
            x, (H, W) = patch_embed(x)
            if i == self.num_stages - 1:
                pos_embed = self._get_pos_embed(pos_embed[:, 1:], patch_embed, H, W)
            else:
                pos_embed = self._get_pos_embed(pos_embed, patch_embed, H, W)

            x = pos_drop(x + pos_embed)
            # x = F.normalize(x,p = 2,dim=-1)
            for blk in block:
                x = blk(x, H, W)
            x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        in_index = [-1, -2, -3, -4]
        outs = [outs[i] for i in in_index]  # reverse the order in the list
        upsampled_outs = []
        for idx in range(len(outs)):
            x = outs[idx]
            conv = self.convs[idx]
            upsampled_outs.append(
                resize(
                    input=conv(x),
                    size=outs[-1].shape[2:],
                    mode='bilinear',
                    align_corners=False))
        x = self.fusion_conv(torch.cat(upsampled_outs, dim=1))
        # x = F.normalize(x, p = 2, dim=1)
        x = self.upsample(x)
        x = self.ops[-1](x)
        # compute the confidence maps
        ureliability = self.clf(x**2)
        urepeatability = self.sal(x**2)
        return self.normalize(x, ureliability, urepeatability)


class TransformerFeatureExtractorVit (PatchNet):
    def __init__(self, embed_dim=128, mchan=4,**kw ):
        PatchNet.__init__(self, **kw)
        image_size = 192
        self.patch_size = 2
        self.VisionTransformer = VisionTransformer(
            image_size = image_size,
            patch_size=self.patch_size, 
            num_layers=3,
            num_heads=8,
            hidden_dim=128,
            mlp_dim=3072,**kw)
        
        self.out_dim = embed_dim
        self.upsample = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        # reliability classifier
        self.clf = nn.Conv2d(self.out_dim, 2, kernel_size=1)
        # repeatability classifier: for some reasons it's a softplus, not a softmax!
        # Why? I guess it's a mistake that was left unnoticed in the code for a long time...
        self.sal = nn.Conv2d(self.out_dim, 1, kernel_size=1)    
    def forward_one(self, x):
        # x: (B, 3, H, W)
        B = x.size(0)
        H = x.size(2)
        W = x.size(3)
        _, C, H_feat, W_feat = x.shape
        N = H_feat * W_feat
        # print('before:', x.shape)
        x = self.VisionTransformer(x)
        # print('after:',x.shape)
        x = x.view(B, H_feat//2, W_feat//2, self.out_dim)
        # Permute for channel-first format (N, C, H, W)
        x = x.permute(0, 3, 1, 2)
        x = self.upsample(x)
        # compute the confidence maps
        ureliability = self.clf(x**2)
        urepeatability = self.sal(x**2)
        return self.normalize(x, ureliability, urepeatability)

# Lazy import: segformer.py pulls in mmseg which requires full mmcv (not mmcv-lite).
# Only TransformerFeatureExtractorSeg uses this — defer to avoid import errors.
from pathlib import Path as _Path
config_path = str(_Path(__file__).resolve().parent / 'segformerNets' / 'segformer_mit-b2_8xb2-160k_ade20k-512x512.py')

class TransformerFeatureExtractorSeg(PatchNet):
    def __init__(self):
        super().__init__()
        # Lazy import — requires full mmcv + mmseg
        from .segformer import init_model
        self.model = init_model(config = config_path)
        self.out_dim = 128
        self.desc = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False),
            nn.Conv2d(128,128,kernel_size=1),
            nn.BatchNorm2d(128, affine = False),
            nn.Upsample(scale_factor=2, mode='bicubic', align_corners=False),
            nn.Conv2d(128,128,kernel_size=1))
        # reliability classifier
        self.clf = nn.Conv2d(self.out_dim, 2, kernel_size=1)
        # repeatability classifier:
        self.sal = nn.Conv2d(self.out_dim, 1, kernel_size=1)
    def forward_one(self, x):
        batch_size = x.shape[0]
        H = x.shape[2]
        W = x.shape[3]
        # print('before: ', x.shape)
        self.model.train()
        x = self.model.extract_feat(x)
        x = self.model.decode_head.forward(x)       
        x = self.desc(x)
        # print('after: ', x.shape)
        # compute the confidence maps
        ureliability = self.clf(x**2)
        urepeatability = self.sal(x**2)   
        return self.normalize(x, ureliability, urepeatability) 

from .segformerNets.mit import TransformerEncoderLayer
from .segformerNets.embed import PatchEmbed
from .segformerNets.shape_convert import nchw_to_nlc, nlc_to_nchw
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from functools import partial
from .segformerNets.utils import resize
from mmcv.cnn import build_norm_layer
from mmengine.model import ModuleList
class Transform_Quad_L2Net_ConfCFS (Fast_Quad_L2Net):
    def __init__(self, embed_dim=[64, 128, 320, 512], num_heads=[1, 2, 4, 8],mlp_ratios=[4, 4, 4, 4],
                        qkv_bias=True, norm_cfg=dict(type='LN', eps=1e-6),act_cfg=dict(type='GELU'),with_cp=False,
                        depths=[3,4,6,3], qk_scale=None, sr_ratios=[8, 4, 2, 1], patch_sizes=[7, 3, 3, 3],out_indices=(0, 1, 2, 3),
                        strides=[4, 2, 2, 2], num_stages=4, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.1,
                        learned_upsample=True, stem_stride=4, **kw ):
        Fast_Quad_L2Net.__init__(self, dim=embed_dim[0],**kw)
        self.num_stages = num_stages
        self.embed_dim = embed_dim
        self.out_indices = out_indices
        # Experiment 8: when False, the two learned upsample blocks (~295K
        # params total) are replaced by a single F.interpolate(scale_factor=4)
        # call. Default True preserves the Exp 7 architecture for backward
        # compatibility with existing transformer checkpoints.
        self.learned_upsample = learned_upsample
        # Experiment 9: stem_stride controls the stage 0 spatial reduction.
        # 4 = original (two stride-2 convs); 2 = half-step (stride-1 then
        # stride-2); 1 = native full-resolution (both convs stride-1).
        # The number of subsequent learned 2x upsample blocks is log2(stem_stride),
        # so total scale factor across stem + upsample is always 1.
        # Stem_stride=1 + bs=16 + crop=192 will likely OOM on <48GB GPUs;
        # consider with_cp=True or bs=8.
        if stem_stride not in (1, 2, 4):
            raise ValueError(f"stem_stride must be 1, 2, or 4; got {stem_stride}")
        self.stem_stride = stem_stride
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule
        cur = 0
        self.layers = ModuleList()
        in_channels = 3
        # Stem: produces stride-4, stride-2, or stride-1 features depending
        # on stem_stride. Two 3x3 convs preserve "corner-ness" for sub-pixel
        # localisation (better than a single stride-4 7x7 conv as in MiT-B2).
        if stem_stride == 4:
            stem_strides = (2, 2)
        elif stem_stride == 2:
            stem_strides = (1, 2)
        else:  # stem_stride == 1
            stem_strides = (1, 1)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim[0]//2, kernel_size=3, stride=stem_strides[0], padding=1),
            nn.BatchNorm2d(embed_dim[0]//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim[0]//2, embed_dim[0], kernel_size=3, stride=stem_strides[1], padding=1),
        )
        for i in range(0,num_stages):
            # following patch_embed is from mit:
            embed_dims_i = embed_dim[i] # * num_heads[i]
            if i == 0:
                patch_embed = self.stem
            else:
                patch_embed = PatchEmbed(
                    in_channels=in_channels,
                    embed_dims=embed_dims_i,
                    kernel_size=patch_sizes[i],
                    stride=strides[i],
                    padding=patch_sizes[i] // 2,
                    norm_cfg=norm_cfg)
            layer = ModuleList([
                TransformerEncoderLayer(
                    embed_dims=embed_dims_i,
                    num_heads=num_heads[i],
                    feedforward_channels=mlp_ratios[i] * embed_dims_i,
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rate=dpr[cur + idx],
                    qkv_bias=qkv_bias,
                    act_cfg=act_cfg,
                    norm_cfg=norm_cfg,
                    with_cp=with_cp,
                    sr_ratio=sr_ratios[i]) for idx in range(depths[i])
            ])
            in_channels = embed_dims_i
            # The ret[0] of build_norm_layer is norm name.
            norm = build_norm_layer(norm_cfg, embed_dims_i)[1]
            self.layers.append(ModuleList([patch_embed, layer, norm]))
            cur += depths[i]
        desc_dim = embed_dim[1] # 128

        # SAFE upsample: bilinear + 3x3 conv (no checkerboard)
        # Allocate one 2x learned-upsample block per stride-2 step needed
        # to recover full resolution from stem_stride. log2(stem_stride):
        #   stem_stride=4: upsample1 + upsample2 (Exp 7 default)
        #   stem_stride=2: upsample1 only (one block)
        #   stem_stride=1: neither (Exp 9 native full-res path)
        # Names upsample1/upsample2 are preserved for state_dict compat with
        # Exp 4-7 / 7a / 7b checkpoints when stem_stride=4.
        if self.learned_upsample and stem_stride >= 4:
            self.upsample2 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(desc_dim, desc_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(desc_dim, affine=False),
                nn.ReLU(inplace=True)
            )
        if self.learned_upsample and stem_stride >= 2:
            self.upsample1 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(desc_dim, desc_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(desc_dim, affine=False),
                nn.ReLU(inplace=True)
            )

        self.convs = nn.ModuleList()
        for i in range(num_stages):
            self.convs.append(nn.Sequential(nn.Conv2d(in_channels=embed_dim[i], # *num_heads[i],
            out_channels = embed_dim[0], kernel_size=1, stride=1),
            nn.BatchNorm2d(embed_dim[0], affine = False),
            nn.ReLU(inplace=True)))

        self.fusion_conv = nn.Sequential(nn.Conv2d(in_channels=embed_dim[0] * num_stages, out_channels=desc_dim,
                                        kernel_size=1), nn.BatchNorm2d(desc_dim, affine = False))
        # reliability classifier
        self.clf = nn.Conv2d(desc_dim, 2, kernel_size=1)
        # repeatability classifier: for some reasons it's a softplus, not a softmax!
        # Why? I guess it's a mistake that was left unnoticed in the code for a long time...
        self.sal = nn.Conv2d(desc_dim, 1, kernel_size=1)
        # Sub-pixel offset head: predicts (dx, dy) in [-0.5, 0.5] per pixel.
        # 3x3 kernel so the head can see spatial gradients in the feature
        # map (a 1x1 conv can't detect asymmetric peak shapes).
        self.subpix = nn.Conv2d(desc_dim, 2, kernel_size=3, padding=1)
    def init_weights(self):
        if self.init_cfg is None:
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    trunc_normal_init(m, std=.02, bias=0.)
                elif isinstance(m, nn.LayerNorm):
                    constant_init(m, val=1.0, bias=0.)
                elif isinstance(m, nn.Conv2d):
                    fan_out = m.kernel_size[0] * m.kernel_size[
                        1] * m.out_channels
                    fan_out //= m.groups
                    normal_init(
                        m, mean=0, std=math.sqrt(2.0 / fan_out), bias=0)
        else:
            super().init_weights()
    def forward_one(self, x):
        # assert self.ops, "You need to add convolutions first"
        # for op in self.ops[:-1]:
        #     x = op(x)
        B = x.size(0)
        C = x.size(1)
        H = x.size(2)
        W = x.size(3)
        # print('feat:', x.shape)
        # --- Transformer Encoder with SRA ---
        outs = []
        for i, layer in enumerate(self.layers):
            if i==0:
                x = layer[0](x)
                hw_shape = (x.shape[2], x.shape[3])
                x = x.flatten(2).transpose(1, 2)
                # x = F.normalize(x, p=2, dim=2)
            else:
                x, hw_shape = layer[0](x)
            for block in layer[1]:
                x = block(x, hw_shape)
            x = layer[2](x)
            x = nlc_to_nchw(x, hw_shape)
            # print(x.shape)
            if i in self.out_indices:
                outs.append(x)
        in_index = [0,1,2,3]
        outs = [outs[i] for i in in_index]
        upsampled_outs = []
        for idx in range(len(outs)):
            # print(idx, '***',x.shape)
            conv = self.convs[idx]
            upsampled_outs.append(
                resize(
                    input=conv(outs[idx]),
                    size=outs[0].shape[2:],
                    mode='bilinear',
                    align_corners=False))
        x = self.fusion_conv(torch.cat(upsampled_outs, dim=1))
        if self.learned_upsample:
            # Apply each allocated 2x learned-upsample block in order.
            # Number of blocks == log2(stem_stride), so total scale always
            # returns to full resolution.
            if hasattr(self, 'upsample1'):
                x = self.upsample1(x)
            if hasattr(self, 'upsample2'):
                x = self.upsample2(x)
        else:
            # Experiment 8: parameter-free bilinear, scale factor matches
            # the stem_stride so the final descriptor is at full resolution.
            # When stem_stride=1, this is a no-op.
            if self.stem_stride > 1:
                x = F.interpolate(x, scale_factor=self.stem_stride,
                                  mode='bilinear', align_corners=False)
        # compute the confidence maps
        ureliability = self.clf(x**2)
        urepeatability = self.sal(x**2)
        # sub-pixel offsets: tanh * 0.5 clamps to (-0.5, 0.5)
        subpix_offsets = self.subpix(x**2).tanh() * 0.5   # [B, 2, H, W]
        out = self.normalize(x, ureliability, urepeatability)
        out['subpix_offsets'] = subpix_offsets
        return out


class Hybrid_ConvDet_TransDesc_ConfCFS(BaseNet):
    """Experiment 7a: R2D2 CNN trunk feeds clf/sal (reliability, repeatability);
    MiT-B2 transformer trunk feeds the descriptor branch. Two parallel trunks on
    the same input image. Isolates whether the viewpoint MMA gap is detector-
    side or descriptor-side.

    Naming choices that matter:
      - Descriptor trunk uses the same attribute names as
        Transform_Quad_L2Net_ConfCFS (self.layers, self.stem, self.convs,
        self.fusion_conv, self.upsample1, self.upsample2) so load_pretrained_mit_b2
        and param_groups.py work without modification.
      - Detector trunk lives in self.det_ops (NOT self.ops) so that
        train.py's `if name.startswith('ops.'): freeze` does not freeze it.
    """
    def __init__(self, embed_dim=[64, 128, 320, 512], num_heads=[1, 2, 4, 8],
                 mlp_ratios=[4, 4, 4, 4], qkv_bias=True,
                 norm_cfg=dict(type='LN', eps=1e-6),
                 act_cfg=dict(type='GELU'), with_cp=False,
                 depths=[3, 4, 6, 3], qk_scale=None,
                 sr_ratios=[8, 4, 2, 1], patch_sizes=[7, 3, 3, 3],
                 out_indices=(0, 1, 2, 3), strides=[4, 2, 2, 2],
                 num_stages=4, drop_rate=0.0, attn_drop_rate=0.0,
                 drop_path_rate=0.1, det_dim=128, det_mchan=4,
                 det_pretrained=None, desc_pretrained=None):
        super().__init__()
        self.num_stages = num_stages
        self.embed_dim = embed_dim
        self.out_indices = out_indices

        # ---- Descriptor trunk: MiT-B2 + FPN fusion + 2x upsample ----
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        self.layers = ModuleList()
        in_channels = 3
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim[0] // 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim[0] // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim[0] // 2, embed_dim[0], kernel_size=3, stride=2, padding=1),
        )
        for i in range(num_stages):
            embed_dims_i = embed_dim[i]
            if i == 0:
                patch_embed = self.stem
            else:
                patch_embed = PatchEmbed(
                    in_channels=in_channels, embed_dims=embed_dims_i,
                    kernel_size=patch_sizes[i], stride=strides[i],
                    padding=patch_sizes[i] // 2, norm_cfg=norm_cfg)
            layer = ModuleList([
                TransformerEncoderLayer(
                    embed_dims=embed_dims_i, num_heads=num_heads[i],
                    feedforward_channels=mlp_ratios[i] * embed_dims_i,
                    drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                    drop_path_rate=dpr[cur + idx], qkv_bias=qkv_bias,
                    act_cfg=act_cfg, norm_cfg=norm_cfg, with_cp=with_cp,
                    sr_ratio=sr_ratios[i]) for idx in range(depths[i])
            ])
            in_channels = embed_dims_i
            norm = build_norm_layer(norm_cfg, embed_dims_i)[1]
            self.layers.append(ModuleList([patch_embed, layer, norm]))
            cur += depths[i]
        desc_dim = embed_dim[1]  # 128

        self.upsample1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(desc_dim, desc_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(desc_dim, affine=False),
            nn.ReLU(inplace=True),
        )
        self.upsample2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(desc_dim, desc_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(desc_dim, affine=False),
            nn.ReLU(inplace=True),
        )
        self.convs = nn.ModuleList()
        for i in range(num_stages):
            self.convs.append(nn.Sequential(
                nn.Conv2d(in_channels=embed_dim[i], out_channels=embed_dim[0], kernel_size=1),
                nn.BatchNorm2d(embed_dim[0], affine=False),
                nn.ReLU(inplace=True)))
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels=embed_dim[0] * num_stages, out_channels=desc_dim, kernel_size=1),
            nn.BatchNorm2d(desc_dim, affine=False))

        # ---- Detector trunk: Quad_L2Net (R2D2 CNN), full-resolution via dilation ----
        self.det_ops = nn.ModuleList()
        self._det_curchan = 3
        self._det_dilation = 1
        # Mirrors Quad_L2Net.__init__: 6 convs at k=3 then 3 convs at k=2,
        # all with the dilated-stride trick so output stays at full resolution.
        self._det_add_conv(8 * det_mchan, k=3, stride=1)
        self._det_add_conv(8 * det_mchan, k=3, stride=1)
        self._det_add_conv(16 * det_mchan, k=3, stride=2)
        self._det_add_conv(16 * det_mchan, k=3, stride=1)
        self._det_add_conv(32 * det_mchan, k=3, stride=2)
        self._det_add_conv(32 * det_mchan, k=3, stride=1)
        self._det_add_conv(32 * det_mchan, k=2, stride=2, relu=False)
        self._det_add_conv(32 * det_mchan, k=2, stride=2, relu=False)
        self._det_add_conv(det_dim, k=2, stride=2, bn=False, relu=False)
        self.det_out_dim = det_dim

        # Detector heads consume det_trunk output via x**2 (R2D2 convention)
        self.clf = nn.Conv2d(det_dim, 2, kernel_size=1)
        self.sal = nn.Conv2d(det_dim, 1, kernel_size=1)

        # Experiment 7b: optional pretrained initialisation.
        # det_pretrained: R2D2 WASF checkpoint. `module.ops.*` → `det_ops.*`;
        #   `clf`/`sal` dropped so the hybrid's own heads train from scratch
        #   against this feature substrate.
        # desc_pretrained: Experiment 7 (Transform_Quad_L2Net_ConfCFS) checkpoint.
        #   Only the descriptor-branch keys are kept; that checkpoint's own
        #   `ops`/`clf`/`sal`/`subpix` are all irrelevant to this hybrid.
        if det_pretrained is not None:
            self._load_det_pretrained(det_pretrained)
        if desc_pretrained is not None:
            self._load_desc_pretrained(desc_pretrained)

    def _load_det_pretrained(self, path):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        sd = ck.get('state_dict', ck) if isinstance(ck, dict) else ck
        remapped = {}
        for k, v in sd.items():
            kk = k[len('module.'):] if k.startswith('module.') else k
            if kk.startswith('ops.'):
                remapped['det_' + kk] = v
        result = self.load_state_dict(remapped, strict=False)
        accepted = len(remapped) - len(result.unexpected_keys)
        print(f'[Hybrid 7b] det_pretrained={path!r}: '
              f'accepted {accepted}/{len(remapped)} keys '
              f'(unexpected={len(result.unexpected_keys)})')
        if result.unexpected_keys:
            print(f'  unexpected sample: {result.unexpected_keys[:3]}')

    def _load_desc_pretrained(self, path):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        sd = ck.get('state_dict', ck) if isinstance(ck, dict) else ck
        keep = ('layers.', 'stem.', 'convs.', 'fusion_conv.',
                'upsample1.', 'upsample2.')
        filtered = {k: v for k, v in sd.items() if k.startswith(keep)}
        result = self.load_state_dict(filtered, strict=False)
        accepted = len(filtered) - len(result.unexpected_keys)
        print(f'[Hybrid 7b] desc_pretrained={path!r}: '
              f'accepted {accepted}/{len(filtered)} keys '
              f'(unexpected={len(result.unexpected_keys)})')
        if result.unexpected_keys:
            print(f'  unexpected sample: {result.unexpected_keys[:3]}')

    def _det_add_conv(self, outd, k=3, stride=1, dilation=1, bn=True, relu=True):
        # Dilated-stride trick (PatchNet._add_conv with dilated=True): convert
        # stride>1 into dilation growth so the output resolution stays = input.
        d = self._det_dilation * dilation
        conv_params = dict(padding=((k - 1) * d) // 2, dilation=d, stride=1)
        self._det_dilation *= stride
        self.det_ops.append(nn.Conv2d(self._det_curchan, outd, kernel_size=k, **conv_params))
        if bn:
            self.det_ops.append(nn.BatchNorm2d(outd, affine=False))
        if relu:
            self.det_ops.append(nn.ReLU(inplace=True))
        self._det_curchan = outd

    def forward_one(self, x):
        # --- Descriptor branch (transformer) ---
        z = x
        outs = []
        for i, layer in enumerate(self.layers):
            if i == 0:
                z = layer[0](z)
                hw_shape = (z.shape[2], z.shape[3])
                z = z.flatten(2).transpose(1, 2)
            else:
                z, hw_shape = layer[0](z)
            for block in layer[1]:
                z = block(z, hw_shape)
            z = layer[2](z)
            z = nlc_to_nchw(z, hw_shape)
            if i in self.out_indices:
                outs.append(z)
        upsampled = []
        for idx in range(len(outs)):
            upsampled.append(resize(
                input=self.convs[idx](outs[idx]),
                size=outs[0].shape[2:],
                mode='bilinear', align_corners=False))
        z = self.fusion_conv(torch.cat(upsampled, dim=1))
        z = self.upsample1(z)
        z = self.upsample2(z)                       # [B, 128, H, W]

        # --- Detector branch (R2D2 CNN, full resolution via dilation) ---
        d = x
        for op in self.det_ops:
            d = op(d)                               # [B, det_dim, H, W]

        ureliability = self.clf(d ** 2)
        urepeatability = self.sal(d ** 2)
        return self.normalize(z, ureliability, urepeatability)


class DeformableTransform_Quad_L2Net_ConfCFS(BaseNet):
    """Chapter 6: Multi-scale deformable attention as a drop-in replacement
    for MiT-B2's spatial-reduction (SR) attention.

    Architecture mirrors Transform_Quad_L2Net_ConfCFS (Ch 5) end-to-end except
    for the backbone attention mechanism:
      - Stem: same custom 2-layer 3x3 (stem_stride flag preserved)
      - PatchEmbeds: same MiT-B2 PatchEmbeds for stages 1-3 (stage 0 IS the stem)
      - Backbone attention: a single multi-scale DeformableTransformerEncoder
        over all 4 pyramid levels (NOT per-stage transformer blocks). Each
        query attends to a small number of learned sampling locations
        across all levels via F.grid_sample. Output channels are uniform
        at def_d_model.
      - FPN fusion: same as Ch 5 but convs project from def_d_model
        (encoder output) instead of per-stage embed_dim
      - Upsample stages: same as Ch 5 (conditional on learned_upsample
        and stem_stride)
      - Heads: same clf / sal / subpix as Ch 5

    Pretrained MiT-B2 weights do NOT transfer (different attention operator
    shapes). Train from scratch. ``train.py`` recognises this via a
    ``hasattr(net, 'layers')`` guard — this class deliberately omits
    ``self.layers`` (using ``self.deformable_encoder`` instead) so the guard
    short-circuits and the pretrained loading is skipped.

    See `memory/chapter_6_deformable.md` for the full design rationale and
    integration plan.
    """
    def __init__(self,
                 # Pyramid config (mirrors Ch 5 defaults)
                 embed_dim=[64, 128, 320, 512],
                 patch_sizes=[7, 3, 3, 3],
                 strides=[4, 2, 2, 2],
                 norm_cfg=dict(type='LN', eps=1e-6),
                 num_stages=4, out_indices=(0, 1, 2, 3),
                 # Deformable-specific
                 def_d_model=128,
                 def_n_heads=8,
                 def_n_points=8,
                 def_n_layers=4,
                 def_ffn_dim=512,
                 def_dropout=0.1,
                 def_use_pos_enc=True,
                 def_frozen_grid_offsets=False,
                 # Inherited from Ch 5 (compose orthogonally)
                 learned_upsample=True,
                 stem_stride=4,
                 # Unused but kept for kwargs compatibility with Ch 5 invocations
                 num_heads=None, mlp_ratios=None, depths=None,
                 qkv_bias=None, act_cfg=None, with_cp=None,
                 qk_scale=None, sr_ratios=None,
                 drop_rate=None, attn_drop_rate=None, drop_path_rate=None,
                 **kw):
        super().__init__()
        if stem_stride not in (1, 2, 4):
            raise ValueError(f"stem_stride must be 1, 2, or 4; got {stem_stride}")
        self.num_stages = num_stages
        self.embed_dim = embed_dim
        self.out_indices = out_indices
        self.learned_upsample = learned_upsample
        self.stem_stride = stem_stride
        self.def_d_model = def_d_model
        self.def_frozen_grid_offsets = def_frozen_grid_offsets

        # ---- Stem (matches Ch 5's stem_stride logic exactly) ----
        if stem_stride == 4:
            stem_strides = (2, 2)
        elif stem_stride == 2:
            stem_strides = (1, 2)
        else:  # 1
            stem_strides = (1, 1)
        in_channels = 3
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim[0] // 2, kernel_size=3, stride=stem_strides[0], padding=1),
            nn.BatchNorm2d(embed_dim[0] // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim[0] // 2, embed_dim[0], kernel_size=3, stride=stem_strides[1], padding=1),
        )

        # ---- PatchEmbeds for stages 1..(num_stages-1) ----
        # Stage 0's "patch embed" is the stem above. Stages 1+ use MiT-B2's
        # PatchEmbed which returns (NLC tokens, (H, W) shape).
        self.patch_embeds = ModuleList()
        in_ch = embed_dim[0]
        for i in range(1, num_stages):
            pe = PatchEmbed(
                in_channels=in_ch,
                embed_dims=embed_dim[i],
                kernel_size=patch_sizes[i],
                stride=strides[i],
                padding=patch_sizes[i] // 2,
                norm_cfg=norm_cfg,
            )
            self.patch_embeds.append(pe)
            in_ch = embed_dim[i]

        # ---- Single multi-scale deformable encoder over all levels ----
        from .deformable import DeformableTransformerEncoder
        self.deformable_encoder = DeformableTransformerEncoder(
            in_channels_per_level=embed_dim[:num_stages],
            d_model=def_d_model,
            n_heads=def_n_heads,
            n_points=def_n_points,
            n_layers=def_n_layers,
            ffn_dim=def_ffn_dim,
            dropout=def_dropout,
            use_pos_enc=def_use_pos_enc,
            frozen_grid_offsets=def_frozen_grid_offsets,
        )

        # ---- FPN fusion (encoder outputs are uniform def_d_model channels) ----
        desc_dim = embed_dim[1]  # 128
        self.convs = nn.ModuleList()
        for _ in range(num_stages):
            self.convs.append(nn.Sequential(
                nn.Conv2d(in_channels=def_d_model, out_channels=embed_dim[0], kernel_size=1, stride=1),
                nn.BatchNorm2d(embed_dim[0], affine=False),
                nn.ReLU(inplace=True)))
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels=embed_dim[0] * num_stages, out_channels=desc_dim, kernel_size=1),
            nn.BatchNorm2d(desc_dim, affine=False))

        # ---- Upsample stages (conditional on learned_upsample x stem_stride) ----
        if self.learned_upsample and stem_stride >= 4:
            self.upsample2 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(desc_dim, desc_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(desc_dim, affine=False),
                nn.ReLU(inplace=True),
            )
        if self.learned_upsample and stem_stride >= 2:
            self.upsample1 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(desc_dim, desc_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(desc_dim, affine=False),
                nn.ReLU(inplace=True),
            )

        # ---- Heads (same as Ch 5) ----
        self.clf = nn.Conv2d(desc_dim, 2, kernel_size=1)
        self.sal = nn.Conv2d(desc_dim, 1, kernel_size=1)
        self.subpix = nn.Conv2d(desc_dim, 2, kernel_size=3, padding=1)

    def forward_one(self, x):
        # ---- Build per-level NCHW features ----
        feats = []
        z = self.stem(x)                                         # [B, embed_dim[0], H/s, W/s]
        feats.append(z)
        for pe in self.patch_embeds:
            z_nlc, hw_shape = pe(z)
            z = nlc_to_nchw(z_nlc, hw_shape)
            feats.append(z)

        # ---- Multi-scale deformable attention over all levels ----
        outs = self.deformable_encoder(feats)                    # list of NCHW @ def_d_model

        # ---- FPN fusion (resize all to outs[0]'s spatial size) ----
        upsampled_outs = []
        for idx in range(len(outs)):
            upsampled_outs.append(
                resize(input=self.convs[idx](outs[idx]),
                       size=outs[0].shape[2:],
                       mode='bilinear', align_corners=False))
        x = self.fusion_conv(torch.cat(upsampled_outs, dim=1))

        # ---- Upsample to full resolution ----
        if self.learned_upsample:
            if hasattr(self, 'upsample1'):
                x = self.upsample1(x)
            if hasattr(self, 'upsample2'):
                x = self.upsample2(x)
        else:
            if self.stem_stride > 1:
                x = F.interpolate(x, scale_factor=self.stem_stride,
                                  mode='bilinear', align_corners=False)

        # ---- Heads ----
        ureliability = self.clf(x ** 2)
        urepeatability = self.sal(x ** 2)
        subpix_offsets = self.subpix(x ** 2).tanh() * 0.5
        out = self.normalize(x, ureliability, urepeatability)
        out['subpix_offsets'] = subpix_offsets
        return out


class DeformableRefinedTransform_Quad_L2Net_ConfCFS(Fast_Quad_L2Net):
    """Chapter 6 v2 (architecturally principled): MiT-B2 SR-attention backbone
    with a multi-scale deformable encoder inserted as a refinement layer.

    Differs from Ch 6 v1 (DeformableTransform_Quad_L2Net_ConfCFS) by KEEPING
    the MiT-B2 transformer stack (so pretrained weights transfer) and adding
    deformable attention as a refinement on top, rather than replacing the
    SR-attention stack. This matches the design of idea1-deformable-epipolar
    and the published RDD architecture.

    Pipeline:
        Input
          -> Stem (custom 2x 3x3, stride controlled by stem_stride)
          -> MiT-B2 4 stages (SR-attention)         [PRETRAINED-LOADABLE]
          -> Multi-scale Deformable Encoder         [refinement, scratch]
          -> FPN fusion (uniform def_d_model channels in)
          -> Upsamples (conditional on learned_upsample x stem_stride)
          -> Heads (clf, sal, subpix)

    Param count target ~25.6M = 24.6M (MiT-B2) + ~1M (deformable encoder)
    + 0.5M (FPN/upsamples/heads). Pretrained MiT-B2 weights load via the
    standard ``load_pretrained_mit_b2`` path because ``self.layers`` is
    structurally identical to ``Transform_Quad_L2Net_ConfCFS``. The
    deformable encoder layers train from scratch at the scratch LR
    (2e-4), MiT-B2 layers fine-tune at the pretrained LR (2e-5).

    Constructor flags ``learned_upsample`` and ``stem_stride`` compose
    orthogonally, same semantics as in Transform_Quad_L2Net_ConfCFS.
    Deformable-specific flags (``def_d_model``, ``def_n_heads``, etc.)
    parametrise the refinement layer.

    See ``memory/chapter_6_deformable.md`` for the design rationale and
    motivation (Ch 6 v1's drop-in design failed; this is the principled
    redesign).
    """
    def __init__(self,
                 # MiT-B2 config (mirrors Transform_Quad_L2Net_ConfCFS)
                 embed_dim=[64, 128, 320, 512], num_heads=[1, 2, 4, 8],
                 mlp_ratios=[4, 4, 4, 4], qkv_bias=True,
                 norm_cfg=dict(type='LN', eps=1e-6),
                 act_cfg=dict(type='GELU'), with_cp=False,
                 depths=[3, 4, 6, 3], qk_scale=None,
                 sr_ratios=[8, 4, 2, 1], patch_sizes=[7, 3, 3, 3],
                 out_indices=(0, 1, 2, 3),
                 strides=[4, 2, 2, 2], num_stages=4,
                 drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.1,
                 # Deformable refinement layer config
                 def_d_model=128, def_n_heads=8, def_n_points=8,
                 def_n_layers=4, def_ffn_dim=512, def_dropout=0.1,
                 def_use_pos_enc=True,
                 def_frozen_grid_offsets=False,
                 # Inherited from Ch 5 (compose orthogonally)
                 learned_upsample=True, stem_stride=4,
                 **kw):
        Fast_Quad_L2Net.__init__(self, dim=embed_dim[0], **kw)
        if stem_stride not in (1, 2, 4):
            raise ValueError(f"stem_stride must be 1, 2, or 4; got {stem_stride}")
        self.num_stages = num_stages
        self.embed_dim = embed_dim
        self.out_indices = out_indices
        self.learned_upsample = learned_upsample
        self.stem_stride = stem_stride
        self.def_d_model = def_d_model
        self.def_frozen_grid_offsets = def_frozen_grid_offsets

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        self.layers = ModuleList()
        in_channels = 3

        # Stem (matches Ch 5 stem_stride logic)
        if stem_stride == 4:
            stem_strides = (2, 2)
        elif stem_stride == 2:
            stem_strides = (1, 2)
        else:
            stem_strides = (1, 1)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim[0]//2, kernel_size=3, stride=stem_strides[0], padding=1),
            nn.BatchNorm2d(embed_dim[0]//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim[0]//2, embed_dim[0], kernel_size=3, stride=stem_strides[1], padding=1),
        )
        for i in range(0, num_stages):
            embed_dims_i = embed_dim[i]
            if i == 0:
                patch_embed = self.stem
            else:
                patch_embed = PatchEmbed(
                    in_channels=in_channels, embed_dims=embed_dims_i,
                    kernel_size=patch_sizes[i], stride=strides[i],
                    padding=patch_sizes[i] // 2, norm_cfg=norm_cfg)
            layer = ModuleList([
                TransformerEncoderLayer(
                    embed_dims=embed_dims_i, num_heads=num_heads[i],
                    feedforward_channels=mlp_ratios[i] * embed_dims_i,
                    drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                    drop_path_rate=dpr[cur + idx], qkv_bias=qkv_bias,
                    act_cfg=act_cfg, norm_cfg=norm_cfg, with_cp=with_cp,
                    sr_ratio=sr_ratios[i]) for idx in range(depths[i])
            ])
            in_channels = embed_dims_i
            norm = build_norm_layer(norm_cfg, embed_dims_i)[1]
            self.layers.append(ModuleList([patch_embed, layer, norm]))
            cur += depths[i]
        desc_dim = embed_dim[1]  # 128

        # ---- Multi-scale deformable refinement encoder ----
        from .deformable import DeformableTransformerEncoder
        self.deformable_encoder = DeformableTransformerEncoder(
            in_channels_per_level=embed_dim[:num_stages],
            d_model=def_d_model,
            n_heads=def_n_heads,
            n_points=def_n_points,
            n_layers=def_n_layers,
            ffn_dim=def_ffn_dim,
            dropout=def_dropout,
            use_pos_enc=def_use_pos_enc,
            frozen_grid_offsets=def_frozen_grid_offsets,
        )

        # ---- Upsample stages (conditional on learned_upsample x stem_stride) ----
        if self.learned_upsample and stem_stride >= 4:
            self.upsample2 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(desc_dim, desc_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(desc_dim, affine=False),
                nn.ReLU(inplace=True),
            )
        if self.learned_upsample and stem_stride >= 2:
            self.upsample1 = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(desc_dim, desc_dim, kernel_size=3, padding=1),
                nn.BatchNorm2d(desc_dim, affine=False),
                nn.ReLU(inplace=True),
            )

        # ---- FPN fusion (encoder outputs are uniform def_d_model channels) ----
        self.convs = nn.ModuleList()
        for i in range(num_stages):
            self.convs.append(nn.Sequential(
                nn.Conv2d(in_channels=def_d_model, out_channels=embed_dim[0], kernel_size=1, stride=1),
                nn.BatchNorm2d(embed_dim[0], affine=False),
                nn.ReLU(inplace=True)))
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels=embed_dim[0] * num_stages, out_channels=desc_dim, kernel_size=1),
            nn.BatchNorm2d(desc_dim, affine=False))

        # ---- Heads (same as Ch 5) ----
        self.clf = nn.Conv2d(desc_dim, 2, kernel_size=1)
        self.sal = nn.Conv2d(desc_dim, 1, kernel_size=1)
        self.subpix = nn.Conv2d(desc_dim, 2, kernel_size=3, padding=1)

    def forward_one(self, x):
        # ---- Run MiT-B2 stages, collect NCHW outputs at out_indices ----
        outs = []
        for i, layer in enumerate(self.layers):
            if i == 0:
                x = layer[0](x)                           # stem -> NCHW
                hw_shape = (x.shape[2], x.shape[3])
                x = x.flatten(2).transpose(1, 2)
            else:
                x, hw_shape = layer[0](x)                  # PatchEmbed -> NLC
            for block in layer[1]:
                x = block(x, hw_shape)                    # SR-attention block
            x = layer[2](x)                                # norm
            x = nlc_to_nchw(x, hw_shape)
            if i in self.out_indices:
                outs.append(x)

        # ---- Deformable refinement over all levels ----
        outs = self.deformable_encoder(outs)               # list of NCHW @ def_d_model

        # ---- FPN fusion (resize all to outs[0]'s spatial size) ----
        upsampled_outs = []
        for idx in range(len(outs)):
            upsampled_outs.append(
                resize(input=self.convs[idx](outs[idx]),
                       size=outs[0].shape[2:],
                       mode='bilinear', align_corners=False))
        x = self.fusion_conv(torch.cat(upsampled_outs, dim=1))

        # ---- Upsample to full resolution ----
        if self.learned_upsample:
            if hasattr(self, 'upsample1'):
                x = self.upsample1(x)
            if hasattr(self, 'upsample2'):
                x = self.upsample2(x)
        else:
            if self.stem_stride > 1:
                x = F.interpolate(x, scale_factor=self.stem_stride,
                                  mode='bilinear', align_corners=False)

        # ---- Heads ----
        ureliability = self.clf(x ** 2)
        urepeatability = self.sal(x ** 2)
        subpix_offsets = self.subpix(x ** 2).tanh() * 0.5
        out = self.normalize(x, ureliability, urepeatability)
        out['subpix_offsets'] = subpix_offsets
        return out
