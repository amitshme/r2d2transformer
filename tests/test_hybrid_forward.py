"""Sanity test for Hybrid_ConvDet_TransDesc_ConfCFS (Experiment 7a).

Verifies:
  1. Forward returns the expected dict at the expected shapes.
  2. Backward populates gradients on BOTH branches (det_ops + transformer layers).
  3. Detector heads receive gradient only via det_ops (not via the transformer trunk).
  4. param_groups.py routes det_ops / clf / sal / stem / convs / fusion_conv /
     upsample* to scratch (2e-4) and layers.0.1+, layers.1-3 to pretrained (2e-5).
  5. train.py's `name.startswith('ops.')` freeze loop does not freeze det_ops.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

# Make the parent (transformer-r2d2) importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nets.patchnet import Hybrid_ConvDet_TransDesc_ConfCFS
from param_groups import get_param_groups


def _build_model():
    return Hybrid_ConvDet_TransDesc_ConfCFS()


def test_forward_shapes():
    model = _build_model()
    model.eval()
    x = [torch.randn(2, 3, 192, 192)]
    with torch.no_grad():
        out = model(x)
    desc, rel, rep = out['descriptors'][0], out['reliability'][0], out['repeatability'][0]
    assert desc.shape == (2, 128, 192, 192), f"desc shape {desc.shape}"
    assert rel.shape == (2, 1, 192, 192), f"reliability shape {rel.shape}"
    assert rep.shape == (2, 1, 192, 192), f"repeatability shape {rep.shape}"
    # L2-normalised descriptors
    norms = desc.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), \
        f"descriptors not unit-norm, max dev = {(norms - 1).abs().max():.6f}"
    # Reliability and repeatability in [0, 1]
    assert (rel >= 0).all() and (rel <= 1).all()
    assert (rep >= 0).all() and (rep <= 1).all()


def test_backward_both_branches_get_gradients():
    model = _build_model()
    model.train()
    x = [torch.randn(2, 3, 96, 96, requires_grad=False)]
    out = model(x)
    # Combine all three outputs so gradient flows to both branches.
    loss = out['descriptors'][0].sum() + out['reliability'][0].sum() + out['repeatability'][0].sum()
    loss.backward()

    # Detector trunk got gradient
    det_grads = [p.grad for p in model.det_ops.parameters() if p.requires_grad]
    assert all(g is not None for g in det_grads), "det_ops missing gradients"
    assert any(g.abs().sum() > 0 for g in det_grads), "det_ops gradients all zero"

    # Transformer trunk got gradient (check stage 1 block 0 attn)
    trans_param = model.layers[1][1][0].attn.attn.in_proj_weight
    assert trans_param.grad is not None, "transformer layers.1 missing gradient"
    assert trans_param.grad.abs().sum() > 0, "transformer layers.1 gradient zero"

    # clf / sal got gradient
    assert model.clf.weight.grad is not None and model.clf.weight.grad.abs().sum() > 0
    assert model.sal.weight.grad is not None and model.sal.weight.grad.abs().sum() > 0


def test_detector_heads_gradient_only_via_det_ops():
    """clf/sal consume det_ops output. Gradient from clf/sal back to the
    transformer trunk must be zero (the two branches are parallel, no
    cross-coupling)."""
    model = _build_model()
    model.train()
    # Zero all transformer-branch grads first
    model.zero_grad()
    x = [torch.randn(1, 3, 96, 96)]
    out = model(x)
    # Loss only on detector outputs
    loss = out['reliability'][0].sum() + out['repeatability'][0].sum()
    loss.backward()

    # det_ops should have grad
    last_det_conv = [m for m in model.det_ops if isinstance(m, nn.Conv2d)][-1]
    assert last_det_conv.weight.grad is not None
    assert last_det_conv.weight.grad.abs().sum() > 0

    # Transformer trunk should have ZERO grad (no path to detector heads)
    trans_param = model.layers[1][1][0].attn.attn.in_proj_weight
    assert trans_param.grad is None or trans_param.grad.abs().sum() == 0, \
        "transformer trunk got gradient from detector heads — branches are not parallel!"


def test_descriptor_loss_does_not_grad_det_ops():
    """Symmetric: descriptor-only loss must not grad det_ops."""
    model = _build_model()
    model.train()
    model.zero_grad()
    x = [torch.randn(1, 3, 96, 96)]
    out = model(x)
    loss = out['descriptors'][0].sum()
    loss.backward()

    last_det_conv = [m for m in model.det_ops if isinstance(m, nn.Conv2d)][-1]
    assert last_det_conv.weight.grad is None or last_det_conv.weight.grad.abs().sum() == 0, \
        "det_ops got gradient from descriptor loss — branches are not parallel!"


def test_param_groups_routing():
    model = _build_model()
    groups = get_param_groups(model)
    assert len(groups) == 2
    pretrained, scratch = groups[0], groups[1]
    assert pretrained['lr'] == 2e-5
    assert scratch['lr'] == 2e-4

    pretrained_ids = {id(p) for p in pretrained['params']}
    scratch_ids = {id(p) for p in scratch['params']}

    # Spot-check pretrained: stage 1 block 0 attention weights → pretrained group
    trans_param = model.layers[1][1][0].attn.attn.in_proj_weight
    assert id(trans_param) in pretrained_ids, "transformer layers.1.* not in pretrained group"

    # Spot-check scratch: det_ops, clf, sal, stem, fusion_conv → scratch group
    for det_p in model.det_ops.parameters():
        assert id(det_p) in scratch_ids, "det_ops param not in scratch group"
    assert id(model.clf.weight) in scratch_ids
    assert id(model.sal.weight) in scratch_ids
    assert id(model.stem[0].weight) in scratch_ids
    assert id(model.fusion_conv[0].weight) in scratch_ids


def test_freeze_loop_does_not_freeze_det_ops():
    """Replicates train.py:130-132. det_ops must remain trainable."""
    model = _build_model()
    for name, param in model.named_parameters():
        if name.startswith('ops.'):
            param.requires_grad = False
    for name, param in model.named_parameters():
        if name.startswith('det_ops.'):
            assert param.requires_grad, f"det_ops param wrongly frozen: {name}"


def test_param_count_in_expected_range():
    model = _build_model()
    total = sum(p.numel() for p in model.parameters())
    det = sum(p.numel() for p in model.det_ops.parameters())
    # Expect total ~24-26M (MiT-B2 + Quad_L2Net + heads),
    # det branch ~440k.
    assert 20_000_000 <= total <= 30_000_000, f"total params {total:,} outside expected band"
    assert 300_000 <= det <= 600_000, f"det_ops params {det:,} outside expected band"
    print(f"Hybrid model: total={total:,}, det_trunk={det:,}, "
          f"desc_trunk+heads={total - det:,}")


# ---------------------------------------------------------------------------
# Experiment 7b: pretrained initialisation
# ---------------------------------------------------------------------------

_R2D2_CKPT = Path(__file__).resolve().parent.parent / 'models' / 'r2d2_WASF_N16.pt'
_EXP7_CKPT = (Path(__file__).resolve().parent.parent / 'models'
              / 'transformer-htriplet-50ep-cosinefix.pt49')


def test_det_pretrained_loads_r2d2_ops_into_det_ops():
    if not _R2D2_CKPT.exists():
        import pytest; pytest.skip(f'{_R2D2_CKPT} missing')
    model = Hybrid_ConvDet_TransDesc_ConfCFS(det_pretrained=str(_R2D2_CKPT))
    ck = torch.load(_R2D2_CKPT, map_location='cpu', weights_only=False)
    sd = ck['state_dict']
    # First and last conv weights should match the R2D2 source
    assert torch.allclose(sd['module.ops.0.weight'], model.det_ops[0].weight.data)
    assert torch.allclose(sd['module.ops.22.weight'], model.det_ops[22].weight.data)


def test_desc_pretrained_loads_transformer_branch_from_exp7():
    if not _EXP7_CKPT.exists():
        import pytest; pytest.skip(f'{_EXP7_CKPT} missing')
    model = Hybrid_ConvDet_TransDesc_ConfCFS(desc_pretrained=str(_EXP7_CKPT))
    ck = torch.load(_EXP7_CKPT, map_location='cpu', weights_only=False)
    sd = ck['state_dict']
    # Pick a deterministic transformer key under layers.1 (not the stem).
    key = 'layers.1.1.0.norm1.weight'
    obj = model
    for part in key.split('.')[:-1]:
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    dst = getattr(obj, key.split('.')[-1]).data
    assert torch.allclose(sd[key], dst), f'{key} not loaded from Exp7 checkpoint'
    # fusion_conv sanity check
    assert torch.allclose(sd['fusion_conv.0.weight'], model.fusion_conv[0].weight.data)


def test_clf_sal_stay_fresh_under_both_pretraineds():
    if not _R2D2_CKPT.exists() or not _EXP7_CKPT.exists():
        import pytest; pytest.skip('checkpoint(s) missing')
    model = Hybrid_ConvDet_TransDesc_ConfCFS(
        det_pretrained=str(_R2D2_CKPT),
        desc_pretrained=str(_EXP7_CKPT))
    r2d2 = torch.load(_R2D2_CKPT, map_location='cpu', weights_only=False)['state_dict']
    exp7 = torch.load(_EXP7_CKPT, map_location='cpu', weights_only=False)['state_dict']
    # Hybrid's clf/sal must differ from BOTH source checkpoints — the filters
    # must drop `clf`/`sal` so the heads train from scratch against the R2D2
    # feature substrate.
    assert not torch.allclose(r2d2['module.clf.weight'], model.clf.weight.data)
    assert not torch.allclose(r2d2['module.sal.weight'], model.sal.weight.data)
    assert not torch.allclose(exp7['clf.weight'], model.clf.weight.data)
    assert not torch.allclose(exp7['sal.weight'], model.sal.weight.data)


if __name__ == '__main__':
    test_forward_shapes(); print("forward_shapes OK")
    test_backward_both_branches_get_gradients(); print("backward_both_branches OK")
    test_detector_heads_gradient_only_via_det_ops(); print("detector_grad_isolation OK")
    test_descriptor_loss_does_not_grad_det_ops(); print("descriptor_grad_isolation OK")
    test_param_groups_routing(); print("param_groups_routing OK")
    test_freeze_loop_does_not_freeze_det_ops(); print("freeze_loop OK")
    test_param_count_in_expected_range(); print("param_count OK")
    test_det_pretrained_loads_r2d2_ops_into_det_ops(); print("det_pretrained_load OK")
    test_desc_pretrained_loads_transformer_branch_from_exp7(); print("desc_pretrained_load OK")
    test_clf_sal_stay_fresh_under_both_pretraineds(); print("clf_sal_fresh OK")
    print("\nAll 10 hybrid tests passed.")
