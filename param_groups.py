def get_param_groups(model):
    pretrained_params = []
    scratch_params = []

    pretrained_prefixes = (
        'layers.0.1.', 'layers.0.2.',
        'layers.1.', 'layers.2.', 'layers.3.',
    )

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(name.startswith(p) for p in pretrained_prefixes):
            pretrained_params.append(param)
        else:
            scratch_params.append(param)

    # scratch now includes: stem, convs, fusion_conv, upsample1, upsample2,
    # clf, sal, subpix, and Stage 0 SR convs (which ARE pretrained at
    # sr_ratio=8 but are small enough that the scratch LR is fine).

    return [
        {'params': pretrained_params, 'lr': 2e-5,  'weight_decay': 0.01},
        {'params': scratch_params,    'lr': 2e-4,  'weight_decay': 0.01},
    ]