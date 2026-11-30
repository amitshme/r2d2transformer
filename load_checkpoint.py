import torch

def load_pretrained_mit_b2(model, pretrained_path='mit_b2.pth'):
    """
    Load pretrained MiT-B2 weights into Transform_Quad_L2Net_ConfCFS.
    
    What transfers:
        - Stage 0: transformer blocks + norm (NOT patch embed / stem)
        - Stages 1-3: patch embed + transformer blocks + norms (FULL)
    
    What stays randomly initialized:
        - stem (your custom 2x 3x3 conv vs pretrained 7x7 conv)
        - convs (projection heads)
        - fusion_conv
        - upsample1, upsample2
        - clf, sal
        - ops (dead weights from parent class)
    """
    checkpoint = torch.load(pretrained_path, map_location='cpu')
    pretrained = checkpoint['state_dict']
    model_state = model.state_dict()
    
    loaded = []
    skipped_shape = []
    skipped_not_found = []
    
    new_state = dict(model_state)  # start with current weights
    
    for pt_key, pt_val in pretrained.items():
        # Only care about backbone weights
        if not pt_key.startswith('backbone.'):
            continue
        
        # Remove 'backbone.' prefix to get model key
        model_key = pt_key.replace('backbone.', '', 1)
        
        # Skip stage 0 patch embed — our stem is different architecture
        # Pretrained: layers.0.0.projection.weight [64, 3, 7, 7]
        # Our model:  layers.0.0 is self.stem (two 3x3 convs)
        if model_key.startswith('layers.0.0.'):
            skipped_not_found.append(
                f"{pt_key} -> {model_key} (stem mismatch, skipping)"
            )
            continue
        
        if model_key in model_state:
            if pt_val.shape == model_state[model_key].shape:
                new_state[model_key] = pt_val
                loaded.append(f"  ✓ {pt_key:55s} -> {model_key}")
            else:
                skipped_shape.append(
                    f"  ✗ {pt_key} {list(pt_val.shape)} vs {model_key} {list(model_state[model_key].shape)}"
                )
        else:
            skipped_not_found.append(f"  ? {pt_key} -> {model_key} NOT FOUND in model")
    
    model.load_state_dict(new_state)
    
    # ===================== Report =====================
    print("=" * 70)
    print("PRETRAINED WEIGHT LOADING REPORT")
    print("=" * 70)
    
    print(f"\n✓ Successfully loaded: {len(loaded)}")
    for line in loaded:
        print(line)
    
    if skipped_shape:
        print(f"\n✗ Shape mismatch: {len(skipped_shape)}")
        for line in skipped_shape:
            print(line)
    
    if skipped_not_found:
        print(f"\n? Skipped / Not found: {len(skipped_not_found)}")
        for line in skipped_not_found:
            print(line)
    
    # Count parameters
    loaded_params = 0
    total_params = sum(p.numel() for p in model.parameters())
    for pt_key, pt_val in pretrained.items():
        if not pt_key.startswith('backbone.'):
            continue
        model_key = pt_key.replace('backbone.', '', 1)
        if model_key.startswith('layers.0.0.'):
            continue
        if model_key in model_state and pt_val.shape == model_state[model_key].shape:
            loaded_params += pt_val.numel()
    
    print(f"\n{'='*70}")
    print(f"Loaded parameters: {loaded_params:,} / {total_params:,} "
          f"({100.0 * loaded_params / total_params:.1f}%)")
    print(f"Randomly initialized: {total_params - loaded_params:,} "
          f"({100.0 * (total_params - loaded_params) / total_params:.1f}%)")
    print(f"{'='*70}")
    
    return model