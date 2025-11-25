import torch
import torch.nn as nn
from model import get_mobilenet_cifar

def get_model_size_mb(w_bits, a_bits):
    model = get_mobilenet_cifar(w_bits=w_bits, a_bits=a_bits)
    
    total_bits_weights = 0
    total_bits_activations = 0
    total_bits_metadata = 0 

    # 1. Calculate Weights & Metadata (Scale Factors)
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
            # Get bits for this specific layer
            layer_w_bits = getattr(module, 'w_bits', 32)
            
            num_params = module.weight.numel()
            total_bits_weights += num_params * layer_w_bits
            
            # Metadata: 1 float32 scale factor per layer if quantized
            if layer_w_bits < 32:
                total_bits_metadata += 32 
            
            if module.bias is not None:
                total_bits_weights += module.bias.numel() * 32 # Biases remain FP32

    # 2. Calculate Activation Size (Input to next layer)
    # We estimate this by running a dummy forward pass
    act_sizes = []
    def hook_fn(module, input, output):
        layer_a_bits = getattr(module, 'a_bits', 32)
        # Size = Batch(1) * Channels * Height * Width * Bits
        act_sizes.append(output.numel() * layer_a_bits)

    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(hook_fn))

    # Dummy pass (Batch size 1)
    dummy_input = torch.randn(1, 3, 32, 32)
    model(dummy_input)
    
    for h in hooks: h.remove()
    
    # Sum up
    size_weights_mb = (total_bits_weights + total_bits_metadata) / (8 * 1024 * 1024)
    size_act_mb = sum(act_sizes) / (8 * 1024 * 1024)
    
    return size_weights_mb, size_act_mb

# --- PRINT THE TABLE FOR THE PDF ---
print(f"{'Config':<15} | {'Weight (MB)':<12} | {'Act (MB)':<10} | {'Total (MB)':<10} | {'Comp. Ratio':<10}")
print("-" * 70)

# Baseline
base_w, base_a = get_model_size_mb(32, 32)
base_total = base_w + base_a
print(f"{'FP32 (Base)':<15} | {base_w:<12.4f} | {base_a:<10.4f} | {base_total:<10.4f} | {'1.00x':<10}")

# Best Config (W4-A8)
best_w, best_a = get_model_size_mb(4, 8)
best_total = best_w + best_a
ratio = base_total / best_total
print(f"{'W4-A8':<15} | {best_w:<12.4f} | {best_a:<10.4f} | {best_total:<10.4f} | {ratio:<.2f}x")

# Aggressive Config (W4-A4)
agg_w, agg_a = get_model_size_mb(4, 4)
agg_total = agg_w + agg_a
ratio_agg = base_total / agg_total
print(f"{'W4-A4':<15} | {agg_w:<12.4f} | {agg_a:<10.4f} | {agg_total:<10.4f} | {ratio_agg:<.2f}x")