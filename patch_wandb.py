import wandb
import torch
import torch.nn as nn
from model import get_mobilenet_cifar

# --- CONFIG ---
ENTITY = "tanaysunnam2017-qualcomm"
PROJECT = "cs6886-assign3"

# --- RE-USING YOUR SIZE CALCULATION LOGIC ---
def get_model_size_mb(w_bits, a_bits):
    # Re-instantiate model to count bits exactly like before
    model = get_mobilenet_cifar(w_bits=w_bits, a_bits=a_bits)
    
    total_bits_weights = 0
    
    # 1. Weights + Metadata
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
            layer_w_bits = getattr(module, 'w_bits', 32)
            num_params = module.weight.numel()
            total_bits_weights += num_params * layer_w_bits
            if layer_w_bits < 32:
                total_bits_metadata = 32 # Scale factor
                total_bits_weights += total_bits_metadata
            if module.bias is not None:
                total_bits_weights += module.bias.numel() * 32

    # 2. Activations (Estimate)
    act_sizes = []
    def hook_fn(module, input, output):
        layer_a_bits = getattr(module, 'a_bits', 32)
        act_sizes.append(output.numel() * layer_a_bits)

    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(hook_fn))

    dummy_input = torch.randn(1, 3, 32, 32)
    model(dummy_input)
    for h in hooks: h.remove()
    
    size_mb = (total_bits_weights + sum(act_sizes)) / (8 * 1024 * 1024)
    return size_mb

# --- THE PATCHING LOGIC ---
print(f"Connecting to WandB project: {ENTITY}/{PROJECT}...")
api = wandb.Api()
runs = api.runs(f"{ENTITY}/{PROJECT}")

# Calculate Baseline (32-bit) Size for ratio
base_size = get_model_size_mb(32, 32)
print(f"Baseline Size (FP32): {base_size:.4f} MB")

print(f"Found {len(runs)} runs. Updating metrics...")

for run in runs:
    # Get config from the existing run
    w = run.config.get('w_bits')
    a = run.config.get('a_bits')
    
    if w is None or a is None:
        continue 
        
    # Calculate metrics
    current_size = get_model_size_mb(w, a)
    ratio = base_size / current_size
    
    # Inject into WandB
    run.summary["model_size_mb"] = current_size
    run.summary["compression_ratio"] = ratio
    run.summary.update()
    
    print(f"Updated {run.name}: Size={current_size:.2f}MB, Ratio={ratio:.2f}x")

print("✅ Success! Go refresh your WandB dashboard.")