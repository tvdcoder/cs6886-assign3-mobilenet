import torch
import torch.nn as nn
import numpy as np
import struct
import os
from model import get_mobilenet_cifar

# --- CONFIG ---
CHECKPOINT_PATH = "checkpoints/w4_a8_v2.pth"  # Your best model
OUTPUT_FILENAME = "mobilenet_w4_packed.bin"
W_BITS = 4

# --- LOAD MODEL ---
print(f"Loading model from {CHECKPOINT_PATH}...")
device = torch.device('cpu')
model = get_mobilenet_cifar(w_bits=W_BITS, a_bits=8) # Activations don't affect weight file size
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
model.eval()

packed_bytes = bytearray()
total_params = 0

print("Packing weights into 4-bit binary format...")

# --- PACKING LOOP ---
for name, module in model.named_modules():
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        # 1. Get the float weights
        w = module.weight.detach()
        
        # 2. Recalculate the Scale (Symmetric)
        # Range for 4-bit signed: -8 to 7
        q_max = 2**(W_BITS - 1) - 1  # 7
        scale = w.abs().max() / q_max
        
        # 3. Quantize to Integers [-8, 7]
        w_int = torch.clamp(torch.round(w / scale), -8, 7).to(torch.int8)
        
        # 4. Flatten and Pack
        w_flat = w_int.flatten()
        
        # Padding if odd number of weights
        if w_flat.numel() % 2 != 0:
            w_flat = torch.cat([w_flat, torch.tensor([0], dtype=torch.int8)])
        
        # Split into High and Low nibbles
        # We mask with 0x0F to ensure we only take the last 4 bits
        high_nibbles = w_flat[0::2] & 0x0F
        low_nibbles  = w_flat[1::2] & 0x0F
        
        # Pack: [High 4 bits] | [Low 4 bits]
        # Example: w1=0010 (2), w2=0011 (3) -> byte=00100011 (35)
        packed_tensor = (high_nibbles << 4) | low_nibbles
        
        # Convert to python bytes
        packed_bytes.extend(packed_tensor.numpy().astype(np.uint8).tobytes())
        
        # 5. Save the Scale Factor (32-bit float)
        # We need this to de-quantize later
        packed_bytes.extend(struct.pack('f', scale.item()))
        
        total_params += w.numel()

# --- SAVE TO DISK ---
with open(OUTPUT_FILENAME, "wb") as f:
    f.write(packed_bytes)

# --- VERIFY SIZE ---
file_size_mb = os.path.getsize(OUTPUT_FILENAME) / (1024 * 1024)
print(f"\n✅ Success! Packed Model Saved.")
print(f"Original Params: {total_params:,}")
print(f"Packed File: {OUTPUT_FILENAME}")
print(f"Actual File Size: {file_size_mb:.4f} MB")