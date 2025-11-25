import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2
# This import expects quantization.py to exist in the same folder
from quantization import QuantizedConv2d

def replace_conv_layers(module, w_bits, a_bits):
    """
    Recursively replace standard nn.Conv2d with QuantizedConv2d
    """
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d):
            # Create a new quantized layer with same params
            new_layer = QuantizedConv2d(
                child.in_channels, child.out_channels, child.kernel_size,
                child.stride, child.padding, child.dilation, 
                child.groups, child.bias is not None,
                w_bits=w_bits, a_bits=a_bits
            )
            # Copy weights
            new_layer.weight = child.weight
            if child.bias is not None:
                new_layer.bias = child.bias
            
            # Replace in parent
            setattr(module, name, new_layer)
        else:
            # Recursively search deeper
            replace_conv_layers(child, w_bits, a_bits)

def get_mobilenet_cifar(num_classes=10, w_bits=32, a_bits=32):
    # Load standard model
    model = mobilenet_v2(weights=None)
    
    # --- MODIFICATION 1: Handle CIFAR-10 Resolution ---
    # Change first conv stride from 2 to 1 to preserve 32x32 size longer
    model.features[0][0].stride = (1, 1) 
    
    # --- MODIFICATION 2: Replace Linear Layer ---
    # Adjust classifier for 10 classes
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    
    # --- MODIFICATION 3: Inject Quantization ---
    # We recursively replace nn.Conv2d with our QuantizedConv2d
    # This allows us to control bits for the whole model dynamically
    if w_bits < 32 or a_bits < 32:
        replace_conv_layers(model, w_bits, a_bits)
        
    return model