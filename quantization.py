import torch
import torch.nn as nn
import torch.nn.functional as F

class FakeQuantize(torch.autograd.Function):
    """
    Straight-Through Estimator (STE) for quantization.
    Forward pass: rounds the weights.
    Backward pass: passes gradients through as if no rounding happened.
    """
    @staticmethod
    def forward(ctx, inputs, bits):
        if bits >= 32:
            return inputs
            
        # Calculate scale
        # We use symmetric quantization: range [-2^(bits-1), 2^(bits-1) - 1]
        q_min = -2**(bits - 1)
        q_max = 2**(bits - 1) - 1
        
        # Find the absolute max value for scaling
        max_val = inputs.abs().max()
        scale = max_val / q_max
        
        # Quantize
        # Clamp is essential to handle outliers
        inputs_quant = torch.clamp(torch.round(inputs / scale), q_min, q_max)
        
        # De-quantize (Fake Quantization) so the values are back in float magnitude
        inputs_approx = inputs_quant * scale
        
        return inputs_approx

    @staticmethod
    def backward(ctx, grad_output):
        # Straight-through estimator: gradient just passes through
        return grad_output, None

def quantize_tensor(x, bits):
    return FakeQuantize.apply(x, bits)

class QuantizedConv2d(nn.Conv2d):
    """
    Custom Conv2d layer that quantizes weights and inputs on the fly.
    """
    def __init__(self, in_channels, out_channels, kernel_size, 
                 stride=1, padding=0, dilation=1, groups=1, bias=True, 
                 w_bits=32, a_bits=32):
        super(QuantizedConv2d, self).__init__(in_channels, out_channels, kernel_size,
                                              stride, padding, dilation, groups, bias)
        self.w_bits = w_bits
        self.a_bits = a_bits

    def forward(self, input):
        # 1. Quantize Input (Activations)
        if self.a_bits < 32:
            input_q = quantize_tensor(input, self.a_bits)
        else:
            input_q = input

        # 2. Quantize Weights
        if self.w_bits < 32:
            weight_q = quantize_tensor(self.weight, self.w_bits)
        else:
            weight_q = self.weight

        # 3. Perform Convolution
        return F.conv2d(input_q, weight_q, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)