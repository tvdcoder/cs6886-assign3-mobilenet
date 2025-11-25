#!/bin/bash

# 1. Weights: 8-bit, Activations: 8-bit
echo "Running W8 A8..."
python train.py --w_bits 8 --a_bits 8 --epochs 15 --run_name w8_a8

# 2. Weights: 8-bit, Activations: 6-bit
echo "Running W8 A6..."
python train.py --w_bits 8 --a_bits 6 --epochs 15 --run_name w8_a6

# 3. Weights: 6-bit, Activations: 8-bit
echo "Running W6 A8..."
python train.py --w_bits 6 --a_bits 8 --epochs 15 --run_name w6_a8

# 4. Weights: 6-bit, Activations: 6-bit
echo "Running W6 A6..."
python train.py --w_bits 6 --a_bits 6 --epochs 15 --run_name w6_a6

# 5. Weights: 4-bit, Activations: 8-bit (Good compression)
echo "Running W4 A8..."
python train.py --w_bits 4 --a_bits 8 --epochs 15 --run_name w4_a8

# 6. Weights: 4-bit, Activations: 6-bit
echo "Running W4 A6..."
python train.py --w_bits 4 --a_bits 6 --epochs 15 --run_name w4_a6

# 7. Weights: 4-bit, Activations: 4-bit (Aggressive)
echo "Running W4 A4..."
python train.py --w_bits 4 --a_bits 4 --epochs 15 --run_name w4_a4

# 8. Weights: 2-bit, Activations: 8-bit (Extreme test)
echo "Running W2 A8..."
python train.py --w_bits 2 --a_bits 8 --epochs 15 --run_name w2_a8