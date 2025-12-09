#!/bin/bash
# Increased epochs to 50 for better convergence on compressed models

echo "Running W8 A8..."
python train.py --w_bits 8 --a_bits 8 --epochs 50 --run_name w8_a8_v2

echo "Running W8 A6..."
python train.py --w_bits 8 --a_bits 6 --epochs 50 --run_name w8_a6_v2

echo "Running W6 A8..."
python train.py --w_bits 6 --a_bits 8 --epochs 50 --run_name w6_a8_v2

echo "Running W6 A6..."
python train.py --w_bits 6 --a_bits 6 --epochs 50 --run_name w6_a6_v2

echo "Running W4 A8 (The Star)..."
python train.py --w_bits 4 --a_bits 8 --epochs 50 --run_name w4_a8_v2

echo "Running W4 A6..."
python train.py --w_bits 4 --a_bits 6 --epochs 50 --run_name w4_a6_v2

echo "Running W4 A4..."
python train.py --w_bits 4 --a_bits 4 --epochs 50 --run_name w4_a4_v2

echo "Running W2 A8..."
python train.py --w_bits 2 --a_bits 8 --epochs 50 --run_name w2_a8_v2