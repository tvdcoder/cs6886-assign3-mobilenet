# MobileNet-v2 Quantization on CIFAR-10

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![WandB](https://img.shields.io/badge/Weights_&_Biases-FFBE00?logo=weightsandbiases&logoColor=black)

This repository implements a custom "Fake Quantization" engine for MobileNet-v2 from scratch, without using PyTorch's quantization API or external compression libraries.

## 📂 Project Structure
* `model.py`: Modified MobileNet-v2 architecture (stride 1 for CIFAR-10).
* `quantization.py`: Custom `FakeQuantize` autograd function (Symmetric Linear Quantization).
* `train.py`: Training loop with WandB logging and checkpointing.
* `calc_size.py`: Script to calculate theoretical model size (weights + metadata) and activation memory.
* `run_sweep.sh`: Shell script to reproduce the hyperparameter sweep.

## 🛠️ Requirements
* Python 3.8+
* PyTorch
* Torchvision
* WandB (Weights & Biases)

**Install dependencies:**
```bash
pip install torch torchvision wandb
🚀 Usage
1. Train Baseline (FP32)

To train the uncompressed baseline model:

Bash
python train.py --w_bits 32 --a_bits 32 --run_name baseline
2. Train Compressed Model

To train the best performing configuration (4-bit Weights, 8-bit Activations):

Bash
python train.py --w_bits 4 --a_bits 8 --run_name w4_a8
3. Run Experiments Sweep

To reproduce the Parallel Coordinates chart data:

Bash
chmod +x run_sweep.sh
./run_sweep.sh
4. Calculate Model Size

To generate the compression analysis table:

Bash
python calc_size.py
📊 Results
Configuration	Accuracy	Model Size (MB)	Compression Ratio
FP32 (Baseline)	90.82%	10.48 MB	1.00x
W4-A8 (Best)	88.77%	1.61 MB	6.50x
W4-A4 (Aggressive)	71.56%	1.35 MB	7.75x
📝 Design Notes
Quantization Scheme: Symmetric Linear Quantization (Straight-Through Estimator).

Metadata Overhead: We account for 1 Float32 scale factor per quantized layer.

Architecture: MobileNet-v2 with stride=1 in the first layer to preserve CIFAR-10 spatial resolution.