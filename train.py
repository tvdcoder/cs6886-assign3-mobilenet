import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import argparse
import wandb
import os
from model import get_mobilenet_cifar
import time

def main():
    # --- CONFIGURATION ---
    parser = argparse.ArgumentParser(description='MobileNet Quantization')
    parser.add_argument('--w_bits', type=int, default=32, help='Weight quantization bits')
    parser.add_argument('--a_bits', type=int, default=32, help='Activation quantization bits')
    parser.add_argument('--epochs', type=int, default=150, help='Number of epochs') 
    parser.add_argument('--run_name', type=str, default=None, help='WandB run name')
    parser.add_argument('--lr', type=float, default=0.1, help='Initial learning rate')
    args = parser.parse_args()

    # --- M4 PRO DEVICE SETUP ---
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🚀 Training on: {device}")

    # --- WANDB INIT ---
    run_name = args.run_name if args.run_name else f"w{args.w_bits}_a{args.a_bits}"
    wandb.init(project="cs6886-assign3", name=run_name, config=args)

    # --- DATA PREP ---
    # We add Cutout-style augmentation logic or just stronger standard augs if needed
    # But standard RandomCrop + Flip is usually enough for 92% with enough epochs
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    if __name__ == '__main__':
        trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
        trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)

        testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
        testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)

    # --- MODEL & OPTIMIZER ---
    net = get_mobilenet_cifar(w_bits=args.w_bits, a_bits=args.a_bits)
    net = net.to(device)

    criterion = nn.CrossEntropyLoss()
    # OPTIMIZATION: Increased LR to 0.1 and Weight Decay to 5e-4 for better generalization
    optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- TRAINING LOOP ---
    best_acc = 0

    for epoch in range(args.epochs):
        net.train()
        train_loss = 0
        correct = 0
        total = 0
        for batch_idx, (inputs, targets) in enumerate(trainloader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        
        scheduler.step()
        train_acc = 100. * correct / total
        avg_train_loss = train_loss / len(trainloader)

        # Test
        net.eval()
        test_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = net(inputs)
                loss = criterion(outputs, targets)
                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        test_acc = 100. * correct / total
        avg_test_loss = test_loss / len(testloader)
        
        # Save checkpoint if best
        if test_acc > best_acc:
            best_acc = test_acc
            if not os.path.exists('checkpoints'):
                os.makedirs('checkpoints')
            torch.save(net.state_dict(), f'checkpoints/{run_name}.pth')

        # Log to WandB
        wandb.log({
            "epoch": epoch,
            "train_acc": train_acc,
            "train_loss": avg_train_loss,
            "test_acc": test_acc,
            "test_loss": avg_test_loss,
            "weight_quant_bits": args.w_bits,
            "activation_quant_bits": args.a_bits,
            "quantized_acc": test_acc 
        })
        
        print(f"Epoch {epoch+1}/{args.epochs} | Train: {train_acc:.2f}% | Test: {test_acc:.2f}%")

    print(f"Best Accuracy: {best_acc}%")
    wandb.finish()

if __name__ == '__main__':
    main()