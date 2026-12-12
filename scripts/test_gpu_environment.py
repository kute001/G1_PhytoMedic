"""
PhytoMedic GPU Detection, CUDA Configuration & Verification Smoke Test
====================================================================
1. Detects system GPU hardware (NVIDIA RTX 3050 Laptop GPU, 4GB VRAM).
2. Checks PyTorch CUDA availability.
3. Executes a full GPU smoke test:
   - Device name, available memory, CUDA version, PyTorch version.
   - Allocates a test tensor on cuda:0.
   - Runs forward and backward pass on a dummy convolutional layer on cuda:0.
"""

import sys
import os

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

import torch
import torchvision


def check_and_smoke_test_gpu():
    print("=" * 60)
    print("STEP 6: GPU DETECTION AND CONFIGURATION")
    print("=" * 60)

    pytorch_version = torch.__version__
    cuda_available = torch.cuda.is_available()

    print(f"PyTorch version: {pytorch_version}")
    print(f"TorchVision version: {torchvision.__version__}")
    print(f"CUDA available: {cuda_available}")

    if not cuda_available:
        print("[WARNING] CUDA is reported as False. Running on CPU mode.")
        device = "cpu"
        return device

    device = "cuda:0"
    gpu_name = torch.cuda.get_device_name(0)
    vram_bytes = torch.cuda.get_device_properties(0).total_memory
    vram_gb = vram_bytes / (1024 ** 3)
    cuda_ver = torch.version.cuda

    print(f"GPU name: {gpu_name}")
    print(f"GPU memory: {vram_gb:.2f} GB ({vram_bytes / (1024 ** 2):.0f} MiB)")
    print(f"CUDA version: {cuda_ver}")
    print(f"PyTorch version: {pytorch_version}")

    print("\n" + "=" * 60)
    print("STEP 7: GPU SMOKE TEST")
    print("=" * 60)

    # GPU Tensor Test
    x = torch.randn(4, 3, 224, 224, device=device)
    print(f"Device: {gpu_name}")
    print(f"CUDA available: {cuda_available}")
    print(f"GPU memory: {vram_gb:.2f} GB")
    print(f"Test tensor device: {x.device}")

    # Convolutional forward and backward pass
    conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
    out = conv(x)
    loss = out.sum()
    loss.backward()
    print(f"Test conv forward/backward output shape: {out.shape} on {out.device}")
    print(f"Test conv weight grad computed successfully: {conv.weight.grad is not None}")
    print(f"Current allocated VRAM: {torch.cuda.memory_allocated(0) / (1024**2):.2f} MiB")
    print(f"Current reserved VRAM: {torch.cuda.memory_reserved(0) / (1024**2):.2f} MiB")
    print("\n[SUCCESS] GPU smoke test passed! GPU is verified and ready for training.")

    return device


if __name__ == "__main__":
    check_and_smoke_test_gpu()
