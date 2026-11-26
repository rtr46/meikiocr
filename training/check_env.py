# ./training/check_env.py
"""Checks that PyTorch can train on this machine's GPU (Pascal GPUs need a CUDA 12.6 or older build).

    .venv-train/Scripts/python training/check_env.py
"""

import sys
import time

import torch


def main():
    print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}")
    if not torch.cuda.is_available():
        sys.exit("error: CUDA is not available (CPU-only build, or no driver)")
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    archs = torch.cuda.get_arch_list()
    print(f"GPU: {name} ({arch}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB)")
    print(f"kernels built for: {' '.join(archs)}")
    if arch not in archs:
        sys.exit(f"error: this PyTorch build has no kernels for {arch}; install it from the cu126 index")

    conv = torch.nn.Conv2d(3, 64, 3, padding=1).cuda()
    x = torch.randn(16, 3, 640, 640, device="cuda")
    conv(x).sum().backward()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(10):
        conv(x).sum().backward()
    torch.cuda.synchronize()
    print(f"conv forward+backward OK ({(time.perf_counter() - t) * 100:.1f} ms per step)")


if __name__ == "__main__":
    main()
