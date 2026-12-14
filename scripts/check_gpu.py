"""Sanity check: can PyTorch see and actually compute on the GPU?"""
import time

import torch

print(f"PyTorch version   : {torch.__version__}")
print(f"CUDA available    : {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("No GPU visible to PyTorch - training would fall back to CPU.")

props = torch.cuda.get_device_properties(0)
free, total = torch.cuda.mem_get_info()
print(f"GPU               : {props.name}")
print(f"Compute capability: {props.major}.{props.minor}")
print(f"VRAM free / total : {free / 1e9:.2f} / {total / 1e9:.2f} GB")
print(f"bf16 supported    : {torch.cuda.is_bf16_supported()}")

# Prove it computes: multiply two 4096x4096 matrices on CPU vs GPU.
a, b = torch.randn(4096, 4096), torch.randn(4096, 4096)
t = time.perf_counter(); a @ b; cpu = time.perf_counter() - t

a, b = a.cuda(), b.cuda()
(a @ b); torch.cuda.synchronize()  # warm-up
t = time.perf_counter(); a @ b; torch.cuda.synchronize(); gpu = time.perf_counter() - t
print(f"4096x4096 matmul  : CPU {cpu * 1000:.0f} ms vs GPU {gpu * 1000:.1f} ms  (~{cpu / gpu:.0f}x faster)")
