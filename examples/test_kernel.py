"""W2A8 BitLinear kernel correctness + benchmark on Maxwell.

Compares the maxwell-built libbitnet.so against a numpy reference for
correctness, then benchmarks against PyTorch's bfloat16 GEMV on the same
hardware. All shapes tested are sizes used by BitNet-b1.58-2B-4T.

Usage:
    python test_kernel.py
"""
import ctypes
import os
import sys
import time

import numpy as np
import torch
import torch.utils.benchmark as benchmark


KERNEL = os.environ.get(
    "BITNET_MAXWELL_LIB",
    os.path.join(os.path.dirname(__file__), "..", "kernels", "libbitnet.so"),
)
if not os.path.isfile(KERNEL):
    sys.exit(
        f"ERROR: kernel .so not found at {KERNEL}.\n"
        "Build it first:\n"
        "  cd kernels && bash compile.sh\n"
    )
lib = ctypes.CDLL(KERNEL)


def pack_int2(w_int8):
    """Pack 4 signed-2-bit weights per int8 byte (Microsoft format)."""
    assert w_int8.dim() == 2
    N, K = w_int8.shape
    assert K % 4 == 0
    # Microsoft's i2_s packing — see Microsoft's convert_checkpoint.py
    w = (w_int8 + 2).to(torch.uint8)  # map [-1,0,1] -> [1,2,3]
    packed = torch.zeros(N, K // 4, dtype=torch.int8, device=w.device)
    for i in range(4):
        packed |= (w[:, i::4] << (2 * i))
    return packed


def call_kernel(x_int8, w_packed, scale, weight_scale):
    """Call the maxwell kernel and return fp16 output."""
    M = x_int8.shape[0]
    N = w_packed.shape[0]
    K = w_packed.shape[1] * 4
    out = torch.zeros(M, N, dtype=torch.float16, device="cuda")
    stream = torch.cuda.current_stream()
    lib.bitlinear_int8xint2(
        ctypes.c_void_p(x_int8.data_ptr()),
        ctypes.c_void_p(w_packed.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(scale.data_ptr()),
        ctypes.c_void_p(weight_scale.data_ptr()),
        ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K),
        ctypes.c_void_p(stream.cuda_stream),
    )
    return out


def bench_one(N, K, n_iters=100):
    """Run one shape (M=1): kernel correctness + speed vs BF16 baseline."""
    torch.manual_seed(0)
    device = "cuda"
    # Random int8 activations (per-token absmax/127 scale)
    x_int8 = torch.randint(-127, 127, (1, K), dtype=torch.int8, device=device)
    scale = torch.tensor([1.0], dtype=torch.float16, device=device)

    # Ternary weights packed
    w_int8 = torch.randint(-1, 2, (N, K), dtype=torch.int8, device=device)
    w_packed = pack_int2(w_int8)
    ws = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float16, device=device)

    out_kernel = call_kernel(x_int8, w_packed, scale, ws)

    # Numpy reference
    x_np = x_int8.cpu().numpy().astype(np.int32)
    w_np = w_int8.cpu().numpy().astype(np.int32)
    out_ref = (x_np @ w_np.T).astype(np.float32)
    out_kernel_f = out_kernel.cpu().numpy().astype(np.float32)
    correct = np.allclose(out_kernel_f, out_ref, atol=1e-2, rtol=1e-2)

    # Speed test
    def kernel_call():
        call_kernel(x_int8, w_packed, scale, ws)
    t_kernel = benchmark.Timer(stmt="kernel_call()", globals={"kernel_call": kernel_call}).timeit(n_iters)

    # PyTorch BF16 baseline (BitNet's "default" if no custom kernel)
    x_bf = torch.randn(1, K, dtype=torch.bfloat16, device=device)
    w_bf = torch.randn(N, K, dtype=torch.bfloat16, device=device)
    def torch_baseline():
        torch.nn.functional.linear(x_bf, w_bf)
    t_torch = benchmark.Timer(stmt="torch_baseline()", globals={"torch_baseline": torch_baseline}).timeit(n_iters)

    us_kernel = t_kernel.mean * 1e6
    us_torch = t_torch.mean * 1e6
    speedup = us_torch / us_kernel
    status = "✅" if correct else "❌"
    print(f"  {status} shape({N:>5} × {K:>5}): kernel {us_kernel:7.2f}µs   bf16 {us_torch:7.2f}µs   {speedup:.2f}× faster")
    return correct


def main():
    cap = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name()
    print(f"\n  GPU: {name}  (compute capability {cap[0]}.{cap[1]})")
    if cap >= (6, 0):
        print(f"  NOTE: This is Pascal+ — use Microsoft's upstream kernel for full speed.\n")
    else:
        print(f"  Maxwell — testing bitnet-maxwell port.\n")

    # BitNet-b1.58-2B-4T shapes
    shapes = [
        (2560, 2560),    # wo
        (3840, 2560),    # wqkv
        (13824, 2560),   # w13 (FFN gate+up)
        (2560, 6912),    # w2 (FFN down)
        # 3.8B variant shapes
        (3200, 3200),
        (4800, 3200),
        (3200, 10240),
        (20480, 3200),
    ]
    all_ok = True
    for N, K in shapes:
        ok = bench_one(N, K, n_iters=100)
        all_ok = all_ok and ok

    print(f"\n  {'✅ ALL SHAPES CORRECT' if all_ok else '❌ FAILURES DETECTED'}\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
