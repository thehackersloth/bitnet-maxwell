# Tesla M40 (sm_5.2) benchmarks

Tested on Tesla M40 24GB, CUDA 12.4, driver 550.x, PyTorch 2.5.1+cu124.

## W2A8 GEMV correctness + speed

All shapes used by BitNet-b1.58-2B-4T. Each test:
1. Random ternary weights (-1, 0, 1) packed via Microsoft's int2 layout.
2. Random int8 activations.
3. Kernel output compared to numpy reference for bitwise correctness.
4. Timed against PyTorch's BF16 GEMV baseline on the same hardware.

```
GPU: Tesla M40  (compute capability 5.2)

  ✅ shape( 2560 ×  2560): kernel   31.55µs   bf16   80.61µs   2.55× faster
  ✅ shape( 3840 ×  2560): kernel   32.61µs   bf16  115.05µs   3.53× faster
  ✅ shape(13824 ×  2560): kernel   97.90µs   bf16  373.18µs   3.81× faster
  ✅ shape( 2560 ×  6912): kernel   87.21µs   bf16  203.30µs   2.33× faster
  ✅ shape( 3200 ×  3200): kernel   35.47µs   bf16  129.41µs   3.65× faster
  ✅ shape( 4800 ×  3200): kernel   50.11µs   bf16  177.95µs   3.55× faster
  ✅ shape( 3200 × 10240): kernel  130.66µs   bf16  453.09µs   3.47× faster
  ✅ shape(20480 ×  3200): kernel  174.78µs   bf16  670.83µs   3.84× faster

  ✅ ALL SHAPES CORRECT
```

## End-to-end inference

BitNet-b1.58-2B-4T (microsoft/bitnet-b1.58-2B-4T, base, no fine-tuning):

```
Model load time:      6.8 s
Compile (no-op on M40 — torch.compile skipped):  1.3 s
GPU memory:           7.6 GB / 12 GB (M40 12GB variant)
Greedy decode:        30.1 tok/s
```

Sample generations (greedy, max_new=40):

```
prompt: "The capital of France is"
output: "The capital of France is Paris. Paris is the capital of France.
         Paris is a city in France. Paris is a city in Europe."

prompt: "Once upon a time"
output: "Once upon a time there was a little girl who lived in a small
         village. She had a beautiful smile and was loved by all who knew her."
```

## Comparison: same hardware, other software paths

For reference, every other GPU inference path tested on M40 produces garbage on BitNet:

| Stack                                  | Status on M40    | Notes |
|----------------------------------------|------------------|-------|
| stock llama.cpp (CUDA)                 | ❌ garbage        | BitNet kernels expect Pascal+ intrinsics |
| stock llama.cpp (Vulkan)               | ❌ garbage        | Same |
| qvac-fabric-llm.cpp (CUDA sm_52 build) | ❌ garbage        | Inherits the same BitNet kernel path |
| qvac-fabric-llm.cpp (Vulkan)           | ❌ garbage        | |
| upstream Microsoft BitNet GPU          | ❌ won't compile  | Hardcoded compute_80 |
| **bitnet-maxwell (this repo)**         | ✅ coherent       | 30 tok/s, all 30 layers stable |
| CPU bitnet.cpp                         | ✅ coherent       | ~12 tok/s on Xeon 2680v3 |

The CPU path works but is 2–3× slower than the M40 GPU path. With a $60 used M40, you get faster-than-CPU inference for less than a single month of cloud A100 rental.
