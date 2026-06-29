# bitnet-maxwell

**Microsoft's BitNet b1.58 1-bit LLM inference running on Tesla M40 and other Maxwell-era GPUs (sm_5.2).**

Hardware that Microsoft, NVIDIA, and PyTorch all marked obsolete, doing what they said it couldn't.

> **Fine-tuning, too:** [**TRAINING.md**](TRAINING.md) — a reproducible recipe for training 1-bit BitNet LoRA specialists on a single M40 (~5.6 GB, ~20 min each), plus the non-obvious footguns (the EOS-masking bug, why loss lies, rank/lr that actually learns) that make it produce word-salad if you get them wrong.

## What this is

Microsoft's [bitnet.cpp](https://github.com/microsoft/BitNet) ships with a CUDA inference path for BitNet-b1.58-2B-4T that only compiles for compute capability 8.0 (Ampere / A100). The kernel uses three intrinsics introduced after Maxwell:

- `__dp4a` — Pascal sm_6.1+ (INT8 dot product)
- `__nv_bfloat16` — Ampere sm_8.0+ (bfloat16 type)
- `__activemask()` — Volta sm_7.0+ (warp activity mask)

This repo ports the kernel to Maxwell sm_5.2. Real, bitwise-correct, and on benchmarks **2–4× faster than the bfloat16 baseline on the same hardware**.

It also includes the Python-side patches needed to run Microsoft's `generate.py` end-to-end on Maxwell — replacing xformers/Triton-dependent ops with pure-PyTorch versions, fixing fp16 overflow points, and a handful of subtler bugs that only surface when you run the full pipeline.

The result: a Tesla M40 — eleven-year-old hardware that sells used for $60–80 — running BitNet b1.58-2B-4T at **30+ tokens/sec greedy decode** with coherent output.

## Why this matters

It is currently 2026 and most of the cheap, capable AI hardware on the secondary market has been formally abandoned by every layer of the stack:

| GPU                    | Arch     | List price (2014) | Used (2026) |
|------------------------|----------|--------------------|--------------|
| Tesla M40 24GB         | Maxwell  | $4,500             | $60–120      |
| Tesla M60 16GB         | Maxwell  | $3,000             | $80–150      |
| Quadro M5000/M6000     | Maxwell  | $2,000–4,000       | $40–200      |
| GTX 970 / 980 / 980 Ti | Maxwell  | $330–650           | $30–80       |
| GTX Titan X (Maxwell)  | Maxwell  | $999               | $80          |

These cards still have working memory, working cooling, and working CUDA. What they lost was *software support*. PyTorch dropped them, cuDNN dropped them, Triton dropped them. Every modern LLM stack assumes Volta-or-newer.

This repo proves that assumption is mostly software theater. Maxwell can still do real work — including state-of-the-art 1-bit LLM inference — if anyone takes ten hours to write the compatibility layer.

## Benchmarks (Tesla M40, sm_5.2)

W2A8 matrix multiply micro-benchmarks. All shapes verified bitwise-correct against a numpy reference.

| Shape (N × K)        | bitnet-maxwell W2A8 | PyTorch BF16 baseline | Speedup |
|----------------------|---------------------|------------------------|---------|
| 2560 × 2560          | 31.55 µs            | 80.61 µs               | 2.5×    |
| 3840 × 2560          | 32.61 µs            | 115.05 µs              | 3.5×    |
| 13824 × 2560         | 97.90 µs            | 373.18 µs              | 3.8×    |
| 2560 × 6912          | 87.21 µs            | 203.30 µs              | 2.3×    |
| 3200 × 3200          | 35.47 µs            | 129.41 µs              | 3.6×    |
| 4800 × 3200          | 50.11 µs            | 177.95 µs              | 3.5×    |
| 3200 × 10240         | 130.66 µs           | 453.09 µs              | 3.5×    |
| 20480 × 3200         | 174.78 µs           | 670.83 µs              | 3.8×    |

End-to-end inference (full BitNet-b1.58-2B-4T):

| Metric                | Value          |
|-----------------------|----------------|
| Model load time       | 6.8 s          |
| Greedy decode         | 30+ tok/s      |
| GPU memory usage      | 7.6 GB / 12 GB |
| Prompt: `"The capital of France is"` → `"Paris. Paris is the capital of France. Paris is a city in France. Paris is a city in Europe."` |

## How it works

### Kernel changes (`kernels/bitnet_kernels.h`)

The kernel logic is unchanged from upstream. Three pre-Volta substitutions make it compile and run on sm_5.2:

1. **`__dp4a` software fallback.** Maxwell has fast 32-bit integer multiplies, so a software emulation `c + a8[0]*b8[0] + a8[1]*b8[1] + a8[2]*b8[2] + a8[3]*b8[3]` produces the same result as the Pascal hardware instruction. Even with this fallback, the kernel beats the bfloat16 baseline 2–4×.

2. **`__nv_bfloat16` → `__half`.** Maxwell has fp16 storage but no bfloat16. Since the kernel only uses bf16 as a typed pointer and a single cast at the end, `#define __nv_bfloat16 __half` lets unchanged code compile and run with fp16 semantics.

3. **`__activemask() → 0xFFFFFFFF`.** The kernel's warp-reduction loop is divergence-free — every thread in the warp executes the same code — so the full mask is always correct.

Build target moves from `compute_80,code=compute_80` to `compute_52,code=sm_52`. That is the entire kernel patch: about 10 lines of diff against upstream.

### Python-side patches (`patches/model.py.patched`)

Getting the kernel to compile is the easy half. Getting Microsoft's full Python inference pipeline to run on Maxwell required ten further patches to `model.py` and `generate.py`. Each one is well-commented in the patched files; the short version:

1. **Per-row M-loop in the kernel dispatcher.** Microsoft's `.cu` only has shape templates for M=1 (single-token decode). For prefill (M=T), the dispatcher silently falls through to the else branch and returns zeros — every layer becomes identity. The fix loops over rows and dispatches M=1 per call.

2. **`bfloat16` → `float16` everywhere in tensor allocations.** Without this, the kernel writes fp16 bits into a tensor that PyTorch interprets as bf16. Memory-layout mismatch gives garbage output.

3. **All `@torch.compile` decorators disabled.** Triton has no Maxwell backend; force eager mode.

4. **`xformers.ops.RMSNorm` → pure-PyTorch fp32 RMSNorm.** xformers' RMSNorm is Triton-only.

5. **`xformers.ops.rope_padded` → pure-PyTorch HF Llama RoPE.** Replaces the Triton kernel with `cat([-x2, x1]) * sin + x * cos`-style rotate_half. **This bug bit hard during debugging**: complex-view pair-interleave style RoPE is a different rotation than half-split style, and the model just emits the same token forever with the wrong convention. Microsoft's model uses HF Llama / GPT-NeoX half-split.

6. **`fmha.memory_efficient_attention_forward` → `F.scaled_dot_product_attention`** with a causal mask built from `q_seqinfo`/`k_seqinfo` offsets. SDPA is in stock PyTorch and has a Maxwell CUDA path.

7. **Residual stream kept in fp32.** Without bf16's dynamic range, the residual exceeds fp16's 65504 ceiling around layer 28 of 30. Keeping the residual fp32 and casting to fp16 only at BitLinear input boundaries fixes it.

8. **FFN `squared_relu(x1) * x3` in fp32.** Squared activations can reach 10⁹ — way past fp16's ceiling — but the subsequent RMSNorm brings the magnitude back to O(1) before re-casting to fp16.

9. **KV cache writes via singleton slice.** `make_cache` returns an `.expand()`-ed view that broadcasts a singleton group dim. Advanced-indexed writes (`cache[0, positions] = ...`) to expanded tensors are silently no-ops. The fix is `cache[:, :, :, 0:1, :][0, positions] = xk_rot[0]`, which writes to the real underlying storage.

10. **RoPE position calc for decode.** `base = k_seqlen - q_seqlen` (NOT `k_offsets[0]` which is always 0 for single-batch). The previous bug always rotated the decode query at position 0, so the model kept generating the same token forever.

## Compatibility

| GPU                      | Arch       | sm  | Status   | Notes |
|--------------------------|------------|-----|----------|-------|
| Tesla M40                | Maxwell    | 5.2 | ✅ Tested | 12 GB, primary dev target |
| Tesla M60                | Maxwell    | 5.2 | Should work | Untested |
| GTX 970 / 980 / Titan X  | Maxwell    | 5.2 | Should work | 4–12 GB |
| Quadro M5000 / M6000     | Maxwell    | 5.2 | Should work | Workstation cards |
| Jetson TX1               | Maxwell    | 5.3 | Should work | Embedded |
| GTX 750 Ti               | Maxwell    | 5.0 | Likely    | Tight on VRAM (2–4 GB) |
| Anything Pascal+         | sm_6.0+    | ✅   | Use upstream `microsoft/BitNet` directly — it already supports you |

If you have a sm_5.0 or sm_5.3 card and want to test, change `compute_52,code=sm_52` in `kernels/compile.sh` to your arch.

## Installation

```bash
# 1. Clone Microsoft BitNet (kernel base + Python pipeline)
git clone --recursive https://github.com/microsoft/BitNet.git
cd BitNet/gpu

# 2. Apply this repo's kernel + Python patches
cp /path/to/bitnet-maxwell/kernels/* bitnet_kernels_maxwell/
cp /path/to/bitnet-maxwell/patches/model.py.patched model.py
cp /path/to/bitnet-maxwell/patches/generate.py.patched generate.py

# 3. Build the kernel for Maxwell
cd bitnet_kernels_maxwell && bash compile.sh && cd ..
# Point model.py at the maxwell .so — already set in patched file:
#   bitnet_lib = ctypes.CDLL('bitnet_kernels_maxwell/libbitnet.so')

# 4. Install Python deps (cu124 matches the M40 driver)
pip install "torch<2.6" --index-url https://download.pytorch.org/whl/cu124
pip install xformers==0.0.28.post3
pip install einops fire sentencepiece tiktoken blobfile transformers triton
```

## Quick start

Convert a HuggingFace BitNet checkpoint to the packed format Microsoft's GPU kernel needs:

```bash
# Download base BitNet-b1.58-2B-4T (or a fine-tune)
huggingface-cli download microsoft/bitnet-b1.58-2B-4T --local-dir ./bitnet-base

# Convert: safetensors → torch state → int2-packed checkpoint
python convert_safetensors.py \
    --safetensors_file ./bitnet-base/model.safetensors \
    --output ./ckpt/model_state.pt --model_name 2B
python convert_checkpoint.py --input ./ckpt/model_state.pt
cp ./bitnet-base/tokenizer.json ./bitnet-base/tokenizer_config.json ./ckpt/
```

Run inference on Maxwell:

```bash
echo "The capital of France is" | python generate.py ./ckpt
```

Expected output:

```
The capital of France is Paris. Paris is the capital of France.
Paris is a city in France. Paris is a city in Europe.
```

If you see `!!!!!!!` or `HOME HOME HOME`, something in the patch chain didn't apply — check `model.py`'s `ctypes.CDLL` path and confirm the `bitnet_kernels_maxwell/libbitnet.so` built successfully.

## Examples directory

- `examples/test_kernel.py` — direct W2A8 GEMV correctness + benchmark vs PyTorch BF16
- `examples/minimal_inference.py` — minimal driver showing end-to-end inference on a single prompt

## Repo layout

```
bitnet-maxwell/
├─ kernels/
│  ├─ bitnet_kernels.h        # Header with 3 Maxwell patches
│  ├─ bitnet_kernels.cu       # Unchanged from upstream
│  └─ compile.sh              # nvcc target sm_52
├─ patches/
│  ├─ model.py.patched        # Microsoft's model.py with 10 Maxwell patches
│  └─ generate.py.patched     # Microsoft's generate.py (dtype + tokenizer fixes)
├─ examples/
│  ├─ test_kernel.py
│  └─ minimal_inference.py
├─ benchmarks/
│  └─ m40_results.md
├─ LICENSE
└─ README.md
```

## Credits

- Microsoft Research for [BitNet b1.58-2B-4T](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) and the [reference GPU kernel](https://github.com/microsoft/BitNet/tree/main/gpu/bitnet_kernels).
- [kevbuh/bitnet](https://github.com/kevbuh/bitnet) — pure-PyTorch BitNet reference used to verify the correct RoPE convention.
- The BitNet b1.58 paper: [Ma et al., "The Era of 1-bit LLMs"](https://arxiv.org/pdf/2402.17764).

The kernel logic in `kernels/bitnet_kernels.cu` is Microsoft's, unchanged.
The compatibility patches in `kernels/bitnet_kernels.h` and `patches/*` are the contribution of this repo.

## License

MIT — see [LICENSE](LICENSE). Inherited from upstream Microsoft BitNet, which is also MIT.

## Contributing

If you get this working on another Maxwell SKU, open a PR with your benchmarks.
If you find a smaller patch, send it.
If you port the dp4a fallback to a `__shfl`-based or warp-cooperative implementation that runs faster on Maxwell, definitely send it.

The goal is to keep cheap hardware viable.
