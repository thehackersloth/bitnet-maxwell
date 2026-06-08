"""Minimal end-to-end BitNet inference on Maxwell.

Loads a converted BitNet checkpoint and runs greedy decode on a prompt.
Demonstrates the full stack: maxwell kernel + patched model.py + KV cache.

Prerequisites:
  1. Apply patches/model.py.patched to Microsoft's BitNet/gpu/model.py
  2. Apply patches/generate.py.patched to BitNet/gpu/generate.py
  3. Build kernels/libbitnet.so via kernels/compile.sh
  4. Convert a checkpoint:
       python convert_safetensors.py --safetensors_file model.safetensors ...
       python convert_checkpoint.py --input model_state.pt

Usage:
    python minimal_inference.py /path/to/converted/ckpt "Your prompt here"
"""
import sys
import time

import torch
from transformers import AutoTokenizer

# Microsoft's BitNet gpu/ dir must be on PYTHONPATH
import model as fast
from model import ModelArgs
from xformers.ops.fmha.attn_bias import (
    BlockDiagonalCausalWithOffsetPaddedKeysMask as AttnBias,
)


def main(ckpt_dir, prompt, max_new=80):
    args = ModelArgs(use_kernel=True)
    device = "cuda"

    print(f"  loading model on {device}...", flush=True)
    m = fast.Transformer(args).to(device).to(torch.float16)
    state = torch.load(
        f"{ckpt_dir}/model_state_int2.pt",
        weights_only=True,
        map_location="cpu",
    )
    m.load_state_dict(state, strict=True)
    m.eval()

    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    ids = tok.encode(prompt)
    T = len(ids)
    max_total = T + max_new
    print(f"  prompt: {prompt!r}  ({T} tokens)", flush=True)

    cache = fast.make_cache(args=args, length=max_total, device=device, dtype=torch.float16)

    # --- prefill ---
    h = m.tok_embeddings(torch.tensor(ids, device=device)).to(torch.float16)
    ab = AttnBias.from_seqlens(q_seqlen=[T], kv_padding=max_total, kv_seqlen=[T])
    for i in range(args.n_layers):
        h = m.layers[i](h, cache[i], ab)

    def logits_of(h):
        # final fp32 norm + fp16 output projection
        var = h.pow(2).mean(-1, keepdim=True)
        nrm = h * torch.rsqrt(var + args.norm_eps)
        return m.output((nrm * m.norm.weight.float()).to(torch.float16)).float()

    generated = list(ids)
    logits = logits_of(h)

    # --- decode loop ---
    t0 = time.time()
    for step in range(max_new):
        next_id = int(logits[-1].argmax())
        generated.append(next_id)
        if next_id == tok.eos_token_id:
            break
        h = m.tok_embeddings(torch.tensor([next_id], device=device)).to(torch.float16)
        pos = len(generated) - 1
        ab = AttnBias.from_seqlens(q_seqlen=[1], kv_padding=max_total, kv_seqlen=[pos + 1])
        for i in range(args.n_layers):
            h = m.layers[i](h, cache[i], ab)
        logits = logits_of(h)
    elapsed = time.time() - t0
    n_new = len(generated) - T
    print(f"  decoded {n_new} tokens in {elapsed:.2f}s = {n_new / elapsed:.1f} tok/s", flush=True)
    print()
    print(tok.decode(generated))


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "./ckpt"
    prompt = sys.argv[2] if len(sys.argv) > 2 else "The capital of France is"
    main(ckpt, prompt)
