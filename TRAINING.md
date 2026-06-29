# Training 1-bit BitNet LoRA specialists on a single old GPU

A reproducible recipe for fine-tuning **BitNet b1.58** (ternary / "1.58-bit") models
with LoRA on a **single Tesla M40 (Maxwell, sm_5.2)** — no rented GPUs, ~5.6 GB VRAM,
~20 min per specialist — and the **non-obvious footguns** that make it produce
word-salad if you get them wrong.

We hit every one of these. This doc is the version of events that would have saved us
six days.

---

## TL;DR — the recipe that works

1. **Completion-only masking.** Mask the *prompt* tokens to `-100`; train loss only on the
   response. Without this, the model just learns to echo the instruction and never learns answers.
2. **Mask padding by `attention_mask == 0`, NOT by `pad_token_id`.** If `pad_token == eos_token`
   (the HF default for many Llama-family tokenizers), masking by id **also masks the real
   `<|eot_id|>` ending every answer** — so the model never learns to *stop*, and generation
   craters into garbage past the answer. This single bug looks exactly like a "the model can't do
   long outputs" problem. It isn't.
3. **Append the stop token (`<|eot_id|>`) to every training output.**
4. **Use enough LoRA capacity: rank 128, alpha 256, lr 1e-3.** This was *the* breakthrough.
   A rank-8/32 adapter at lr 2e-4 **could not memorize even 28 trivial strings** (loss plateaued
   ~2.0) and produced salad. rank-128/lr-1e-3 drove loss to <0.01 and produced verbatim-correct text.
5. **Short, single-claim answers; round numbers; no exact arithmetic.** A 2B model can't reliably
   compute `0.55 − 0.58/2.0 = 15.7%` — number-dense answers generate as garbage. Teach the *method*
   in prose with round illustrative numbers. (Exact computation is your application code's job.)
6. **Plain greedy decoding.** With the above, the model emits its own `<|eot_id|>` and stops. No
   repetition-penalty hacks needed (and a naive rep-penalty that divides negative logits will
   *corrupt* the distribution — don't).

---

## Why loss lies (read this before you trust a training curve)

Across this whole effort, **the training loss number was actively misleading** at least four times:

- **Loss 0.13 on garbage.** A slice that was 99% one repeated placeholder string (`"The trade was
  unprofitable. PnL: $0.00 ... needs refinement."`) trained to loss 0.13. It had memorized *one
  string*. Low loss, useless model.
- **Loss 2.33 on the wrong domain.** Judge/orchestrator slices were silently contaminated with a
  cybersecurity CVE corpus (a "train on ALL data sources" config pulled in every other model's data).
  The model converged beautifully — onto CVE reports — for trading prompts.
- **Loss 0.0005 but never stops.** The EOS-masking bug above: EOS was excluded from the loss, so the
  curve looked perfect while the model literally could not terminate.
- **Teacher-forced loss ≠ generation quality.** A model can have low teacher-forced loss and still
  produce salad in free generation if the adapter learned too weakly (rank too low) or the stop
  token was masked.

**The only trustworthy signal is sampled generation.** Always run actual greedy generation on held-out
prompts. We built a tiny "sanity" dataset (28 trivial Q→A pairs) as a canary: if a recipe can't make
*that* generate cleanly, no real data will fix it.

---

## The debugging ladder (what each symptom actually meant)

| Symptom | Wrong guess | Real cause |
|---|---|---|
| Every specialist = word-salad | "1-bit can't fine-tune" | Mix of all the below |
| Coherent output, wrong topic | overfit | **Data contamination** (`data_sources: ALL`) |
| One memorized string, loss ~0.1 | "it learned!" | **Placeholder/templated data** |
| Can't memorize even trivial data, loss stuck ~2 | data / activation-quant | **LoRA rank & lr too low** |
| Correct answer, then repeats forever | quantization "coherence horizon" | **EOS masked out of loss** (`pad==eos`) |
| Garbled numbers in answers | model is broken | **Exact arithmetic is unlearnable** at 2B |
| Salad only when sampling | model is broken | **Buggy repetition penalty** (sign-unaware) |

Note the recurring trap: every plausible "fundamental limitation of 1-bit models" turned out to be a
mundane data or training-harness bug. **1-bit was never the problem.**

---

## Minimal training loop notes (BitNet b1.58 + LoRA, Maxwell)

- Base is served/run with **int8 activation quantization** (the BitNet inference scheme). Train with
  a straight-through estimator (STE) for activation quant so the forward matches deployment but
  gradients still flow. Turning activation-quant *off* during training actually learned *worse* for
  us — match deployment.
- LoRA only on the linear projections (`wqkv`, `wo`, `w13`, `w2`); base frozen. Keep a **fp32 master
  copy of the LoRA weights** — fp16 AdamW updates on the large projections underflow to zero
  otherwise (classic "my `lora_B` is all zeros" bug; fix with a `GradScaler` + fp32 LoRA params).
- On Maxwell, use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. cuBLAS allocates its workspace
  via a direct `cudaMalloc`; PyTorch's caching allocator can reserve all VRAM and starve it, giving a
  spurious `CUBLAS_STATUS_ALLOC_FAILED` on the first backward even with GBs "free".

---

## Reproduce

Scripts (in this repo, `bitnet/scripts/`):
- `gen_risk_slice.py` — example specialist data generator (short single-claim prose, round numbers).
- `eval_sme_host.py` — sampled-generation eval (`--greedy`; this is your real metric).
- `eos_probe.py` — checks whether the model actually predicts `<|eot_id|>` after a complete answer
  (how we caught the masking bug).
- `build_fp16_from_int2.py` — reconstruct the dequantized fp16 training base from the packed int2
  checkpoint (the pack chain is invertible; includes a bit-exact round-trip self-test).

Train one specialist: ~35 question→answer pairs, rank 128 / alpha 256 / lr 1e-3, ~450 steps,
completion-masking + `<|eot_id|>`, `max_len 128`. ~20 minutes on one M40. Then `eval_sme_host.py
--greedy` and read the actual text.

---

## Result

A 2B BitNet b1.58 risk-management specialist, LoRA-tuned on one M40, answering correctly and
terminating on its own under plain greedy:

> **Q:** Where should I place my stop?
> **A:** Place the stop a couple of ATRs beyond entry, so normal volatility won't take you out — only a real adverse move.

> **Q:** Why use quarter-Kelly instead of full Kelly?
> **A:** Full Kelly is too volatile and assumes your edge estimate is exact, so quarter-Kelly keeps most of the growth with far less drawdown.

The same recipe is specialist-agnostic: swap the data, keep the harness.
