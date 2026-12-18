# Results

All numbers below come from our own bake-off harness: same skeleton, same
data order, same step budget, one change at a time, with a same-spec
Transformer as the number to beat. Negative results are included on purpose.
A dated snapshot is in [../RESULTS-20261216.md](../RESULTS-20261216.md);
the full narrative is in the [paper](../paper/morel-flash.md).

## Synthetic recall

Associative-record recall, 8 seeds, all-correct rate as the number of records
(T) grows:

| Records | All-correct |
| --- | --- |
| T16 | 93.3% |
| T64 | 93.3% |
| T128 | 92.9% |

Recall is essentially flat from 16 to 128 records. Asked about a key that was
never written (**missing-answer**), the model answers wrongly ~2.9–3.6% of
the time. The Transformer was not measured on this synthetic task, so we do
not claim a win there. A field-spacing variant of the record format still
degrades recall; that gap is unsolved.

## Real text

Validation loss vs a same-spec Transformer, same data and budget:

| Sequence length | MoreL Flash | Transformer | Gap |
| --- | --- | --- | --- |
| 2048 | — | — | Flash trails by ~0.09 |
| 4096 | 6.4046 | 6.4029 | +0.0017 — essentially tied |

Longer sequences favor Flash, which is the expected direction for a
fixed-state memory, but **we have not surpassed the Transformer on real
text**. Our pre-registered acceptance rule — real-text loss beats the
Transformer's (lower is better), then the architecture is finished — has
not been met. A seq 8192
Transformer control has not finished, so there is no conclusion at that
length yet.

## Long-budget NaN: solved

Early decay-gated variants produced NaNs as the training budget grew.
Capping the write strength β only delayed the failure. The fix was an
**alpha floor of 0.9** on the decay gate (variant name: decayaf):

- 230 steps: 0 NaN warnings, val loss 5.4489
- 360 steps: 0 NaN warnings, val loss 4.8326
- decayaf at seq 4096, 230 steps: val loss 5.5311, 0 warnings

The matched 230-step Transformer long control reached val 5.3499, so at
equal budget Flash still trails by ~0.10 (5.4489 vs 5.3499); the 360-step
Flash number above is a longer run and is not a win over that control.
What the result establishes is narrower and important: the architecture
now trains stably at long budgets.

## Negative results

Things we tried that did not help, reported so others don't have to:

- **Class-MoE** (4 experts, top-1, 463.8M parameters): no gain.
  230-step val 5.4867 vs 5.4489 for the non-MoE model.
- **Chunk size 256** (vs 128) in the chunkwise delta computation: no speed
  gain, ~18k tokens/s either way on a W7900D.
- **Beta caps** for NaN control: delayed NaN, did not prevent it. Superseded
  by the alpha floor.
- Convolution, output normalization, per-head β, 32 heads, QK-norm, Muon,
  β₂ = 0.98, weight-decay and LR variants: no gain in the bake-off.

## 0.3B pretraining (in progress)

MoreL Spore Flash 0.3B is pretraining on an AMD W7900D (ROCm) — 2 epochs,
4.76B tokens, ~18k tokens/s, ~1.67B tokens (~35%) as of 2026-12-18.
No validation loss has been measured for this run yet (train log only), and
no weights are released. Pre-SFT samples answer simple factual prompts and
stay coherent briefly; arithmetic is still wrong. See
[training.md](training.md).
