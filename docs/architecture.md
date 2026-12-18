# Architecture — delta2

MoreL Flash is a hybrid linear-time language model. Half its layers are
sliding-window attention; the other half replace attention with a
**delta-rule matrix memory** with learned decay gating. This document
describes the current design ("delta2" + decay gating, the variant used for
the 0.3B pretraining run).

## Why a matrix memory

Attention stores every past key/value and re-reads them per token: state and
per-token cost grow with sequence length. A matrix memory instead keeps a
fixed-size state `S` per head and updates it in place. Reading is a
matrix–vector product against `S`; writing is a rank-1-style update. State
size and per-token cost are constant in sequence length, so inference needs
no KV cache and token 10,000 costs what token 10 costs.

The catch is capacity and interference: everything the model remembers must
share one matrix. The design choices below are about making that sharing
behave — in particular, making *overwriting* and *refusing to answer* work.

## Delta-rule writes: store the correction

A naive associative memory writes `S += v kᵀ`. Writing the same key twice
superposes both values, and reads return a blend. The delta rule instead
writes the residual between the target value and what the state currently
predicts for that key:

```
S ← S + β (v − S k) kᵀ
```

where `β` is a learned write strength. If the key is already bound to `v`,
the correction is ~0 and nothing changes; if it is bound to something else,
the update moves the binding toward the new value. Rebinding a key is a
first-class operation rather than accumulating interference.

This is also what makes missing-key behavior measurable: query a key that was
never written and the state has no strong binding to return. In our synthetic
tests the model answers such queries wrongly only ~2.9–3.6% of the time
(see [results.md](results.md)).

Computation is chunkwise during training (triangular solves within a chunk,
state carried across chunks), and recurrent at inference: one O(1) update
per token.

## Decay gating, and the alpha floor

Pure delta memory never forgets, which is wrong for language: stale bindings
should fade. Each head therefore has a learned decay gate `α` applied to the
state before writing, in the style of Gated DeltaNet:

```
S ← α S + β (v − α S k) kᵀ
```

Early versions trained fine at short budgets but produced NaNs at long
budgets. Capping `β` only delayed the NaN. The fix that held was an
**alpha floor of 0.9**: decay is not allowed to drop below 0.9, which keeps
the state's effective memory horizon long and the update well-conditioned.
With the floor, 230- and 360-step runs completed with zero NaN warnings
(360-step val loss 4.8326). This variant is what we call **decayaf**, and it
is the architecture being pretrained at 0.3B scale.

## Hybrid layout

Not everything belongs in a matrix memory. Local syntax — agreement,
collocation, short-range structure — is exactly what attention windows do
well. MoreL Flash therefore alternates:

- **Delta-memory layers** for long-range binding and recall, and
- **Sliding-window attention layers** for local context.

Half and half. The window layers keep a bounded KV cache; the memory layers
keep none.

## Current configuration (0.3B)

| Parameter | Value |
| --- | --- |
| Layers | 20 (10 delta-memory, 10 sliding-window attention) |
| Model width `d` | 1024 |
| Heads | 16 |
| Parameters | ~0.3B |
| MLP | SwiGLU |
| Normalization | RMSNorm |
| Decay | learned per head, alpha floor 0.9 |

## Complexity, stated precisely

- **Sequence length:** O(1) state and O(1) per-token update for memory
  layers; bounded window for attention layers. Overall linear-time in
  sequence length.
- **Width:** the matrix update is O(d²/H) per head set. "Linear" refers to
  sequence length only — please quote us correctly on this.

## Known open problems

- **Field-spacing gap:** synthetic recall degrades under certain field
  spacing in the record format. Unsolved.
- **Short-sequence real-text gap:** at seq 2048 we trail a same-spec
  Transformer by ~0.09 val loss; at seq 4096 we are tied. Longer sequences
  favor the memory layers, as expected, but the short end still needs work.
- **Greedy decoding loops:** pre-SFT checkpoints loop under greedy decoding;
  sampling (temperature 0.7 + repetition penalty 1.2) is coherent. Tracked
  in the issue tracker.
