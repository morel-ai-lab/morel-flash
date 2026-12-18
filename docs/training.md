# Training — MoreL Spore Flash 0.3B

Status as of 2026-12-18: **pretraining in progress.** Nothing here is a
finished model, and no weights are published.

## Configuration

| Item | Value |
| --- | --- |
| Model | MoreL Spore Flash 0.3B (delta2 + decay gating, alpha floor 0.9) |
| Layers / width / heads | 20 / d = 1024 / 16 |
| Sequence length | 2048 |
| Token budget | 2 epochs, 4.76B tokens |
| Data | Chinese + English text (~2.38B tokens per epoch) |
| Hardware | AMD Radeon Cloud W7900D 48GB (ROCm) |
| Throughput | ~18k tokens/s |
| Progress (2026-12-18) | ~1.67B / 4.76B tokens (~35%) |

The token budget was set deliberately: 2.38B tokens for a 0.3B model is a
tokens-per-parameter ratio of ~7.9, which underfits; two epochs (4.76B) with
a cosine schedule over the full budget was the better use of scarce GPU time.
A third epoch is not planned — SFT comes next.

## Checkpoints and weights

- Checkpoints are saved during the run and backed up off the training host
  at regular intervals, with SHA256 verification.
- **No checkpoint or weights are released in this repository** (or anywhere)
  at this stage. The model card on Hugging Face
  (https://huggingface.co/morel-ai/morel-flash) is a research card without
  weights or data.
- Weights will be considered for release after pretraining and SFT pass our
  own evaluation checks.

## What early samples look like

Pre-SFT generation from intermediate checkpoints (sampling, temperature 0.7,
repetition penalty 1.2):

- Simple factual prompts are answered correctly (e.g. capital of France →
  "Paris").
- Short topical continuations stay coherent, then drift.
- Arithmetic is still wrong.
- Greedy decoding loops indefinitely (known issue, tracked in the repo).

This is the expected profile partway through pretraining: language and
format first, reliable answering after SFT.

## Compute notes

Training runs on free/credit GPU time (AMD Radeon Cloud). That constraint
shapes the schedule: runs are checkpointed so they can resume across
instances, and the architecture work in this repo exists partly to make
every GPU hour count. If you can sponsor GPU hours for open linear-time
model research, contact hello@morel.run — compute credits only, and sponsors
are credited on https://morel.run.
