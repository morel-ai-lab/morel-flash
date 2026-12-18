# Changelog

## 2026-12-18 — Documentation and repository layout

- Rewrote README: key-results table, architecture summary, training status,
  repository layout, roadmap, citation.
- Added `docs/` — architecture, results, training, reproduction.
- Added `CONTRIBUTING.md` and this changelog.
- Published the remaining experiment code (`code/scripts/`, `code/research/`)
  that was previously only in the local tree.

## 2026-12-17 — Repository polish

- Added About description, website link, and topics (llm, linear-attention,
  rocm).
- Added badges to README (license, Python, ROCm, website, stars).
- Issue tracker in use: greedy-decoding loop bug acknowledged; CUDA support
  requested and recorded on the roadmap.

## 2026-12-16 — Long-budget NaN solved

- Alpha floor 0.9 (decayaf) eliminated long-budget NaNs: 230- and 360-step
  runs with 0 warnings, 360-step val loss 4.8326.
- Published `RESULTS-20261216.md` with updated results, including negative
  results (class-MoE, chunk256).
- Began MoreL Spore Flash 0.3B pretraining (2 epochs / 4.76B tokens) on
  AMD Radeon Cloud W7900D (ROCm).

## 2026-12-15 — Open source release

- Paper and reproduction code published under MoreL Open License v1.
- Synthetic recall ~93% flat (T16–T128), missing-answer error ~3.6%.
- Real text seq 4096 val 6.4046 vs same-spec Transformer 6.4029 —
  essentially tied, not surpassed.
- Model card published on Hugging Face (no weights, no data).
