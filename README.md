# MoreL Flash

[![License: MOL v1](https://img.shields.io/badge/license-MOL%20v1-blue.svg)](LICENSE) [![Python](https://img.shields.io/github/languages/top/morel-ai-lab/morel-flash?logo=python&logoColor=white)](code/) [![ROCm](https://img.shields.io/badge/ROCm-supported-red.svg?logo=amd&logoColor=white)](https://github.com/topics/rocm) [![Website](https://img.shields.io/badge/website-morel.run-brightgreen.svg)](https://morel.run) [![GitHub stars](https://img.shields.io/github/stars/morel-ai-lab/morel-flash?style=social)](https://github.com/morel-ai-lab/morel-flash/stargazers)

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md)

Open linear-time language model research by MoreL AI / 墨理AI.

**Bind, don't attend.** MoreL Flash replaces full attention in half its layers
with a delta-rule matrix memory: a fixed-size state per head, updated in
constant time per token, with learned decay gating so old information can fade.
No KV cache growth, no quadratic sequence cost — token 10,000 costs what
token 10 costs.

> **Status:** research release. Paper and reproduction code are public;
> no weights or training data are released yet. A 0.3B model
> (MoreL Spore Flash) is currently pretraining — see
> [Training status](#training-status).

## Key results

| Benchmark | MoreL Flash | Same-spec Transformer | Notes |
| --- | --- | --- | --- |
| Synthetic recall, T16 / T64 / T128 (8 seeds) | 93.3% / 93.3% / 92.9% all-correct | not measured on this task | Flat as record count grows |
| Missing-answer error (synthetic) | ~2.9–3.6% | — | Asked about a key nobody wrote |
| Real text, seq 4096 val loss | 6.4046 | 6.4029 | Essentially tied; longer sequences favor Flash |
| Real text, seq 2048 val loss | — | — | Flash trails by ~0.09 |
| Long budget, 360 steps, val loss | 4.8326, 0 NaN warnings | 5.3499 (long control, different budget) | Alpha floor 0.9 fixed long-budget NaN |

We do **not** claim to have surpassed the Transformer on real text. At
seq 4096 we are tied; at seq 2048 we still trail. The acceptance rule we set
before running the bake-off — real-text loss beats the Transformer's
(lower is better), then the architecture is finished — has not been met yet. Full numbers, including
negative results, are in [docs/results.md](docs/results.md).

## Architecture

- **Delta-rule matrix memory** — each head keeps a matrix state and writes the
  *correction* (residual), not the raw value, so overwriting a binding is a
  first-class operation.
- **Decay gating with an alpha floor of 0.9** — learned per-head decay lets old
  content fade; flooring alpha at 0.9 is what made long training budgets
  NaN-free (beta caps only delayed the NaN).
- **Hybrid layout** — half the layers are sliding-window attention (local
  syntax is what windows do well), half are delta-memory layers.
- **Scale of the current model** — 16 heads, d = 1024, 20 layers, ~0.3B
  parameters, SwiGLU + RMSNorm.
- **Complexity** — O(1) state and per-token update in sequence length
  ("linear" is about sequence length; the matrix update itself is O(d²/H)).

Details: [docs/architecture.md](docs/architecture.md).

## Training status

**MoreL Spore Flash 0.3B is pretraining now** on an AMD Radeon Cloud
W7900D (ROCm), at roughly 18k tokens/s:

- Budget: 2 epochs, 4.76B tokens, Chinese + English data
- Progress as of 2026-12-18: ~1.67B tokens (~35%)
- Pretraining is **not finished**; no weights are published
- Early pre-SFT samples answer simple factual prompts (e.g. the capital of
  France) and stay coherent on short topics, but arithmetic is still wrong —
  expected at this stage

Configuration and checkpoint policy: [docs/training.md](docs/training.md).

## Repository layout

```
morel-flash/
├── README.md                  # this file (English)
├── README.ja.md               # Japanese
├── README.zh-CN.md            # Simplified Chinese
├── README.zh-TW.md            # Traditional Chinese
├── LICENSE                    # MoreL Open License v1 (MOL)
├── CHANGELOG.md
├── CONTRIBUTING.md
├── RESULTS-20261216.md        # dated results update (NaN fix)
├── paper/
│   └── morel-flash.md         # technical report
├── docs/
│   ├── architecture.md        # delta2 design in detail
│   ├── results.md             # full results, incl. negative results
│   ├── training.md            # 0.3B training configuration & status
│   └── reproduction.md        # how to run the code here
└── code/
    ├── requirements.txt
    ├── scripts/               # math verification, experiment harness, tests
    └── research/              # bake-off runner, tasks, configs, tests
```

## Quickstart / reproduce

```bash
pip install -r code/requirements.txt
python code/scripts/verify_math.py
(cd code && python -m research.runner --help)
```

Note: the bake-off harness (`code/scripts/experiment.py`,
`code/research/runner.py`) also needs our internal Rust `burn-lab`
binary and corpus files, which are not part of this release yet — the
commands above verify the math and show the runner interface, but a
full bake-off re-run is not yet reproducible from this repo alone.
See [docs/reproduction.md](docs/reproduction.md) for exactly what
runs standalone today.

Step-by-step instructions, expected outputs, and the bake-off runner's
actions (`prepare` / `run` / `audit` / `status`) are documented in
[docs/reproduction.md](docs/reproduction.md).

### Tests

The standalone test suites can be run from a fresh checkout after
installing the requirements above:

```bash
python -m pytest code/scripts/test_flash_math.py code/scripts/test_report.py
(cd code && python -m pytest research/test_math.py research/test_analysis.py research/test_runner.py -k "not test_missing_damaged_and_rehashed and not test_failed_run_is_not_resumed_as_complete")
```

The `research` tests import `research.*`, so they are run from inside
`code/`. The two deselected `test_runner.py` cases exercise `prepare`,
which needs the internal `burn-lab` binary that is not in this repo yet;
see [docs/reproduction.md](docs/reproduction.md) for details.

## Documentation

- [Architecture](docs/architecture.md) — delta-rule memory, decay gating,
  alpha floor, hybrid attention, complexity
- [Results](docs/results.md) — synthetic recall, real-text losses by sequence
  length, the NaN fix, and what did not work
- [Training](docs/training.md) — 0.3B configuration, data, hardware, progress
- [Reproduction](docs/reproduction.md) — environment and commands
- [Paper](paper/morel-flash.md) — also at
  https://morel.run/blog/morel-flash-v1-memory-without-attention
- [Results update 2026-12-16](RESULTS-20261216.md)

## Related projects

- **SporePiece** — byte-level BPE tokenizers (32K / 128K), on Hugging Face
  under [morel-ai](https://huggingface.co/morel-ai)
- **SporeChat** — Chinese–English conversation data, same place
- **MoreLFlow** — our in-progress Rust training/inference framework with
  hand-written ROCm operators (not yet public)
- Model card: https://huggingface.co/morel-ai/morel-flash ·
  ModelScope: https://www.modelscope.cn/models/morelai/morel-flash ·
  Website: https://morel.run

## Roadmap

- [ ] Finish 0.3B pretraining (2 epochs / 4.76B tokens), then SFT
- [ ] Close the remaining real-text gap at seq 2048; re-run the seq 8192
      Transformer control
- [ ] Solve the field-spacing gap in synthetic recall
- [ ] CUDA support (currently ROCm-first) — see issue tracker
- [ ] Release weights once pretraining + SFT pass our own checks

## Citation

```bibtex
@misc{morel-flash-2026,
  title  = {MoreL Flash: Low-Hallucination Linear Memory with Flat Long-Range Recall},
  author = {{MoreL AI}},
  year   = {2026},
  url    = {https://morel.run/blog/morel-flash-v1-memory-without-attention}
}
```

## License

MoreL Open License v1 (MOL) — see [LICENSE](LICENSE).

Questions and collaboration: hello@morel.run · https://morel.run
