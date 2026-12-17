# MoreL Flash

[![License: MOL v1](https://img.shields.io/badge/license-MOL%20v1-blue.svg)](LICENSE) [![Python](https://img.shields.io/github/languages/top/morel-ai-lab/morel-flash?logo=python&logoColor=white)](code/) [![ROCm](https://img.shields.io/badge/ROCm-supported-red.svg?logo=amd&logoColor=white)](https://github.com/topics/rocm) [![Website](https://img.shields.io/badge/website-morel.run-brightgreen.svg)](https://morel.run) [![GitHub stars](https://img.shields.io/github/stars/morel-ai-lab/morel-flash?style=social)](https://github.com/morel-ai-lab/morel-flash/stargazers)

Open linear-time language model research by MoreL AI / 墨理AI.

Delta-rule matrix memory + decay gating + half sliding-window attention.
~93% flat synthetic recall (T16-T128), ~3.6% missing-answer error,
seq4096 real-text parity with Transformer (val 6.4046 vs 6.4029).

- `paper/morel-flash.md` — paper (also at https://morel.run/blog/morel-flash-v1-memory-without-attention)
- `code/` — reproducible experiment scripts (no weights, no data)

## Reproduce
```bash
pip install -r code/requirements.txt
python code/scripts/verify_math.py
python code/research/runner.py --help
```

License: MoreL Open License v1 (MOL), see LICENSE.
