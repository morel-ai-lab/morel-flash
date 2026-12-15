# MoreL Flash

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
