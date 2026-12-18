# Reproduction

This repository contains the paper and the experiment code behind the
results in [results.md](results.md). It does **not** contain model weights
or training data.

## Environment

Python 3 with the pinned dependencies in `code/requirements.txt`
(numpy, scipy, scikit-learn, pandas, matplotlib, pytest, and friends):

```bash
pip install -r code/requirements.txt
```

The verification and analysis scripts are CPU-only. The 0.3B pretraining run
itself uses PyTorch on ROCm (AMD W7900D); that training code is not part of
this release.

## Verify the math

`code/scripts/verify_math.py` checks the delta-rule update identities the
architecture relies on. It takes no arguments:

```bash
python code/scripts/verify_math.py
```

Related tests:

```bash
python -m pytest code/scripts/test_flash_math.py code/scripts/test_report.py
python -m pytest code/research/test_math.py code/research/test_runner.py code/research/test_analysis.py
```

## Experiment harness

`code/scripts/experiment.py` runs the staged experiment pipeline:

```bash
python code/scripts/experiment.py --help
python code/scripts/experiment.py smoke
```

- Positional `action`: one of `smoke`, `pilot`, `full`
- `--out`: output directory (default `results/reproduction`)
- `--freeze`: freeze file path (default `results/freeze.json`)

Start with `smoke` to confirm your environment before longer runs.

## Bake-off runner

`code/research/runner.py` drives the architecture bake-off (same skeleton,
same data order, same step budget, one change at a time):

```bash
python code/research/runner.py --help
```

- Positional `action`: one of `prepare`, `run`, `audit`, `status`
- Positional `directory`: the run directory to operate on
- `--config`: path to a run configuration (see the JSON configs in
  `code/research/`: `smoke.json`, `explore.json`, `study.json`)
- `--limit`: maximum number of new runs in this invocation

Typical flow: `prepare` a run directory from a config, `run` it (use
`--limit` to cap how many new runs start), then `audit` / `status` to
inspect results. `code/research/tasks.py` defines the synthetic tasks,
`code/research/compare.py` and `code/research/report.py` aggregate outcomes,
and `code/research/verify.py` sanity-checks run artifacts.

## What you should expect

- Math verification and unit tests pass on CPU in seconds to minutes.
- Synthetic recall numbers (~93% flat T16–T128) come from the bake-off
  configs in `code/research/`; exact reproduction depends on GPU and library
  versions, so treat small deviations as normal and report large ones as
  issues.
- Real-text losses require the training data, which is not released; those
  numbers are documented in [results.md](results.md) for reference.

## Reporting discrepancies

If your numbers differ materially from [results.md](results.md), please open
an issue with your command, config, hardware, and library versions. Honest
negative results are welcome here — see [../CONTRIBUTING.md](../CONTRIBUTING.md).
