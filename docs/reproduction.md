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
(cd code && python -m pytest research/test_math.py research/test_analysis.py)
```

## Experiment harness

`code/scripts/experiment.py` is the staged experiment pipeline used
internally:

```bash
python code/scripts/experiment.py --help
```

Running an actual stage (`smoke` / `pilot` / `full`) additionally
requires our internal Rust `burn-lab` binary, `docs/protocol.md`, and
`data/tiny.txt`, none of which are part of this release yet, so the
stages do not run from a fresh clone today.

- Positional `action`: one of `smoke`, `pilot`, `full`
- `--out`: output directory (default `results/reproduction`)
- `--freeze`: freeze file path (default `results/freeze.json`)


## Bake-off runner

`code/research/runner.py` drives the architecture bake-off (same skeleton,
same data order, same step budget, one change at a time):

```bash
(cd code && python -m research.runner --help)
```

It must be run as a module from inside `code/` (it uses relative
imports); `python code/research/runner.py` will not work. Actually
preparing or running a bake-off additionally requires the internal
`burn-lab` Rust binary/sources, `docs/v2-protocol.md`, and
`code/data/tiny.txt`, which are not in this release yet — so today
this shows the interface, but a full re-run is not yet reproducible
from this repo alone. The two `test_runner.py` cases that exercise
`prepare` fail for the same reason and are excluded above.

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

- Math verification and the standalone unit tests above pass on CPU
  in seconds (36 tests in `code/scripts/`, 28 in `code/research/`
  excluding the two `prepare` cases noted above).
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
