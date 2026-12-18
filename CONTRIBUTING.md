# Contributing

MoreL Flash is open research by MoreL AI. Contributions are welcome —
especially from people who like training stability, kernels, and evaluation.
Experiment freely; there is no pressure and no roadmap you have to fit into.

## Ways to contribute

- **Reproduce and report.** Run the code in `code/` (see
  [docs/reproduction.md](docs/reproduction.md)) and tell us what you get,
  including when your numbers disagree with ours.
- **Issues.** Bugs, unclear documentation, and feature requests (e.g. CUDA
  support) all belong in the issue tracker. For bugs, include the command,
  config, hardware, and library versions.
- **Pull requests.** Small, focused changes are easiest to review: a fix, a
  test, a documentation clarification, an experiment arm with results.
- **Research ideas.** Architecture variants are welcome if they come with a
  bake-off-style comparison: same skeleton, same data order, same step
  budget, one change at a time.

## Research honesty principles

These are the rules we hold ourselves to, and we ask contributors to do the
same:

1. **No claim without a control.** "Better" means better than a same-spec
   baseline under the same budget, or it is not claimed.
2. **Negative results are results.** If something does not help, say so with
   numbers. Half of [docs/results.md](docs/results.md) is things that did
   not work.
3. **State the budget.** Step counts, token counts, hardware, and sequence
   length accompany every loss number.
4. **Do not round a tie into a win.** At seq 4096 we are tied with the
   Transformer, and we say tied.

## Practical notes

- Code lives in `code/scripts/` (verification, experiment harness) and
  `code/research/` (bake-off runner, tasks, configs). Please add or update
  tests alongside code changes (`test_*.py` next to the code they cover).
- Documentation lives in `docs/`; the paper is `paper/morel-flash.md`.
  If you change a number in one place, check the others.
- By contributing, you agree your contribution is licensed under the
  MoreL Open License v1 (see [LICENSE](LICENSE)).

## Contact

hello@morel.run · https://morel.run
