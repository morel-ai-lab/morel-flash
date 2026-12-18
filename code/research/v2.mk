# Defaults keep reproduction outputs separate from the reference runs.
V2_OUT ?= results/local/v2
V2_CONFIG ?= research/study.json
V2_REF ?= results/v2/study
.PHONY: v2-build v2-test v2-smoke v2-prepare v2-run v2-status v2-audit v2-report v2-reproduce v2-paper
v2-build:
	$(BURN) cargo build --release --locked --offline -j 2 --example v2

v2-test:
	$(BURN) RAYON_NUM_THREADS=4 cargo test --release --locked --offline -j 2 --example v2 -- --nocapture --test-threads=1
	$(PY) -m pytest -q research

v2-prepare: v2-build
	$(PY) -m research.runner prepare "$(V2_OUT)" --config "$(V2_CONFIG)"

v2-run: v2-prepare
	$(PY) -m research.runner run "$(V2_OUT)" $(if $(LIMIT),--limit $(LIMIT),)

v2-status:
	$(PY) -m research.runner status "$(V2_OUT)"

v2-smoke: v2-build
	$(PY) -m research.runner prepare "$(V2_OUT)-smoke" --config research/smoke.json
	$(PY) -m research.runner run "$(V2_OUT)-smoke"
	$(PY) -m research.runner audit "$(V2_OUT)-smoke"

v2-audit:
	$(PY) -m research.runner audit "$(V2_REF)"

v2-report:
	$(PY) -m research.report "$(V2_REF)"

v2-reproduce: v2-run
	$(PY) -m research.report "$(V2_OUT)"

.PHONY: v2-compare
v2-compare:
	$(PY) -m research.compare "$(V2_REF)" "$(V2_OUT)"

v2-paper: v2-report
	cd papers/main && latexmk -xelatex -halt-on-error -interaction=nonstopmode binding.tex
