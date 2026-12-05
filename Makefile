PY ?= python

all: data figure check

data:
	$(PY) scripts/build_data.py

figure:
	$(PY) scripts/plot_loss_panels.py
	$(PY) scripts/plot_loss_panels.py --post hide --out figure/loss_over_time_3panel_strict

check:
	$(PY) scripts/check_line.py
	$(PY) scripts/check_agreement.py

# rebuild everything and fail if a committed data or figure file changes
verify: all
	@git rev-parse --is-inside-work-tree >/dev/null 2>&1 || { echo "make verify needs a git clone (it compares with the committed files)"; exit 1; }
	git diff --stat --exit-code -- data figure

.PHONY: all data figure check verify
