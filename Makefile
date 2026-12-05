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
	git diff --stat --exit-code -- data figure

.PHONY: all data figure check verify
