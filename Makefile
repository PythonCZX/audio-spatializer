VENV_BIN := $(abspath .venv/bin)
export PATH := $(VENV_BIN):$(PATH)

.PHONY: qa-gate test test-units fixture

qa-gate:
	$(VENV_BIN)/pytest tests/test_closed_loop.py -v

test:
	$(VENV_BIN)/pytest -v

test-units:
	$(VENV_BIN)/pytest tests/test_dsp_units.py -v

fixture:
	$(VENV_BIN)/python tests/gen_fixture.py --out-dir artifacts_fixture
