# Build the user manual: regenerate the reference tables from the code, then run LaTeX.
# The figures (figures/*.pdf) need run data and are made separately by ../make_figures.py.
PYTHON ?= python

sxforce_manual.pdf: sxforce_manual.tex ../make_tables.py
	$(PYTHON) ../make_tables.py
	latexmk -pdf -interaction=nonstopmode -halt-on-error sxforce_manual.tex

clean:
	latexmk -C sxforce_manual.tex

.PHONY: clean
