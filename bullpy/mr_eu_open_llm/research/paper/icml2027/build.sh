#!/usr/bin/env bash
# Build the ICML 2027 draft: regenerate the figure and tables from locked outputs, then compile.
# Run from anywhere. Needs the study's Python environment (numpy, matplotlib) and a TeX engine:
# tectonic if on PATH or in ~/.local/bin, otherwise latexmk with pdflatex.
# For submission, also build once with pdflatex (for example on Overleaf) and check that every
# font is Type 1, as the ICML style requires.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
PY="${PYTHON:-python}"

cd "$ROOT"
"$PY" research/paper/icml2027/make_icml_figures.py
"$PY" research/paper/icml2027/make_icml_tables.py
"$PY" research/paper/icml2027/make_a10_tables.py

cd "$HERE/latex"
if command -v tectonic >/dev/null 2>&1; then
  tectonic -X compile main.tex
elif [ -x "$HOME/.local/bin/tectonic" ]; then
  "$HOME/.local/bin/tectonic" -X compile main.tex
else
  latexmk -pdf -interaction=nonstopmode main.tex
fi
echo "built $HERE/latex/main.pdf"
