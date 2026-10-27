#!/bin/bash
# Build latex/system_proposal.tex and .pdf from system_proposal.md
set -e
cd "$(dirname "$0")"
pandoc system_proposal.md -f markdown+tex_math_dollars-implicit_figures -t latex --standalone \
  --shift-heading-level-by=-1 --toc -V toc-depth=1 --columns=60 \
  --lua-filter=latex/filter.lua --include-in-header=latex/preamble.tex \
  -V documentclass=article -V classoption=11pt -V papersize=a4 -V geometry:margin=2.3cm \
  -V fontenc=T1,T5 -V colorlinks=true -V linkcolor=accentdark -V urlcolor=accentdark -V toccolor=ink \
  -o latex/system_proposal.tex
cd latex && latexmk -pdf -interaction=nonstopmode -halt-on-error system_proposal.tex > build.log 2>&1
