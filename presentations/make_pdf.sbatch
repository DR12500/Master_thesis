#!/bin/bash
#SBATCH --job-name=pres_pdf
#SBATCH --partition=pascal
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=/home/dominik.rittner/Master_thesis/presentations/logs/%x_%j.out
#SBATCH --error=/home/dominik.rittner/Master_thesis/presentations/logs/%x_%j.err
# Markdown -> PDF for a presentation (pandoc + pdflatex). Compute node only, never the login node.
# The node's TeX has no LuaTeX font tools, so pdflatex; non-Latin-1 characters are mapped to LaTeX first.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -e
NAME=${1:-2026-11-25_supervisor-meeting}
SRC=/home/dominik.rittner/Master_thesis/presentations/$NAME.md
W=$(mktemp -d)
sed -e 's/⚠️/(!)/g; s/⚠/(!)/g; s/\xEF\xB8\x8F//g' \
    -e 's/→/$\\rightarrow$/g; s/←/$\\leftarrow$/g; s/ă/\\u{a}/g' "$SRC" > $W/in.md
cd $W
/usr/bin/time -v ~/.local/bin/pandoc in.md -o out.pdf --pdf-engine=pdflatex \
  -V fontsize=10pt -V geometry:margin=2cm -V colorlinks=true
cp out.pdf /home/dominik.rittner/Master_thesis/presentations/$NAME.pdf
echo "done: $(date)"
