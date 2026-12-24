#!/usr/bin/env bash
# Builds the diagrams of docs/DESIGN.md and of the paper: <name>.tex -> <name>.pdf (+ <name>.png).
#
#   docs/diagrams/build.sh                 # all diagrams
#   docs/diagrams/build.sh antivirus       # one
#   TEX=/path/to/tectonic docs/diagrams/build.sh
#
# Needs a TeX engine with TikZ: tectonic (https://tectonic-typesetting.github.io; one binary,
# fetches packages on demand) or pdflatex (TeX Live / MacTeX). PNGs (for Markdown) are rendered
# with pdftoppm (poppler) if present, else with qlmanage on macOS. The PDFs and PNGs are
# committed, so building is only needed after editing a .tex file.
set -euo pipefail
cd "$(dirname "$0")"

TEX="${TEX:-$(command -v tectonic || command -v pdflatex || true)}"
[ -n "$TEX" ] || { echo "error: no tectonic or pdflatex found; set TEX=/path/to/engine" >&2; exit 1; }

names=("$@")
[ $# -eq 0 ] && names=(voa_flowchart gpu_layout gpu_replication antivirus architecture)

for name in "${names[@]}"; do
  echo "== $name"
  case "$(basename "$TEX")" in
    tectonic) "$TEX" -X compile "$name.tex" >/dev/null ;;
    *)        "$TEX" -interaction=nonstopmode -halt-on-error "$name.tex" >/dev/null
              rm -f "$name.aux" "$name.log" ;;
  esac
  if command -v pdftoppm >/dev/null; then
    pdftoppm -png -r 200 -singlefile "$name.pdf" "$name"
  elif command -v qlmanage >/dev/null; then
    qlmanage -t -s 1600 -o . "$name.pdf" >/dev/null 2>&1 && mv "$name.pdf.png" "$name.png"
  else
    echo "   (no PDF rasteriser found: PNG not updated)"
  fi
done
