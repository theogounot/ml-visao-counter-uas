#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

TEX_MAIN="counter_uas_report"

/usr/bin/pdflatex -interaction=nonstopmode -halt-on-error "${TEX_MAIN}.tex"
/usr/bin/bibtex "${TEX_MAIN}"
/usr/bin/pdflatex -interaction=nonstopmode -halt-on-error "${TEX_MAIN}.tex"
/usr/bin/pdflatex -interaction=nonstopmode -halt-on-error "${TEX_MAIN}.tex"

if grep -nE "LaTeX Warning:.*undefined|There were undefined references|There were multiply-defined labels" "${TEX_MAIN}.log"; then
  echo "ERROR: Undefined or multiply-defined references found in ${TEX_MAIN}.log" >&2
  exit 1
fi

if command -v pdfinfo >/dev/null 2>&1; then
  pdfinfo "${TEX_MAIN}.pdf" | grep -E "Pages|Title|Page size" || true
fi

echo "Build succeeded cleanly: ${SCRIPT_DIR}/${TEX_MAIN}.pdf"
