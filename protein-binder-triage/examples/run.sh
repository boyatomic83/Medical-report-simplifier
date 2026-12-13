#!/usr/bin/env bash
# Reproduce the bundled example campaign end to end.
# Run from the repo root after `pip install -e ".[viz]"`.
set -euo pipefail

triage make-demo --out examples/demo --n 500 --seed 7 --with-rcsb
triage run --manifest examples/demo/manifest.csv --out examples/report --top 48

echo
echo "Done. See examples/report/report.md and the PNG plots."
