#!/usr/bin/env bash
# Save everything TRIAL.md asks for into one folder. Run from the lsched-poc folder:
#   bash examples/trial/collect.sh [HOURS]        # HOURS = how far back (default: the whole audit)
set -u
HOME_DIR="${LSCHED_HOME:-$HOME/.lsched}"
PROXY="${PROXY_URL:-http://127.0.0.1:11435}"
OUT="${OUT:-$HOME/lsched-trial/collect-$(date +%m%d-%H%M)}"
SINCE=()
[ "${1:-}" ] && SINCE=(--since "$1")
mkdir -p "$OUT"
L() { python3 -m lsched --home "$HOME_DIR" "$@"; }
{ L report "${SINCE[@]}"; echo; L verify; echo; curl -s "$PROXY/lsched/health"; echo; } > "$OUT/report.txt" 2>&1
L report "${SINCE[@]}" --json > "$OUT/report.json" 2>&1
L audit --last 300 > "$OUT/audit-last300.txt" 2>&1
curl -s "$PROXY/lsched/status" > "$OUT/status.json" 2>&1
echo "saved to $OUT:"; ls -1 "$OUT"
echo "also send the newest runs/*/summary.json from your workday run folder"
