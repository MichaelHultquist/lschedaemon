#!/usr/bin/env bash
# Two chat users at once, interactive protection OFF and then ON, unattended (about 35 minutes with the defaults).
#
# Start the lsched daemon first (examples/agents/README.md, step 2), then:
#   nohup bash examples/agents/ab_two_users.sh > ab_two_users.log 2>&1 &
# Nothing prints in the terminal; progress and the final paths are in ab_two_users.log.
#
# For each arm it: sets the protection flag, unloads the Ollama models, runs desk.2users.json (two chat users, the reviewer on
# the 7B), and saves the lschedaemon report and verify output into the run folder straight away, so the report window cannot
# be missed. Settings you can override: DURATION (s, default 900), ARMS ("off on", or just "on"), CONFIG, OUT_BASE,
# LSCHED_HOME, PROXY_URL.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
HOME_DIR="${LSCHED_HOME:-$HOME/.lsched}"
DURATION="${DURATION:-900}"
ARMS="${ARMS:-off on}"
CONFIG="${CONFIG:-$HERE/desk.2users.json}"
PROXY_URL="${PROXY_URL:-http://127.0.0.1:11435}"
OUT_BASE="${OUT_BASE:-$HERE/runs/two-users-$(date +%m%d-%H%M)}"
MODELS=(qwen2.5:14b mistral-nemo llama3.2:1b qwen2.5:7b)
cd "$ROOT" || exit 1

if pgrep -f "desk\.py" > /dev/null; then
  echo "a desk.py is already running (pgrep -af desk.py); stop it first: two copies mix their logs"; exit 1
fi
if ! python3 -m lsched --home "$HOME_DIR" health --url "$PROXY_URL" > /dev/null 2>&1; then
  echo "the lsched daemon is not answering at $PROXY_URL; start it first (examples/agents/README.md, step 2)"; exit 1
fi
SINCE="$(python3 -c "print(round($DURATION / 3600 + 0.2, 2))")"      # report window, hours: this run plus set-up

run_arm() {                                  # $1 = label (off|on)
  local label="$1" out="$OUT_BASE-$1"
  echo "$(date +%T) arm '$label': protect-interactive $label"
  python3 -m lsched --home "$HOME_DIR" tune --proxy-protect-interactive "$label" || { echo "tune failed"; return 1; }
  sleep 5                                     # the daemon applies a tune within a tick
  for m in "${MODELS[@]}"; do ollama stop "$m" > /dev/null 2>&1 || true; done
  sleep 30
  mkdir -p "$out"
  ollama ps > "$out/ollama-ps-before.txt" 2>&1 || true
  echo "$(date +%T)   running desk.py for ${DURATION}s into $out"
  python3 "$HERE/desk.py" "$CONFIG" --base-url "$PROXY_URL" --duration "$DURATION" --out "$out" > "$OUT_BASE-$label.log" 2>&1
  { echo "== report (last $SINCE h) =="; python3 -m lsched --home "$HOME_DIR" report --since "$SINCE"
    echo; echo "== verify =="; python3 -m lsched --home "$HOME_DIR" verify
    echo; echo "== health =="; python3 -m lsched --home "$HOME_DIR" health --url "$PROXY_URL"; } > "$out/report.txt" 2>&1
  echo "$(date +%T)   done: $out/summary.json and $out/report.txt"
}

first=1
for arm in $ARMS; do
  [ "$arm" = "on" ] || [ "$arm" = "off" ] || { echo "ARMS may only contain 'on' and 'off', got '$arm'"; exit 1; }
  [ "$first" = 1 ] || sleep 90                # let the card cool between arms
  first=0
  run_arm "$arm"
done
echo "$(date +%T) finished. Send me:"
for arm in $ARMS; do echo "  $OUT_BASE-$arm/summary.json  $OUT_BASE-$arm/report.txt"; done
