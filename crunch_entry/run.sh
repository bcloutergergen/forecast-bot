#!/usr/bin/env bash
# Drives the CrunchDAO entry from a GitHub runner. The API key comes from the
# CRUNCH_API_KEY secret and is never printed.
set -uo pipefail
STEP="${STEP:-check}"
PROJECT="${PROJECT:-@first}"
COMPETITION="datacrunch-2"
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${RUNNER_TEMP:-/tmp}/crunch-ws"

if [ -z "${CRUNCH_API_KEY:-}" ]; then
  echo "RESULT: no CRUNCH_API_KEY secret is saved in this repository yet"
  exit 3
fi

say() { echo; echo "=== $* ==="; }

say "tool"; crunch --version || true
say "projects"; python "$HERE/info.py" "$COMPETITION" || true

setup() {  # $@ = extra flags
  rm -rf "$WORK"
  crunch setup "$COMPETITION" "$PROJECT" "$WORK" --token @api-key "$@"
}

case "$STEP" in
  competitions)
    say "open competitions"; crunch competition list --status OPEN || crunch competition list || true
    for name in ${NAMES:-}; do say "competition $name"; crunch competition show "$name" || true; done
    echo "RESULT: competitions finished"
    ;;
  check)
    say "setup without data"
    setup --no-data --no-model || { echo "RESULT: setup failed"; exit 4; }
    cd "$WORK"
    say "status"; crunch status || true
    say "quota"; crunch quota || true
    say "submissions"; crunch submission list || true
    say "runtimes"; crunch runtime list || true
    say "runs"; crunch run list || true
    say "leaderboard"; crunch leaderboard --all 2>&1 | tail -n 40 || true
    echo "RESULT: check finished"
    ;;
  peek)
    say "setup with data"
    setup --no-model || { echo "RESULT: setup failed"; exit 4; }
    cd "$WORK"; ls -la . data 2>/dev/null
    python "$HERE/peek.py" data
    echo "RESULT: peek finished"
    ;;
  evaluate)
    say "setup with data"
    setup --no-model || { echo "RESULT: setup failed"; exit 4; }
    cd "$WORK"
    python "$HERE/evaluate.py" data "$HERE/main.py"
    echo "RESULT: evaluate finished"
    ;;
  submit)
    say "setup without data"
    setup --no-data --no-model --submission scratch || { echo "RESULT: setup failed"; exit 4; }
    cp "$HERE/main.py" "$HERE/requirements.txt" "$WORK/"
    cd "$WORK"
    say "push"
    crunch push --no-pip-freeze -m "${MESSAGE:-ridge with random features}" || { echo "RESULT: push failed"; exit 5; }
    say "runtimes"; crunch runtime list --submission @last || true
    if [ -n "${RUNTIME:-}" ]; then
      say "run"
      crunch run create --runtime "$RUNTIME" --force-first-train true --train-frequency "${TRAIN_FREQUENCY:-0}" || { echo "RESULT: run not created"; exit 6; }
    fi
    say "runs"; crunch run list || true
    echo "RESULT: submit finished"
    ;;
  status)
    setup --no-data --no-model || { echo "RESULT: setup failed"; exit 4; }
    cd "$WORK"
    say "quota"; crunch quota || true
    say "runs"; crunch run list || true
    if [ -n "${RUN_ID:-}" ]; then
      say "run $RUN_ID"; crunch run show "$RUN_ID" || true
      say "logs"; crunch run logs --tail 150 "$RUN_ID" || true
    fi
    say "leaderboard top"; crunch leaderboard --top 15 || true
    say "leaderboard around"; crunch leaderboard --around 3 || true
    echo "RESULT: status finished"
    ;;
  *)
    echo "unknown step: $STEP"; exit 2 ;;
esac
