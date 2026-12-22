#!/bin/bash
# Nightly episode run, invoked by launchd at 21:00.
#
# Guards, in order of cheapness:
#   1. already made tomorrow's episode?  -> nothing to do
#   2. on AC power?                      -> defer; on battery macOS suspends the
#      job repeatedly (measured: 85 min wall clock for ~2.5 min of work), so it
#      would not finish even if we let it start
#   3. lid open?                         -> defer; refuse to run a 23-minute GPU
#      job inside a closed backpack
#
# No idle check by design: a single scheduled fire has no retry, so deferring
# because the keyboard is in use would silently cost a whole day's episode.
#
#   --check   run the guards, report, and exit without generating
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
LOG="$ROOT/data/logs/scheduled.log"
mkdir -p "$(dirname "$LOG")"

CHECK_ONLY=0
[[ "${1:-}" == "--check" ]] && CHECK_ONLY=1

say() { echo "$(date '+%Y-%m-%d %H:%M:%S')  $*" | tee -a "$LOG" >&2; }

# --- guard 1: is tomorrow's episode already made? ---
# PPP_EPISODES_DIR exists so the guard tests can run against an empty directory.
# Without it this check short-circuits as soon as a real episode exists, and the
# tests for the power and lid guards below can never reach them.
EP_DATE="$("$PY" -c "import sys;sys.path.insert(0,'$ROOT');from engine.config import episode_date;print(episode_date().isoformat())")"
EP_DIR="${PPP_EPISODES_DIR:-$ROOT/data/episodes}"
if compgen -G "$EP_DIR/${EP_DATE}_*.mp3" > /dev/null; then
  say "skip: episode for $EP_DATE already exists"
  [[ $CHECK_ONLY == 1 ]] && echo "GUARD RESULT: skip (already done)"
  exit 0
fi

# --- guard 2: on AC power? ---
if ! pmset -g batt | head -1 | grep -q "AC Power"; then
  say "defer: on battery — macOS would suspend the run before it finished"
  [[ $CHECK_ONLY == 1 ]] && echo "GUARD RESULT: defer (on battery)"
  exit 0
fi

# --- guard 3: lid open? ---
LID="$(ioreg -r -d 1 -c IOPMrootDomain 2>/dev/null | awk -F'= ' '/AppleClamshellState/{print $2}' | tr -d ' ')"
if [[ "$LID" == "Yes" ]]; then
  say "defer: lid is closed — not running a GPU job in a closed bag"
  [[ $CHECK_ONLY == 1 ]] && echo "GUARD RESULT: defer (lid closed)"
  exit 0
fi

if [[ $CHECK_ONLY == 1 ]]; then
  say "check: all guards pass — a real run would generate $EP_DATE now"
  echo "GUARD RESULT: would run (episode date $EP_DATE)"
  exit 0
fi

# --- generate, then publish only if generation succeeded ---
say "start: generating episode for $EP_DATE"
if caffeinate -s "$PY" "$ROOT/cli/run_episode.py" >>"$LOG" 2>&1; then
  say "generated ok — publishing"
  if "$PY" "$ROOT/cli/publish.py" >>"$LOG" 2>&1; then
    say "published"
  else
    say "ERROR: publish failed (episode exists locally, feed not updated)"
    exit 1
  fi
else
  say "ERROR: generation failed — nothing published, feed left untouched"
  exit 1
fi
