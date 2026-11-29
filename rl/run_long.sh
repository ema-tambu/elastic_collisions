#!/bin/bash
# One league learner in the background (survives logout). Usage:
#   ./run_long.sh <league-dir> <name> <peers> [extra train.py args]
#   ./run_long.sh runs/league-v2 A B --seed 1 ...
# Logs: <league-dir>/<name>/train.log    Stop: kill $(cat <league-dir>/<name>/pid)
set -e
cd "$(dirname "$0")"
LEAGUE=${1:?league dir}; NAME=${2:?learner name}; PEERS=${3?peers (comma-separated, may be "")}; shift 3
PY=${PYTHON:-python3}
mkdir -p "$LEAGUE/$NAME"
nohup "$PY" train.py --league "$LEAGUE" --name "$NAME" --peers "$PEERS" "$@" > "$LEAGUE/$NAME/train.log" 2>&1 &
echo $! > "$LEAGUE/$NAME/pid"
echo "started $NAME (pid $(cat $LEAGUE/$NAME/pid)); log: $LEAGUE/$NAME/train.log"
