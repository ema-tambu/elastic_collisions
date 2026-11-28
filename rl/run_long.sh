#!/bin/bash
# Long self-play run in the background (survives logout). Usage:
#   ./run_long.sh <run-name> [extra train.py args]
# Logs: runs/<run-name>/train.log    Stop: kill $(cat runs/<run-name>/pid)
set -e
cd "$(dirname "$0")"
NAME=${1:?run name}; shift
PY=${PYTHON:-python3}
mkdir -p "runs/$NAME"
nohup "$PY" train.py --run "runs/$NAME" "$@" > "runs/$NAME/train.log" 2>&1 &
echo $! > "runs/$NAME/pid"
echo "started $NAME (pid $(cat runs/$NAME/pid)); log: runs/$NAME/train.log"
