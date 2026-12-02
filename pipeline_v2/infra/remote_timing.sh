#!/bin/bash
# Per-stage cost per file for the paper's cost table (Table 11, ESWA version).
# Static only: files are streamed from S3, parsed and disassembled in memory, never executed.
#
# Started by the watcher on the Mac:
#   python infra/launch_fleet.py experiments --keep --script remote_timing.sh --log timing.log --marker TIMING
set -uo pipefail
BUCKET="${1:?usage: remote_timing.sh <bucket> [log name]}"
LOGNAME="${2:-timing.log}"
N="${MOE_TIMING_N:-200}"
cd /opt/moe/repo/pipeline_v2
git pull -q || true
source /opt/moe/venv/bin/activate
export MOE__s3__bucket="$BUCKET"
mkdir -p results
push() { cp "/var/log/moe-$LOGNAME" "results/$LOGNAME" 2>/dev/null; python tools/s3sync.py up results v2/results/; }
( while true; do sleep 600; push; done ) &
SYNC=$!

echo "== installing TensorFlow for the SAFE stage"
SAFE_FLAG=""
pip install -q tensorflow-cpu==2.15.1 || { echo "TensorFlow install failed - timing without SAFE"; SAFE_FLAG="--no-safe"; }

echo "== timing $N test files, one at a time, single thread"
if python tools/time_stages.py --n "$N" --out results/timing.md $SAFE_FLAG; then
  echo TIMING_DONE
else
  echo TIMING_FAILED
fi
kill $SYNC 2>/dev/null
push
