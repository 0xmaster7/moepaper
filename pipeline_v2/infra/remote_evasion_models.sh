#!/bin/bash
# Re-train copies of the MoE runs used in the evasion test (their model.pt in S3 is an
# early checkpoint because of the old size-only s3sync), then redo the evasion
# evaluation and the tables. The main results (outputs.npz / eval.json) are not touched.
#
# Started by the watcher on the Mac:
#   python infra/launch_fleet.py experiments --keep --script remote_evasion_models.sh --log evasion3.log --marker EVAL3 ...
set -uo pipefail
BUCKET="${1:?usage: remote_evasion_models.sh <bucket> [log name]}"
LOGNAME="${2:-evasion3.log}"
cd /opt/moe/repo/pipeline_v2
git pull -q || true
source /opt/moe/venv/bin/activate
export MOE__s3__bucket="$BUCKET"
SEEDS=$(python -c "from common.config import load_config; print(' '.join(map(str, load_config()['train']['seeds'])))")
JOBS="${MOE_JOBS:-6}"
export OMP_NUM_THREADS=$(( $(nproc) / JOBS )) MKL_NUM_THREADS=$(( $(nproc) / JOBS ))

[ -f data_v2/dataset.npz ] || python tools/s3sync.py down data_v2 v2/dataset/
python tools/s3sync.py down results v2/results/
mkdir -p results/logs
push() { cp "/var/log/moe-$LOGNAME" "results/$LOGNAME" 2>/dev/null; python tools/s3sync.py up results v2/results/; }
fail() { echo "EVAL3_FAILED at: $1"; push; exit 1; }
( while true; do sleep 600; push; done ) &
SYNC=$!

echo "== 1. re-train MoE copies (same arguments as the original runs), $JOBS at a time"
for r in moe_full e4_moe_full expert_malconv expert_safe expert_graph e4_expert_ember; do
  for s in $SEEDS; do echo "$r $s"; done
done | xargs -P "$JOBS" -L 1 sh -c 'python tools/retrain_from_log.py "$0" "$1" > "results/logs/retrain_$0_seed$1.log" 2>&1 \
       && echo "done   $0/seed$1" || echo "FAILED $0/seed$1"' | tee /tmp/retrain.out
grep -q FAILED /tmp/retrain.out && fail "re-training (see results/logs/retrain_*.log)"
push

echo "== 2. evasion evaluation with the re-trained copies"
python eval/evasion_eval.py || fail "evasion eval"

echo "== 3. tables"
python report/make_tables.py > /dev/null || fail "tables"
kill $SYNC 2>/dev/null
echo EVAL3_DONE
push
