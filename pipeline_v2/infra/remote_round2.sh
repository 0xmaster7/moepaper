#!/bin/bash
# Round 2 on one cloud box: (1) evasion features, (2) SAFE for them, (3) MoE with
# EMBER as a 4th expert (own dropout sweep + variants), (4) saved LightGBM/FFNN
# copies, (5) evasion evaluation, (6) tables. Every step is resumable: on a new box
# (after a spot reclaim) finished work is downloaded from S3 and skipped.
#
# Started by the watcher on the Mac:
#   python infra/launch_fleet.py experiments --keep --script remote_round2.sh --log round2.log --marker ROUND2 ...
# results/ and the log are mirrored to s3://<bucket>/v2/results/ every 10 min.
set -uo pipefail
BUCKET="${1:?usage: remote_round2.sh <bucket> [log name]}"
LOGNAME="${2:-round2.log}"
cd /opt/moe/repo/pipeline_v2
git pull -q || true
source /opt/moe/venv/bin/activate
export MOE__s3__bucket="$BUCKET"
SEEDS=$(python -c "from common.config import load_config; print(' '.join(map(str, load_config()['train']['seeds'])))")

[ -f data_v2/dataset.npz ] || python tools/s3sync.py down data_v2 v2/dataset/
python tools/s3sync.py down results v2/results/
mkdir -p results
push() { cp "/var/log/moe-$LOGNAME" "results/$LOGNAME" 2>/dev/null; python tools/s3sync.py up results v2/results/; }
fail() { echo "ROUND2_FAILED at: $1"; push; exit 1; }
( while true; do sleep 600; push; done ) &
SYNC=$!

# one box at a time (the watcher guarantees it): leases left by a reclaimed box are stale
python tools/round2_helpers.py clear-leases "$BUCKET" v2/leases/E/ v2/leases/F/

# a stage that stopped early (spot interruption notice) leaves work undone: end WITHOUT a
# DONE/FAILED marker, so the box shuts down and the watcher starts a new one that resumes
stop_for_restart() { echo "stage incomplete ($1) - stopping so a new box resumes it"; push; kill $SYNC 2>/dev/null; exit 0; }

echo "== 1. evasion features (radare2, EMBER, MalConv on perturbed files)"
python extract/worker.py --chunks-prefix v2/evasion/chunks/ --out-prefix v2/evasion/features/ --lease-dir E/ \
  || fail "evasion features"
python tools/round2_helpers.py complete "$BUCKET" v2/evasion/chunks/ v2/evasion/features/ \
  || stop_for_restart "evasion features"

echo "== 2. SAFE embeddings for the evasion features"
python -c "import tensorflow" 2>/dev/null || pip install -q tensorflow-cpu==2.15.1
python embed/embed_safe.py --in-prefix v2/evasion/features/ --out-prefix v2/evasion/emb_safe/ --lease-dir F/ \
  || fail "evasion SAFE"
python tools/round2_helpers.py complete "$BUCKET" v2/evasion/features/ v2/evasion/emb_safe/ \
  || stop_for_restart "evasion SAFE"

echo "== 3. MoE with EMBER as a 4th expert: dropout sweep on VAL, then the variants"
python ablations/run_ablations.py --set ember4 --sweep-dropout || fail "ember4 sweep"
BEST=$(python -c "import json; print(json.load(open('results/dropout_sweep_val_ember4.json'))['best'])")
echo "ember4 expert dropout chosen on VAL: $BEST"
MOE__train__expert_dropout="$BEST" python ablations/run_ablations.py --set ember4 --skip-baselines --jobs "${MOE_JOBS:-6}" \
  || fail "ember4 variants"

echo "== 4. LightGBM / FFNN copies with saved weights (for scoring perturbed files)"
for s in $SEEDS; do
  [ -f results/evasion_models/ember_lgbm/seed$s/model.txt ] || \
    python baselines/ember_lgbm.py --seed "$s" --out results/evasion_models || fail "lgbm seed $s"
  [ -f results/evasion_models/sorel_ffnn/seed$s/model.pt ] || \
    python baselines/sorel_ffnn.py --seed "$s" --out results/evasion_models || fail "ffnn seed $s"
done

echo "== 5. evasion evaluation"
python eval/evasion_eval.py || fail "evasion eval"

echo "== 6. tables"
python report/make_tables.py > /dev/null || fail "tables"
kill $SYNC 2>/dev/null
echo ROUND2_DONE
push
