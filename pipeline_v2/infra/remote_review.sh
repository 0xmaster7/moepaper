#!/bin/bash
# Extra checks for the paper review (no re-training):
#   1. evasion re-scored on the samples that have overlay + header versions (section not needed)
#   2. eval/review_checks.py: FPR uncertainty, fused-score significance, per-source FPR, retrieval
#      significance, evasion selection bias, equal-start evasion
#   3. tools/verify_perturb.py: static check that the edits leave the loaded program unchanged
# Static only: samples are parsed in memory, never executed.
#
# Started by the watcher on the Mac:
#   python infra/launch_fleet.py experiments --keep --script remote_review.sh --log review.log --marker REVIEW
set -uo pipefail
BUCKET="${1:?usage: remote_review.sh <bucket> [log name]}"
LOGNAME="${2:-review.log}"
cd /opt/moe/repo/pipeline_v2
git pull -q || true
source /opt/moe/venv/bin/activate
export MOE__s3__bucket="$BUCKET"

[ -f data_v2/dataset.npz ] || python tools/s3sync.py down data_v2 v2/dataset/
python tools/s3sync.py down results v2/results/
push() { cp "/var/log/moe-$LOGNAME" "results/$LOGNAME" 2>/dev/null; python tools/s3sync.py up results v2/results/; }
fail() { echo "REVIEW_FAILED at: $1"; push; exit 1; }
( while true; do sleep 600; push; done ) &
SYNC=$!

echo "== 1. evasion without the section edit (none, overlay, header)"
if [ -f results/evasion_nosection.md ]; then echo "already done - skipped"; else
  python eval/evasion_eval.py --kinds none overlay header --tag nosection || fail "evasion_eval nosection"; fi
echo "== 2. review checks"
if [ -f results/review_checks.md ]; then echo "already done - skipped"; else
  python eval/review_checks.py || fail "review_checks"; fi
echo "== 3. static verification of the edits"
python tools/verify_perturb.py || fail "verify_perturb"
kill $SYNC 2>/dev/null
echo REVIEW_DONE
push
