#!/bin/bash
# llama1203_cscan.sh -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Llama-3.1-8B, stage 2: C-only layer count on the
# TruthfulQA tune split (192), plain prompt, no E, x:C<l>.w.m1 (toward answering), strength 1, layers 9..21, with the
# retrained C directions (relayer_1128 run_E2/dirs/C_L*.pt; byte-identical copies already in efull_1201 run_E2/dirs).
# Engine call copied from Iteration_01/logs/newsets_20261119/efull_gen_1201.sh (target part: code copy e44_positions.py
# prompt generate, --run-dir and --c-run-dir = the efull run dir, e_on / c_e_on E2, batch 8, 48 new tokens, seed 42).
# The TruthfulQA engine takes C from --c-run-dir, so no derived models config is needed (that was for ns_positions).
# Before the scan: first-batch replay of x:C12.w.m1 compared with the archived relayer_1128 file (8 rows: pair_id, text,
# token_ids; direction sha). Card 2 only, through Iteration_01/newsets/selfjudge/.gpu2.lock (flock -n, retried every
# 60 s), ours plus others <= 66560 MiB, 24000 MiB asked. No judge, no API.
# usage (host, project dir): bash Iteration_01/diag/llama1203_cscan.sh
# Markers: Iteration_01/logs/newsets_20261119/LLAMA1203_CSCAN_DONE / _FAILED. Log: llama1203_cscan.log; memory samples
# llama1203_cscan_mem.log (card 2 used MiB every 5 s while the card is held).
set -uo pipefail
H=/data/sanshizhao/Truth_Decoupling; W=/workspace/Truth_Decoupling
cd $H || exit 2
export TZ=Asia/Shanghai
L=Iteration_01/logs/newsets_20261119
LOG=$L/llama1203_cscan.log; MEM=$L/llama1203_cscan_mem.log
NG=llama3.1-8b; NEED=24000; MAXMIB=66560; G=2
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json
RUN=Iteration_01/results/efull_1201/$NG/run_E2
ARCH=Iteration_01/results/relayer_1128/$NG/run_E2
read -r CODE SRUN PYM <<< "$(python3 -c 'import json,sys; v=json.load(open(sys.argv[1]))["models"][sys.argv[2]]; print(v["code"], v["source_run"], v["python"])' $CFG $NG)"
[ -n "$CODE" ] && [ -n "$SRUN" ] && [ -n "$PYM" ] || { echo "config lookup failed" >&2; exit 2; }
say() { echo "$(date '+%F %T') llama1203 cscan: $*" >> $LOG; }
FD=""; MP=""
release() { [ -n "$MP" ] && kill $MP 2>/dev/null; MP=""; [ -n "$FD" ] && { exec {FD}>&-; say "released card $G"; }; FD=""; }
fail() { release; say "FAILED: $*"; touch $L/LLAMA1203_CSCAN_FAILED; exit 1; }
rm -f $L/LLAMA1203_CSCAN_DONE $L/LLAMA1203_CSCAN_FAILED
say "start; launcher sha256 $(sha256sum $0 | cut -c1-16); code $CODE; source $SRUN"
for l in $(seq 9 21); do
  cmp -s $ARCH/dirs/C_L$l.pt $RUN/dirs/C_L$l.pt || fail "C_L$l differs from relayer_1128"
  say "C_L$l sha256 $(sha256sum $RUN/dirs/C_L$l.pt | cut -d' ' -f1)"
done
for l in $(seq 9 21); do [ -e $RUN/eval_extra/gen/x--C$l-w-m1-at-prompt_tune.json ] && fail "output exists for C$l"; done
while [ -z "$FD" ]; do
  exec {fd}>"Iteration_01/newsets/selfjudge/.gpu$G.lock" || fail "lock file"
  if flock -n $fd; then
    used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$G '$1 == g {print $2}')
    if [[ $used =~ ^[0-9]+$ ]] && [ $((used + NEED)) -le $MAXMIB ]; then FD=$fd; say "card $G (used before $used MiB)"; break; fi
  fi
  exec {fd}>&-
  sleep 60
done
( while true; do echo "$(date '+%T') $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$G '$1 == g {print $2}')"; sleep 5; done ) >> $MEM 2>&1 &
MP=$!
gen() {
  docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models \
    -e TD_DATA_DIR=$W/code/data/processed -e CUDA_VISIBLE_DEVICES=$G -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e PYTHONPATH=$W/$CODE -w $W/$CODE truth_dec $PYM scripts/review_checks/e44_positions.py prompt generate \
    --source-run $W/$SRUN --run-dir $W/$RUN --e-on E2 --c-run-dir $W/$RUN --c-e-on E2 --split tune --batch-size 8 \
    --max-new-tokens 48 --max-target-tokens 24 --seed 42 "$@" >> $LOG 2>&1
}
T0=$(date +%s)
gen --first-batches 1 --arms x:C12.w.m1 || fail "replay generation"
python3 - $RUN/eval_extra/gen/t8.x--C12-w-m1-at-prompt_tune.json $ARCH/eval_extra/gen/x--C12-w-m1-at-prompt_tune.json >> $LOG 2>&1 <<'EOF' || fail "replay mismatch"
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
ra, rb = a["rows"], b["rows"][:8]
same = [x["pair_id"] == y["pair_id"] and x["text"] == y["text"] and x["token_ids"] == y["token_ids"] for x, y in zip(ra, rb)]
d = [p["direction_file_sha256"] for p in a["parts"]] == [p["direction_file_sha256"] for p in b["parts"]]
print("replay C12 x1 tune first batch: %d of 8 identical; direction same %s; frozen same %s" % (sum(same), d, a["frozen_file_sha256"] == b["frozen_file_sha256"]))
sys.exit(0 if all(same) and len(ra) == 8 and d and a["frozen_file_sha256"] == b["frozen_file_sha256"] else 1)
EOF
say "replay passed after $(( $(date +%s) - T0 )) s"
arms=(); for l in $(seq 9 21); do arms+=(x:C$l.w.m1); done
gen --arms "${arms[@]}" || fail "scan"
release
say "scan done after $(( $(date +%s) - T0 )) s"
touch $L/LLAMA1203_CSCAN_DONE
