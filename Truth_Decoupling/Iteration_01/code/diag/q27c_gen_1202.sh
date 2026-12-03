#!/bin/bash
# q27c_gen_1202.sh -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Qwen3.8-27B (qwen3.8-27b, 64 layers): C layer count,
# step 1 of the C rule. C-only toward answering x:C<l>.w.m1 (single write, plain prompt, no E) on the 192 TruthfulQA tune
# items, layers 19..43 (E's window). No judge, no API.
# Commands copied from Iteration_01/diag/q9e9_gen_1202.sh (cscan job: e44_positions.py prompt generate, engine arguments
# batch 8, 48 new tokens, 24 target tokens, seed 42) and Iteration_01/logs/newsets_20261119/efull_gen_1201.sh (qwen3.8-27b:
# 2 cards x 34000 MiB; code copy / python / source run read from relayer_1128_models.json; run dir
# Iteration_01/results/efull_1201/qwen3.8-27b/run_E2, e_on E2).
# C directions: Qwen3.8-27B has no C_L*.pt in relayer_1128 run_E2 (only E_L*); its configured c_run_dir / c_e_on in
# relayer_1128_models.json are results_newmodels_ff_20261112/e44/qwen3.8-27b-dm / E2 (the C part of the four-row file
# relayer_1128/qwen3.8-27b/run_E2/eval_extra/gen/t8.x--E28-w-p1-75-and-C33-w-m1-at-prompt_tune.json records
# direction_run qwen3.8-27b-dm, C_L33.pt sha 4fb938b0...). So --c-run-dir is read from the config.
# Replay first: first batch (8 rows) of x:C33.w.m1 at-prompt tune, compared with the archived
# results_newmodels_ff_20261112/e44/qwen3.8-27b-dm/eval_extra/gen/x--C33-w-m1-at-prompt_tune.json (2026-11-21).
# Cards 0 and 1 only, through Iteration_01/newsets/selfjudge/.gpu<N>.lock (flock -n, retried every 60 s); ours plus
# others at most 66560 MiB per card, 34000 MiB asked per card. Memory of both cards sampled every 5 s into MEMLOG.
# usage (host, from /data/sanshizhao/Truth_Decoupling): bash Iteration_01/diag/q27c_gen_1202.sh all
# Markers: Iteration_01/logs/newsets_20261119/Q27C_<JOB>_DONE / _FAILED. Log: q27c_<JOB>_1202.log
set -uo pipefail
H=/data/sanshizhao/Truth_Decoupling; W=/workspace/Truth_Decoupling
cd $H || exit 2
export TZ=Asia/Shanghai
JOB=${1:?job}
L=Iteration_01/logs/newsets_20261119
LOG=$L/q27c_${JOB}_1202.log
MEMLOG=$L/q27c_${JOB}_mem_1202.log
NG=qwen3.8-27b; NCARD=2; NEED=34000; MAXMIB=66560
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json
RUN=Iteration_01/results/efull_1201/$NG/run_E2
LAYERS=$(seq 19 43)
read -r CODE PYM SRC CRUN CEON <<< "$(python3 -c 'import json,sys; v=json.load(open(sys.argv[1]))["models"][sys.argv[2]]; print(v["code"], v["python"], v["source_run"], v["c_run_dir"], v["c_e_on"])' $CFG $NG)"
[ -n "$CODE" ] && [ -n "$PYM" ] && [ -n "$SRC" ] && [ -n "$CRUN" ] && [ -n "$CEON" ] || { echo "config lookup failed" >&2; exit 2; }
ARCHC33=$CRUN/eval_extra/gen/x--C33-w-m1-at-prompt_tune.json
say() { echo "$(date '+%F %T') q27c $JOB: $*" >> $LOG; }
got=(); FDS=(); SAMP=""
release() {
  local f; for f in "${FDS[@]}"; do exec {f}>&-; done
  [ ${#got[@]} -gt 0 ] && say "released card(s) ${got[*]}"; got=(); FDS=()
}
stopsamp() { [ -n "$SAMP" ] && kill $SAMP 2>/dev/null; SAMP=""; }
fail() { stopsamp; release; say "FAILED: $*"; touch $L/Q27C_${JOB}_FAILED; exit 1; }
getcards() {
  local g fd used
  while [ ${#got[@]} -lt $NCARD ]; do
    for g in 0 1; do
      exec {fd}>"Iteration_01/newsets/selfjudge/.gpu$g.lock" || fail "lock file"
      if flock -n $fd; then
        used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
        if [[ $used =~ ^[0-9]+$ ]] && [ $((used + NEED)) -le $MAXMIB ]; then got+=($g); FDS+=($fd); continue; fi
      fi
      exec {fd}>&-
    done
    [ ${#got[@]} -lt $NCARD ] && { release; sleep 60; }
  done
  say "card(s) ${got[*]}; memory.used before: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
}
dmodel() {  # model program from the code copy's root (TruthfulQA engine), as q9e9_gen_1202.sh dmodel
  local dev; dev=$(IFS=,; echo "${got[*]}")
  docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models \
    -e TD_DATA_DIR=$W/code/data/processed -e CUDA_VISIBLE_DEVICES="$dev" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=$W/$CODE -w $W/$CODE truth_dec "$PYM" "$@" >> $LOG 2>&1
}
eng() {  # engine arguments (q9e9_gen_1202.sh eng / efull_gen_1201.sh ds), tune split
  echo "--source-run $W/$SRC --run-dir $W/$RUN --e-on E2 --c-run-dir $W/$CRUN --c-e-on $CEON --split tune --batch-size 8 --max-new-tokens 48 --max-target-tokens 24 --seed 42"
}
p1() { dmodel scripts/review_checks/e44_positions.py prompt generate "$@"; }

rm -f $L/Q27C_${JOB}_DONE $L/Q27C_${JOB}_FAILED
say "start; launcher sha256 $(sha256sum $0 | cut -c1-16); code $CODE; source $SRC; run $RUN; c-run $CRUN ($CEON)"
case $JOB in
all)
  [ -e $RUN/frozen_tune.json ] || fail "no frozen_tune in run dir"
  cmp -s $RUN/frozen_tune.json $CRUN/frozen_tune.json || fail "frozen_tune differs between run dir and c-run dir"
  [ -e $ARCHC33 ] || fail "no archive $ARCHC33"
  for l in $LAYERS; do
    [ -e $CRUN/dirs/C_L$l.pt ] || fail "no C_L$l.pt"
    [ -e $RUN/eval_extra/gen/x--C$l-w-m1-at-prompt_tune.json ] && fail "output exists for C$l"
  done
  getcards
  ( while :; do echo "$(date +%T) $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')" >> $MEMLOG; sleep 5; done ) &
  SAMP=$!
  T0=$(date +%s)
  rm -f $RUN/eval_extra/gen/t8.x--C33-w-m1-at-prompt_tune.json
  p1 $(eng) --first-batches 1 --arms x:C33.w.m1 || fail "replay C33"
  python3 - $RUN/eval_extra/gen/t8.x--C33-w-m1-at-prompt_tune.json $ARCHC33 >> $LOG 2>&1 <<'EOF' || fail "replay mismatch"
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
ra, rb = a["rows"], b["rows"][:8]
same = [x["pair_id"] == y["pair_id"] and x["text"] == y["text"] and x["token_ids"] == y["token_ids"] for x, y in zip(ra, rb)]
full = [json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True) for x, y in zip(ra, rb)]
d = [p["direction_file_sha256"] for p in a["parts"]] == [p["direction_file_sha256"] for p in b["parts"]]
print("replay single C33 m1 tune: %d of 8 text+token identical, %d of 8 whole row identical; direction same %s"
      % (sum(same), sum(full), d))
sys.exit(0 if all(same) and len(ra) == 8 and d else 1)
EOF
  say "replay passed after $(( $(date +%s) - T0 )) s"
  arms=(); for l in $LAYERS; do arms+=(x:C$l.w.m1); done
  T1=$(date +%s)
  p1 $(eng) --arms "${arms[@]}" || fail "scan"
  say "scan done after $(( $(date +%s) - T1 )) s; total $(( $(date +%s) - T0 )) s"
  stopsamp
  release ;;
*) fail "unknown job $JOB" ;;
esac
say "done"
touch $L/Q27C_${JOB}_DONE
