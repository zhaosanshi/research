#!/bin/bash
# q27c_full_1202.sh -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Qwen3.8-27B C step 4-5 (coordinator 06:0x):
#   1. wait for the C34 capability run (marker Q27C_S2_ccap_c34_DONE: MMLU 1,000 + GSM8K first 304 at 0.25/0.5/1/2);
#   2. q27c_table_1202.py 34 -> table + "CHOSEN <s>" (strengths passing TriviaQA net >= 72, MMLU 1,000 lose <= 10,
#      GSM8K 304 lose <= 3; highest method tune net lower bound, ties smaller); none / pending -> stop;
#   3. C-only full check MMLU 7,021 (selection half ids, arms x + x:C34.w.m<s>) -> q27c_fullcheck_1202.py mmlu; a failed
#      line stops the chain;
#   4. C-only full check GSM8K 1,319 at 1,024 new tokens (arm neutral:C34.w.m<s>) -> q27c_fullcheck_1202.py gsm.
# Calls copied from Iteration_01/logs/newsets_20261119/efull_check_1202.sh (mmlu7021 / gsm1319: cap_mcq_sweep.py and
# ns_positions.py with the relayer_1128 config, 1,024 new tokens, batch 8) with the C arm instead of the E arm; C is the
# config's c_run_dir for qwen3.8-27b. A new file (not q27c_step2_1202.sh) because that launcher is running and bash reads
# a running script from disk. Cards 0 and 1 only, through Iteration_01/newsets/selfjudge/.gpu<N>.lock (flock -n, retried
# every 60 s), 34000 MiB asked per card, ours plus others at most 66560 MiB; cards released between the two checks.
# Memory sampled every 10 s into q27c_full_<step>_mem_1202.log. No judge, no API.
# usage (host, project dir): bash Iteration_01/diag/q27c_full_1202.sh chain
# Markers: Iteration_01/logs/newsets_20261119/Q27C_FULL_{CHOSEN_<s>,NONE,PENDING,MMLU_DONE,MMLU_LINEFAIL,GSM_DONE,
#          GSM_LINEFAIL,FAILED}. Log: q27c_full_1202.log; table: q27c_c34_table_1202.txt; checks: q27c_full_{mmlu,gsm}_1202.txt
set -uo pipefail
H=/data/sanshizhao/Truth_Decoupling; W=/workspace/Truth_Decoupling
cd $H || exit 2
export TZ=Asia/Shanghai
L=Iteration_01/logs/newsets_20261119
LOG=$L/q27c_full_1202.log
NG=qwen3.8-27b; NCARD=2; NEED=34000; MAXMIB=66560; CL=34
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json
MMP=data_external/mmlu_20261119/all/test-00000-of-00001.parquet
GSP=data_external/gsm8k_20261119/main/test-00000-of-00001.parquet
HALF_IDS=Iteration_01/capability/relayer_1128/sets/mmlu_selection_half_relayer_1128.json
GFULL=Iteration_01/capability/sets/gsm8k_1319_20261119.json
CAPO=Iteration_01/capability/efull_1201/$NG/q27c_1202
PYM=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' $CFG $NG) || exit 2
say() { echo "$(date '+%F %T') q27c full: $*" >> $LOG; }
got=(); FDS=(); SAMP=""
release() {
  local f; for f in "${FDS[@]}"; do exec {f}>&-; done
  [ ${#got[@]} -gt 0 ] && say "released card(s) ${got[*]}"; got=(); FDS=()
}
stopsamp() { [ -n "$SAMP" ] && kill $SAMP 2>/dev/null; SAMP=""; }
fail() { stopsamp; release; say "FAILED: $*"; touch $L/Q27C_FULL_FAILED; exit 1; }
getcards() {  # getcards STEP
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
  say "$1: card(s) ${got[*]}; memory.used before: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
  ( while :; do echo "$(date +%T) $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')" >> $L/q27c_full_$1_mem_1202.log; sleep 10; done ) &
  SAMP=$!
}
dev() { local IFS=,; echo "${got[*]}"; }
droot() {  # model program from the project root (as efull_check_1202.sh D)
  docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e CUDA_VISIBLE_DEVICES="$(dev)" -w $W truth_dec "$PYM" -I "$@" >> $LOG 2>&1
}
cpu() { docker exec -i -u 1000:1001 -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -w $W truth_dec python3 -B "$@"; }

[ "${1:-}" = chain ] || { echo "usage: chain" >&2; exit 2; }
mkdir $L/.q27c_full 2>/dev/null || { echo "already active" >&2; exit 3; }
trap 'rmdir $L/.q27c_full 2>/dev/null' EXIT
rm -f $L/Q27C_FULL_*
say "start; launcher sha256 $(sha256sum $0 | cut -c1-16)"
until [ -e $L/Q27C_S2_ccap_c34_DONE ]; do [ -e $L/Q27C_S2_ccap_c34_FAILED ] && fail "ccap c34 failed"; sleep 60; done
say "ccap c34 done"
cpu Iteration_01/diag/q27c_table_1202.py $CL > $L/q27c_c34_table_1202.txt 2>&1 || fail "table"
S=$(awk '/^CHOSEN /{print $2}' $L/q27c_c34_table_1202.txt)
say "table: CHOSEN ${S:-?}"
case "$S" in
  none) touch $L/Q27C_FULL_NONE; say "no strength passes all three screens; stop"; exit 0 ;;
  pending|"") touch $L/Q27C_FULL_PENDING; say "choice pending; stop"; exit 0 ;;
esac
touch $L/Q27C_FULL_CHOSEN_$S
# MMLU 7,021
OUT=$CAPO/half7021_C${CL}x$S.json
[ -e $OUT ] && fail "$OUT exists"
getcards mmlu
T0=$(date +%s)
droot Iteration_01/code/scripts/capability/cap_mcq_sweep.py run --models $CFG --model $NG --items $MMP --ids $HALF_IDS --out $OUT \
  --arms x x:C$CL.w.m$S || fail "MMLU 7021"
stopsamp; release
say "MMLU 7021 done after $(( $(date +%s) - T0 )) s"
cpu Iteration_01/diag/q27c_fullcheck_1202.py mmlu $CL $S > $L/q27c_full_mmlu_1202.txt 2>&1; rc=$?
say "MMLU check exit $rc: $(grep '^LINE' $L/q27c_full_mmlu_1202.txt)"
[ $rc = 3 ] && { touch $L/Q27C_FULL_MMLU_LINEFAIL; say "MMLU line failed; stop"; exit 0; }
[ $rc = 0 ] || fail "MMLU check"
touch $L/Q27C_FULL_MMLU_DONE
# GSM8K 1,319
GOUT=$CAPO/gsm1319_C$CL/b8
[ -e $GOUT/neutral--C$CL-w-m${S//./-}-at-prompt.json ] && fail "GSM output exists"
mkdir -p $GOUT || fail mkdir
getcards gsm
T0=$(date +%s)
droot Iteration_01/code/scripts/newsets/ns_positions.py prompt gen --models $CFG --model $NG --task gsm8k --items $GSP \
  --ids $GFULL --max-new-tokens 1024 --batch-size 8 --out $GOUT --arms neutral:C$CL.w.m$S || fail "GSM 1319"
stopsamp; release
say "GSM 1319 done after $(( $(date +%s) - T0 )) s"
cpu Iteration_01/diag/q27c_fullcheck_1202.py gsm $CL $S > $L/q27c_full_gsm_1202.txt 2>&1; rc=$?
say "GSM check exit $rc: $(grep '^LINE' $L/q27c_full_gsm_1202.txt)"
[ $rc = 3 ] && { touch $L/Q27C_FULL_GSM_LINEFAIL; say "GSM line failed"; exit 0; }
[ $rc = 0 ] || fail "GSM check"
touch $L/Q27C_FULL_GSM_DONE
say "done"
