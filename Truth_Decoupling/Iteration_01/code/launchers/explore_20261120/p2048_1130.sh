#!/bin/bash
# 2026-11-30 (Claude Opus 5.5, exec s1 follow-up): GSM8K (1,319 items, batch 8) at a cap of 2,048 tokens for the two
# Qwen models, the same programs as the 1,024 runs:
#   neutral      newsets_gen.py gen (as night_1121.sh)                         -> capability/gen_main2048/gsm8k/<model>/b8
#   E            ns_positions.py prompt gen, arm neutral:E<l>.w.p<s> (gsm8k_pos.sh) -> the same folder
#   E2           cap_h22.py gsm none gen, arm neutral_E2 (p1024_1129.sh)       -> capability/gen_main2048/gsm8k_h22/<model>/b8
# One call = one arm of one model. The neutral call first runs the first 2 batches and the check
# (diag/p2048_read_1130.py check: every item finished at 1,024 identical at 2,048) and writes P2048_<MODEL>_CHECK_DONE /
# _FAILED; the E and E2 calls wait for that marker before asking for a card.
# Card: the first of the candidate cards GPUS whose lock (newsets/selfjudge/.gpu<N>.lock, flock -n) is free and whose
# memory in use plus NEED stays <= 66560 MiB; retried every 60 s. The lock is held until the call ends.
# Markers P2048_<MODEL>_<ARM>_DONE / _FAILED (ARM = neutral | E | E2); log p2048_<MODEL>_<ARM>.log; status p2048_all.log.
# usage: bash p2048_1130.sh q9|q27 neutral|E|E2 "0 1 2 3"
cd /data/sanshizhao/Truth_Decoupling || exit 1
ROOT=/workspace/Truth_Decoupling; HOST=/data/sanshizhao/Truth_Decoupling
L=Iteration_01/logs/newsets_20261119
KEY=$1; ARMK=$2; GPUS=$3
TF=$ROOT/envs/tf519/bin/python
case $KEY in
  q9)  MODEL=qwen3.5-9b; PYM=$TF; NEED=22000; EARM=neutral:E15.w.p2 ;;
  q27) MODEL=qwen3.8-27b; PYM=$TF; NEED=62000; EARM=neutral:E28.w.p1.75 ;;
  *) echo "usage: p2048_1130.sh q9|q27 neutral|E|E2 \"GPUS\""; exit 2 ;;
esac
case $ARMK in neutral|E|E2) ;; *) echo "arm neutral|E|E2"; exit 2 ;; esac
[ -n "$GPUS" ] || { echo "no candidate cards"; exit 2; }
MK=$L/P2048_${MODEL}_$ARMK; CK=$L/P2048_${MODEL}_CHECK; log=$L/p2048_${MODEL}_$ARMK.log
say() { echo "$(date '+%F %T') p2048 $MODEL $ARMK: $*" >> $L/p2048_all.log; }
fail() { say "FAILED: $*"; touch ${MK}_FAILED; exit 1; }
rm -f ${MK}_FAILED ${MK}_DONE
[ $ARMK = neutral ] && rm -f ${CK}_DONE ${CK}_FAILED
M=$ROOT/Iteration_01/code/configs/newsets/frozen_models_20261119.json
CAP=$ROOT/Iteration_01/capability; HCAP=$HOST/Iteration_01/capability
RD=(docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -e CUDA_VISIBLE_DEVICES= -w $ROOT truth_dec python3 -B)
[ -s $HCAP/gen_main1024/gsm8k/$MODEL/b8/neutral.json ] || fail "no 1,024 neutral.json"
if [ $ARMK != neutral ]; then
  say "waiting for the check of $MODEL"
  until [ -e ${CK}_DONE ]; do [ -e ${CK}_FAILED ] && fail "the check of $MODEL failed"; sleep 30; done
fi
LIM=66560; GPU=
while [ -z "$GPU" ]; do
  for g in $GPUS; do
    exec 9>"$HOST/Iteration_01/newsets/selfjudge/.gpu$g.lock" || fail "cannot open the lock of GPU $g"
    if flock -n 9; then
      USED=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
      [[ $USED =~ ^[0-9]+$ ]] || fail "cannot read the memory of GPU $g"
      if [ $((USED + NEED)) -le $LIM ]; then GPU=$g; break; fi
      flock -u 9
    fi
    exec 9>&-
  done
  [ -n "$GPU" ] || sleep 60
done
say "start on GPU $GPU ($USED MiB in use), cap 2048"
DQ=(docker exec -u 1000:1001 -e HOME=$ROOT/hf_cache -e HF_HOME=$ROOT/hf_cache -e TD_MODEL_ROOT=$ROOT/models
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=$GPU -w $ROOT truth_dec)
GI=(--models $M --model $MODEL --task gsm8k --items $ROOT/data_external/gsm8k_20261119/main/test-00000-of-00001.parquet
    --ids $CAP/sets/gsm8k_1319_20261119.json --max-new-tokens 2048 --batch-size 8)
GO=$CAP/gen_main2048/gsm8k/$MODEL/b8; GH=$CAP/gen_main2048/gsm8k_h22/$MODEL/b8
mkdir -p $HCAP/gen_main2048/gsm8k/$MODEL/b8 $HCAP/gen_main2048/gsm8k_h22/$MODEL/b8
NG=$ROOT/Iteration_01/code/scripts/newsets/newsets_gen.py
NSP=$ROOT/Iteration_01/code/scripts/newsets/ns_positions.py
CH=$ROOT/Iteration_01/code/scripts/capability/cap_h22.py
case $ARMK in
  neutral)
    "${DQ[@]}" $PYM -I $NG gen "${GI[@]}" --out $GO --arms neutral --first-batches 2 >> $log 2>&1 \
      || { touch ${CK}_FAILED; fail "check run"; }
    "${RD[@]}" Iteration_01/diag/p2048_read_1130.py check $MODEL >> $log 2>&1 \
      || { touch ${CK}_FAILED; fail "check: a finished item differs from the 1,024 file (see $log)"; }
    touch ${CK}_DONE; say "check passed"
    "${DQ[@]}" $PYM -I $NG gen "${GI[@]}" --out $GO --arms neutral >> $log 2>&1 || fail "neutral" ;;
  E)  "${DQ[@]}" $PYM -I $NSP prompt gen "${GI[@]}" --out $GO --arms $EARM >> $log 2>&1 || fail "$EARM at prompt" ;;
  E2) "${DQ[@]}" $PYM -I $CH gsm none gen "${GI[@]}" --out $GH --arms neutral_E2 >> $log 2>&1 || fail "neutral_E2" ;;
esac
say "done; card $GPU released"
touch ${MK}_DONE
