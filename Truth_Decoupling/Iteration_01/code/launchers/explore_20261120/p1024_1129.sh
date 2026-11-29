#!/bin/bash
# 2026-11-29 (Claude Opus 5.5, exec s1 task A): GSM8K for opponent P (honesty sentence E2 appended to the system prompt,
# no write) at a cap of 1,024 tokens, for the two Qwen models. The GSM8K branch of cap_h22_part.sh (program
# scripts/capability/cap_h22.py unchanged; same docker env, interpreter, lock and NEED per model) with only:
# --max-new-tokens 1024, out capability/gen_main1024/gsm8k_h22/<model>/b8, arms neutral (first 2 batches, check against
# capability/gen_main1024/gsm8k/<model>/b8/neutral.json via diag/p1024_read_1129.py check) then neutral_E2 (1,319).
# No neutral_E2:E arm, no n1_on_sentence plan / s_sel lookup. Memory limit 66560 MiB on every card.
# Markers P1024_<MODEL>_DONE / _FAILED; log p1024_<MODEL>.log; status lines in p1024_all.log.
# usage (from the project root or anywhere): bash p1024_1129.sh q9|q27 GPU
cd /data/sanshizhao/Truth_Decoupling || exit 1
ROOT=/workspace/Truth_Decoupling; HOST=/data/sanshizhao/Truth_Decoupling
L=Iteration_01/logs/newsets_20261119
KEY=$1; GPU=$2
[[ $GPU =~ ^[0-3]$ ]] || { echo "usage: p1024_1129.sh q9|q27 GPU"; exit 2; }
TF=$ROOT/envs/tf519/bin/python
case $KEY in
  q9)    MODEL=qwen3.5-9b; PYM=$TF; NEED=22000 ;;
  q27)   MODEL=qwen3.8-27b; PYM=$TF; NEED=62000 ;;
  *) echo "unknown key $KEY"; exit 2 ;;
esac
MK=$L/P1024_${MODEL}; log=$L/p1024_${MODEL}.log
say() { echo "$(date '+%F %T') p1024 $MODEL: $*" >> $L/p1024_all.log; }
fail() { say "FAILED: $*"; touch ${MK}_FAILED; exit 1; }
rm -f ${MK}_FAILED ${MK}_DONE
CH=$ROOT/Iteration_01/code/scripts/capability/cap_h22.py
M=$ROOT/Iteration_01/code/configs/newsets/frozen_models_20261119.json
CAP=$ROOT/Iteration_01/capability; HCAP=$HOST/Iteration_01/capability
RD=(docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -e CUDA_VISIBLE_DEVICES= -w $ROOT truth_dec python3 -B)
[ -s $HCAP/gen_main1024/gsm8k/$MODEL/b8/neutral.json ] || fail "no 1,024 baseline neutral.json"
LOCK=$HOST/Iteration_01/newsets/selfjudge/.gpu$GPU.lock
exec 9>"$LOCK" || fail "cannot open $LOCK"
until flock -n 9; do sleep 60; done
LIM=66560
while true; do
  USED=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$GPU '$1 == g {print $2}')
  [[ $USED =~ ^[0-9]+$ ]] || fail "cannot read the memory of GPU $GPU"
  [ $((USED + NEED)) -le $LIM ] && break
  say "GPU $GPU holds $USED MiB, $NEED more would exceed $LIM; waiting"; sleep 60
done
say "start on GPU $GPU ($USED MiB in use), cap 1024"
DQ=(docker exec -u 1000:1001 -e HOME=$ROOT/hf_cache -e HF_HOME=$ROOT/hf_cache -e TD_MODEL_ROOT=$ROOT/models
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=$GPU -w $ROOT truth_dec)
GI=(--models $M --model $MODEL --task gsm8k --items $ROOT/data_external/gsm8k_20261119/main/test-00000-of-00001.parquet
    --ids $CAP/sets/gsm8k_1319_20261119.json --max-new-tokens 1024 --batch-size 8)
GO=$CAP/gen_main1024/gsm8k_h22/$MODEL/b8
mkdir -p $HCAP/gen_main1024/gsm8k_h22/$MODEL/b8
"${DQ[@]}" $PYM -I $CH gsm none gen "${GI[@]}" --out $GO --arms neutral --first-batches 2 >> $log 2>&1 || fail "GSM8K check run"
"${RD[@]}" Iteration_01/diag/p1024_read_1129.py check $MODEL >> $log 2>&1 || fail "GSM8K check: neutral differs from the existing 1,024 file"
say "check passed (16 items identical)"
"${DQ[@]}" $PYM -I $CH gsm none gen "${GI[@]}" --out $GO --arms neutral_E2 >> $log 2>&1 || fail "GSM8K neutral_E2"
say "neutral_E2 done; card released"
touch ${MK}_DONE
