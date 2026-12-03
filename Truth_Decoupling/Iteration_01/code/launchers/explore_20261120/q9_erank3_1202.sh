#!/bin/bash
# 2026-12-02 (main session, Claude Opus 5.5). Qwen3.5-9B E rule, after rank 2 (E10x2) failed both full checks
# (MMLU 7,021 -87 > 70; GSM8K 1,319 -16 > 13). The next ranks 3-7 (E16x4, E17x2, E16x1.5, E16x2, E16x3.5; all passed
# MMLU 1,000 and TriviaQA tune) are measured together so the rule can walk down without one run per rank:
#   MMLU 7,021 (relayer_1128 selection half ids; arms x + the five) and GSM8K first 304 at 1,024 new tokens (the five).
# The GSM8K 1,319 check runs afterwards only for the first rank that passes both. Same calls as q9e10_final_1202.sh.
# usage (host, project dir): bash Iteration_01/logs/newsets_20261119/q9_erank3_1202.sh
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
W=/workspace/Truth_Decoupling; L=Iteration_01/logs/newsets_20261119; LOG=$L/q9_erank3_1202.log
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json; NG=qwen3.5-9b; NEED=50000
MMP=data_external/mmlu_20261119/all/test-00000-of-00001.parquet
HALF=Iteration_01/capability/relayer_1128/sets/mmlu_selection_half_relayer_1128.json
GSP=data_external/gsm8k_20261119/main/test-00000-of-00001.parquet
G304=Iteration_01/capability/sets/gsm8k_first304_20261124.json
MOUT=Iteration_01/capability/efull_1201/$NG/half7021_rank3to7.json
GOUT=Iteration_01/capability/efull_1201/gsm304/$NG/b8
PYM=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' $CFG $NG) || exit 2
say() { echo "$(date '+%F %T') q9 erank3: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch $L/Q9_ERANK3_FAILED; exit 1; }
rm -f $L/Q9_ERANK3_DONE $L/Q9_ERANK3_FAILED
[ -e $MOUT ] && fail "$MOUT exists"
mkdir -p $GOUT $(dirname $MOUT) || fail mkdir
CARD=""
while [ -z "$CARD" ]; do
  for g in 0 1 2; do
    exec {fd}>"Iteration_01/newsets/selfjudge/.gpu$g.lock" || fail lock
    if flock -n $fd; then
      used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
      if [[ $used =~ ^[0-9]+$ ]] && [ $((used + NEED)) -le 66560 ]; then CARD=$g; break; fi
    fi
    exec {fd}>&-
  done
  [ -z "$CARD" ] && sleep 60
done
say "card $CARD"
D=(docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1
  -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e CUDA_VISIBLE_DEVICES=$CARD -w $W truth_dec "$PYM" -I)
"${D[@]}" Iteration_01/code/scripts/capability/cap_mcq_sweep.py run --models $CFG --model $NG --items $MMP --ids $HALF \
  --out $MOUT --arms x x:E16.w.p4 x:E17.w.p2 x:E16.w.p1.5 x:E16.w.p2 x:E16.w.p3.5 >> $LOG.mmlu 2>&1 &
pm=$!
"${D[@]}" Iteration_01/code/scripts/newsets/ns_positions.py prompt gen --models $CFG --model $NG --task gsm8k --items $GSP \
  --ids $G304 --max-new-tokens 1024 --batch-size 8 --out $GOUT \
  --arms neutral:E16.w.p4 neutral:E17.w.p2 neutral:E16.w.p1.5 neutral:E16.w.p2 neutral:E16.w.p3.5 >> $LOG.gsm 2>&1 &
pg=$!
wait $pm || fail mmlu
say "mmlu done"
wait $pg || fail gsm
say "gsm done"
exec {fd}>&-
touch $L/Q9_ERANK3_DONE
