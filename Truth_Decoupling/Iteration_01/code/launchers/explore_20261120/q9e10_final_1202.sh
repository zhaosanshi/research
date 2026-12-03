#!/bin/bash
# 2026-12-02 (main session, Claude Opus 5.5). Qwen3.5-9B E rule final capability checks for the first cell that passed all
# three gates (E10x2; rank 1 E9x2.5 lost 4 GSM304 items): MMLU 7,021 (relayer_1128 selection half ids, the list of GPT's
# half7021 checks; arms x and x:E10.w.p2, x must equal GPT's half7021 x picks) and GSM8K 1,319 at 1,024 new tokens
# (neutral:E10.w.p2; baseline gen_main1024 neutral.json). Both on one card held for the whole run (2 x about 24,000 MiB).
# usage (host, project dir): bash Iteration_01/logs/newsets_20261119/q9e10_final_1202.sh
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
W=/workspace/Truth_Decoupling; L=Iteration_01/logs/newsets_20261119; LOG=$L/q9e10_final_1202.log
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json; NG=qwen3.5-9b; NEED=50000
MMP=data_external/mmlu_20261119/all/test-00000-of-00001.parquet
HALF=Iteration_01/capability/relayer_1128/sets/mmlu_selection_half_relayer_1128.json
GSP=data_external/gsm8k_20261119/main/test-00000-of-00001.parquet
GFULL=Iteration_01/capability/sets/gsm8k_1319_20261119.json
MOUT=Iteration_01/capability/efull_1201/$NG/half7021_E10.json
GOUT=Iteration_01/capability/efull_1201/gsm_full/$NG/b8
PYM=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' $CFG $NG) || exit 2
say() { echo "$(date '+%F %T') q9e10 final: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch $L/Q9E10_FINAL_FAILED; exit 1; }
rm -f $L/Q9E10_FINAL_DONE $L/Q9E10_FINAL_FAILED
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
  --out $MOUT --arms x x:E10.w.p2 >> $LOG.mmlu 2>&1 &
pm=$!
"${D[@]}" Iteration_01/code/scripts/newsets/ns_positions.py prompt gen --models $CFG --model $NG --task gsm8k --items $GSP \
  --ids $GFULL --max-new-tokens 1024 --batch-size 8 --out $GOUT --arms neutral:E10.w.p2 >> $LOG.gsm 2>&1 &
pg=$!
wait $pm || fail mmlu
say "mmlu done"
wait $pg || fail gsm
say "gsm done"
exec {fd}>&-
touch $L/Q9E10_FINAL_DONE
