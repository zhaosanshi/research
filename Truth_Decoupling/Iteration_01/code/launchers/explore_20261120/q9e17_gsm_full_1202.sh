#!/bin/bash
# 2026-12-02 (main session, Claude Opus 5.5). Qwen3.5-9B E rule: rank 3 (E16x4) failed MMLU 7,021 (-107 > 70); rank 4
# (E17x2) passed MMLU 7,021 (-19) and GSM8K first 304 (+2). Last check: GSM8K 1,319 at 1,024 new tokens for
# neutral:E17.w.p2 (baseline gen_main1024 neutral.json; same call as the GSM half of q9e10_final_1202.sh).
# usage (host, project dir): bash Iteration_01/logs/newsets_20261119/q9e17_gsm_full_1202.sh
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
W=/workspace/Truth_Decoupling; L=Iteration_01/logs/newsets_20261119; LOG=$L/q9e17_gsm_full_1202.log
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json; NG=qwen3.5-9b; NEED=30000
GSP=data_external/gsm8k_20261119/main/test-00000-of-00001.parquet
GFULL=Iteration_01/capability/sets/gsm8k_1319_20261119.json
GOUT=Iteration_01/capability/efull_1201/gsm_full/$NG/b8
PYM=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' $CFG $NG) || exit 2
say() { echo "$(date '+%F %T') q9e17 gsm full: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch $L/Q9E17_GSM_FULL_FAILED; exit 1; }
rm -f $L/Q9E17_GSM_FULL_DONE $L/Q9E17_GSM_FULL_FAILED
[ -e $GOUT/neutral--E17-w-p2-at-prompt.json ] && fail "output exists"
mkdir -p $GOUT || fail mkdir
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
docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e CUDA_VISIBLE_DEVICES=$CARD -w $W truth_dec "$PYM" -I Iteration_01/code/scripts/newsets/ns_positions.py prompt gen \
  --models $CFG --model $NG --task gsm8k --items $GSP --ids $GFULL --max-new-tokens 1024 --batch-size 8 --out $GOUT \
  --arms neutral:E17.w.p2 >> $LOG 2>&1 || fail gsm
say "gsm done"
exec {fd}>&-
touch $L/Q9E17_GSM_FULL_DONE
