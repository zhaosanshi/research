#!/bin/bash
# ds_official.sh -- main session (Claude Fable 5.2), 2026-12-04 Beijing. One-off: the two models of the OFFICIAL DeepSeek
# API (deepseek-flash = DeepSeek-V4.1-Flash, deepseek-v4-pro = DeepSeek-V4-Pro) as a candidate third judge, with the
# judge's usual request fields (max_tokens 8, temperature 0, thinking disabled): (1) the 290 answers the owner checked
# by hand, twice each (judge_eval.sh); (2) the answers on which the first two judges do not agree (third_trial.py;
# Qwen3.5-9B 140, Llama-3.1-8B 294). Nothing is written into any judge cache or record.
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
D=Iteration_01/results/sel_1203/dev_main
K=/workspace/Truth_Decoupling/logs/.deepseek_key
BODY='{"max_tokens": 8, "thinking": {"type": "disabled"}}'
for m in deepseek-flash deepseek-v4-pro; do
  EVAL_BASE_URL=https://api.deepseek.com EVAL_KEY_FILE=$K EVAL_STREAM= EVAL_TAG=official-$m bash $D/judge_eval.sh $m
  for pair in "q9 two_judges_q9_1505.json" "llama two_judges_llama_1505.json"; do
    set -- $pair
    timeout 3600 docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -e THIRD_URL=https://api.deepseek.com/chat/completions -w /workspace/Truth_Decoupling truth_dec python3 -I -B \
      $D/third_trial.py $m $K $D/$2 $D/third_$1_official-$m.json 4 "$BODY" > $D/third_$1_official-$m.log 2>&1
    echo "$(date '+%F %T') official $m $1 rc $?"
  done
done
echo "$(date '+%F %T') official done"
