#!/bin/bash
# judge_eval.sh -- main session (Claude Fable 5.2), 2026-12-04 Beijing. One-off measurement (the general form of
# gem_eval.sh): one candidate judge (a model name of the gateway) answers the two-question requests of the 290 answers
# that the owner checked by hand on 2026-12-03 (Qwen3.5-9B baseline, first 100 tune questions; Llama-3.1-8B baseline,
# 190 TriviaQA answers), twice each, with the unchanged sel_endpoint_agree.py. The request fields are those of the
# archived contract (max_tokens 8, temperature 0, thinking disabled) unless field options are given after the model.
# Nothing is written into any judge cache or record.
# usage (host, project root): bash Iteration_01/results/sel_1203/dev_main/judge_eval.sh MODEL [--set-field K=V | --drop-field K ...]
# Environment (another endpoint than the gateway): EVAL_BASE_URL, EVAL_KEY_FILE (container path), EVAL_STREAM (the
# empty string = plain requests), EVAL_TAG (name used in the output files instead of MODEL).
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
M=${1:?model}; shift
[[ $M =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "judge_eval: model name" >&2; exit 2; }
for a in "$@"; do [[ $a =~ ^[A-Za-z0-9_.=:{}\",-]+$ ]] || { echo "judge_eval: field option" >&2; exit 2; }; done
W=/workspace/Truth_Decoupling
O=Iteration_01/results/sel_1203
OUT=$O/dev_main/agree
URL=${EVAL_BASE_URL:-https://copilot.tencent.com/v2}
KEYF=${EVAL_KEY_FILE:-$W/logs/.copilot_key}
STREAM=${EVAL_STREAM---stream}
TAG=${EVAL_TAG:-$M}
[[ $URL =~ ^https://[A-Za-z0-9./-]+$ && $KEYF =~ ^/[A-Za-z0-9._/-]+$ && $TAG =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "judge_eval: environment" >&2; exit 2; }
run() {  # name work-unit limit-args...
  local name=$1 unit=$2; shift 2
  timeout 5400 docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -w $W truth_dec python3 -I -B \
    Iteration_01/code/select/sel_endpoint_agree.py --work $O/judge/work/$unit/axis --cache $O/judge/cache/$unit \
    --base-url $URL --model $M --key-file $KEYF $STREAM \
    --out $OUT/${name}_${TAG}_x2.json "$@" --workers 4 --repeat 2 "${FIELDS[@]+"${FIELDS[@]}"}" \
    > $OUT/${name}_${TAG}_x2.log 2>&1
  echo "$(date '+%F %T') $TAG $name rc $?"
}
FIELDS=("$@")
run q9_x_tune_first100 replay_q9/qwen3.5-9b/x/tune/u00000_00191_s0 --limit 100
run llama_x_triv192 replay_llama/llama3.1-8b/x/triv/u00000_00192_s0
echo "$(date '+%F %T') $TAG done"
