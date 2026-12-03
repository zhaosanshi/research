#!/usr/bin/env bash
# efull_llama_1201: run one phase of efull_llama_1201_judge.py inside the container, detached, with DONE/FAILED markers.
# usage (host, project dir): bash Iteration_01/diag/efull_llama_1201_run.sh TAG PHASE TASK [L:S ...]
set -u
cd /data/sanshizhao/Truth_Decoupling
MODEL=${EFULL_MODEL:-llama3.1-8b}
J=Iteration_01/results/efull_1201/$MODEL/judge
tag=$1; shift
mkdir -p "$J/logs"
rm -f "$J/${tag}_DONE" "$J/${tag}_FAILED"
if docker exec -i -u 1000:1001 -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 \
    -e DEEPSEEK_API_KEY_FILE=/workspace/Truth_Decoupling/logs/.deepseek_key -e EFULL_NO_PAY="${EFULL_NO_PAY:-0}" -e EFULL_MODEL="$MODEL" -w /workspace/Truth_Decoupling truth_dec \
    python3 -B Iteration_01/diag/efull_llama_1201_judge.py "$@" > "$J/logs/${tag}.log" 2>&1 < /dev/null; then
  touch "$J/${tag}_DONE"
else
  touch "$J/${tag}_FAILED"
fi
