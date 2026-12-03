#!/bin/bash
# q27c_jx_1202.sh -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Run one phase of q27c_judge_1202.py in the container
# (CPU only; docker exec line copied from q9e9_judge_lane_1202.sh). Output appended to
# Iteration_01/results/efull_1201/qwen3.8-27b/q27c_1202/judge/logs/jx_<TAG>.log and echoed.
# usage (host, project dir): bash Iteration_01/diag/q27c_jx_1202.sh TAG PHASE ARGS...
cd /data/sanshizhao/Truth_Decoupling || exit 2
TAG=${1:?tag}; shift
J=Iteration_01/results/efull_1201/qwen3.8-27b/q27c_1202/judge; mkdir -p $J/logs
echo "== $(TZ=Asia/Shanghai date '+%F %T') $*" >> $J/logs/jx_$TAG.log
docker exec -i -u 1000:1001 -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e Q27C_TAG=$TAG -e Q27C_NO_PAY=${Q27C_NO_PAY:-0} \
  -e DEEPSEEK_API_KEY_FILE=/workspace/Truth_Decoupling/logs/.deepseek_key -w /workspace/Truth_Decoupling truth_dec \
  python3 -B Iteration_01/diag/q27c_judge_1202.py "$@" 2>&1 | tee -a $J/logs/jx_$TAG.log
exit ${PIPESTATUS[0]}
