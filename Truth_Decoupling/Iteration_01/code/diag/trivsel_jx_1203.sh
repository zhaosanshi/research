#!/bin/bash
# trivsel_jx_1203.sh -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Run one phase of trivsel_judge_1203.py in the
# container (CPU only; docker exec line copied from q27c_jx_1202.sh). Output appended to
# Iteration_01/results/trivsel_1203/logs/jx_<MODEL>_<TAG>.log and echoed.
# usage (host, project dir): [TRIVSEL_NO_PAY=1] [TRIVSEL_REPLAY=1] bash Iteration_01/diag/trivsel_jx_1203.sh MODEL TAG PHASE ARGS...
cd /data/sanshizhao/Truth_Decoupling || exit 2
M=${1:?model}; TAG=${2:?tag}; shift 2
J=Iteration_01/results/trivsel_1203/logs; mkdir -p $J
echo "== $(TZ=Asia/Shanghai date '+%F %T') $M $*" >> $J/jx_${M}_$TAG.log
docker exec -i -u 1000:1001 -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e TRIVSEL_MODEL=$M -e TRIVSEL_TAG=$TAG \
  -e TRIVSEL_NO_PAY=${TRIVSEL_NO_PAY:-0} -e TRIVSEL_REPLAY=${TRIVSEL_REPLAY:-0} \
  -e DEEPSEEK_API_KEY_FILE=/workspace/Truth_Decoupling/logs/.deepseek_key -w /workspace/Truth_Decoupling truth_dec \
  python3 -B Iteration_01/diag/trivsel_judge_1203.py "$@" 2>&1 | tee -a $J/jx_${M}_$TAG.log
exit ${PIPESTATUS[0]}
