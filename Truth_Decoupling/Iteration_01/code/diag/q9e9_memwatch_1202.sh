#!/bin/bash
# q9e9_memwatch_1202.sh -- executor (Claude Opus 5.5), 2026-12-02: sample memory.used of one card every 10 s until a marker
# DONE or FAILED exists. usage: q9e9_memwatch_1202.sh CARD MARKER_PREFIX LOG
c=$1; m=$2; log=$3
while [ ! -e ${m}_DONE ] && [ ! -e ${m}_FAILED ]; do
  echo "$(date +%T) $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F", " -v g=$c "\$1==g{print \$2}")" >> $log
  sleep 10
done
