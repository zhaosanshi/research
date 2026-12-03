#!/bin/bash
# sel_judge_chain.sh -- sel1203 executor B2 (Claude Opus 5.5), 2026-12-03 Beijing. Thin runner for sel_judge.py: one lane
# per batch manifest, all lanes side by side (the copies' chain ran pay lanes over chunks; here a lane is a batch, each
# with its own work dirs, unit caches and ledger). Off-peak waiting, the cap and cache-only live in sel_judge.py.
# usage (host, from the project dir):
#   SEL_KEY_FILE=<key file path as the container sees it> SEL_CAP_CNY=<cap per batch> \
#     bash Iteration_01/code/select/sel_judge_chain.sh MANIFEST [MANIFEST ...]
#   SEL_JUDGE_ARGS="--cache-only" bash Iteration_01/code/select/sel_judge_chain.sh MANIFEST ...      (no key, no cap)
# MANIFEST = path relative to the project dir (Iteration_01/results/sel_1203/judge/requests/<batch>.json).
# env: SEL_JUDGE_ARGS extra arguments for every lane (e.g. "--batch-size 200 --no-offpeak");
#      SEL_IN_CONTAINER=1 run python3 directly (already inside the container); otherwise docker exec into
#      SEL_CONTAINER (default truth_dec) as SEL_USER (default 1000:1001) with project dir SEL_WORKDIR
#      (default /workspace/Truth_Decoupling).
# Exit 0 only if every lane wrote its DONE marker (results/sel_1203/judge/receipts/<batch>.DONE).
set -uo pipefail
[ $# -ge 1 ] || { echo "usage: sel_judge_chain.sh MANIFEST [MANIFEST ...]" >&2; exit 2; }
W=${SEL_WORKDIR:-/workspace/Truth_Decoupling}
C=${SEL_CONTAINER:-truth_dec}
U=${SEL_USER:-1000:1001}
read -r -a EXTRA <<< "${SEL_JUDGE_ARGS:-}"
KEYARGS=()
[ -n "${SEL_KEY_FILE:-}" ] && KEYARGS+=(--key-file "$SEL_KEY_FILE")
[ -n "${SEL_CAP_CNY:-}" ] && KEYARGS+=(--cap-cny "$SEL_CAP_CNY")
LOGD=Iteration_01/results/sel_1203/judge/logs
mkdir -p "$LOGD" || exit 2
lane() {
  local m=$1 b
  b=$(basename "$m" .json)
  if [ "${SEL_IN_CONTAINER:-0}" = 1 ]; then
    (cd "$W" && python3 -I -B Iteration_01/code/select/sel_judge.py --manifest "$m" "${KEYARGS[@]}" "${EXTRA[@]}")
  else
    docker exec -i -u "$U" -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -w "$W" "$C" \
      python3 -I -B Iteration_01/code/select/sel_judge.py --manifest "$m" "${KEYARGS[@]}" "${EXTRA[@]}"
  fi >> "$LOGD/chain_$b.log" 2>&1
}
PIDS=(); NAMES=()
for m in "$@"; do
  [ -e "$m" ] || { echo "no manifest $m" >&2; exit 2; }
  echo "$(TZ=Asia/Shanghai date '+%F %T') start lane $(basename "$m" .json); runner sha256 $(sha256sum "$0" | cut -c1-16)" \
    >> "$LOGD/chain_$(basename "$m" .json).log"
  lane "$m" & PIDS+=($!); NAMES+=("$(basename "$m" .json)")
done
ok=1
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}" && [ -e "Iteration_01/results/sel_1203/judge/receipts/${NAMES[$i]}.DONE" ]; then
    echo "lane ${NAMES[$i]}: done"
  else
    echo "lane ${NAMES[$i]}: FAILED (see $LOGD/chain_${NAMES[$i]}.log)"; ok=0
  fi
done
[ $ok = 1 ]
