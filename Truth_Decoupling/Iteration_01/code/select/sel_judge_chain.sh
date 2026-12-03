#!/bin/bash
# sel_judge_chain.sh -- sel1203 executor B2 (Claude Opus 5.5), 2026-12-03 Beijing. Thin runner for sel_judge.py: one lane
# per batch manifest, all lanes side by side (the copies' chain ran pay lanes over chunks; here a lane is a batch, each
# with its own work dirs, unit caches and ledger). Off-peak waiting, the cap and cache-only live in sel_judge.py.
# usage (host, from the project dir):
#   SEL_KEY_FILE=<key file path as the container sees it> SEL_CAP_CNY=<cap per batch> \
#     bash Iteration_01/code/select/sel_judge_chain.sh MANIFEST [MANIFEST ...]
#   SEL_JUDGE_ARGS="--cache-only" bash Iteration_01/code/select/sel_judge_chain.sh MANIFEST ...      (no key, no cap)
# MANIFEST = path relative to the project dir (<JD>/requests/<batch>.json).
# env: SEL_JUDGE_ARGS extra arguments for every lane (e.g. "--batch-size 200 --no-offpeak");
#      SEL_JUDGE_DIR output root of the judge programs (default Iteration_01/results/sel_1203/judge; relative to the
#      project dir; absolute only with SEL_IN_CONTAINER=1); passed on to sel_judge.py;
#      SEL_IN_CONTAINER=1 run python3 directly (already inside the container, cwd SEL_WORKDIR); otherwise docker exec into
#      SEL_CONTAINER (default truth_dec) as SEL_USER (default 1000:1001) with project dir SEL_WORKDIR
#      (default /workspace/Truth_Decoupling).
# The programs run from the directory this script is in (Iteration_01/code/<dir>), so a mirror runs its own code.
# Chain total: after the lanes end, `sel_meter.py total` prints for every lane its ledger's confirmed spend PLUS holds
# (<JD>/billing/<batch>/ledger.json; a lane killed before its receipt counts the same way, never as zero; no ledger =
# nothing was ever reserved) and their sum.
# Exit 0 only if every lane wrote its DONE marker (<JD>/receipts/<batch>.DONE) and the total could be computed.
set -uo pipefail
[ $# -ge 1 ] || { echo "usage: sel_judge_chain.sh MANIFEST [MANIFEST ...]" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd) || exit 2
SELDIR=Iteration_01/code/$(basename "$HERE")
W=${SEL_WORKDIR:-/workspace/Truth_Decoupling}
C=${SEL_CONTAINER:-truth_dec}
U=${SEL_USER:-1000:1001}
JDIR=${SEL_JUDGE_DIR:-Iteration_01/results/sel_1203/judge}
if [ "${SEL_IN_CONTAINER:-0}" = 1 ]; then
  cd "$W" || exit 2
else
  case "$JDIR" in /*) echo "SEL_JUDGE_DIR must be relative to the project dir outside the container" >&2; exit 2 ;; esac
fi
[ -d Iteration_01 ] || { echo "run from the project dir (no Iteration_01 here)" >&2; exit 2; }
read -r -a EXTRA <<< "${SEL_JUDGE_ARGS:-}"
KEYARGS=()
[ -n "${SEL_KEY_FILE:-}" ] && KEYARGS+=(--key-file "$SEL_KEY_FILE")
[ -n "${SEL_CAP_CNY:-}" ] && KEYARGS+=(--cap-cny "$SEL_CAP_CNY")
LOGD=$JDIR/logs
mkdir -p "$LOGD" || exit 2
py() {   # python3 where the lanes run (container or here), with the judge output root passed on
  if [ "${SEL_IN_CONTAINER:-0}" = 1 ]; then
    SEL_JUDGE_DIR="$JDIR" python3 -I -B "$@"
  else
    docker exec -i -u "$U" -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -e SEL_JUDGE_DIR="$JDIR" -w "$W" "$C" \
      python3 -I -B "$@"
  fi
}
lane() {
  local m=$1 b
  b=$(basename "$m" .json)
  py "$SELDIR/sel_judge.py" --manifest "$m" ${KEYARGS[@]+"${KEYARGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} >> "$LOGD/chain_$b.log" 2>&1
}
PIDS=(); NAMES=()
for m in "$@"; do
  [ -e "$m" ] || { echo "no manifest $m" >&2; exit 2; }
  echo "$(TZ=Asia/Shanghai date '+%F %T') start lane $(basename "$m" .json); runner sha256 $( (sha256sum "$0" 2>/dev/null || shasum -a 256 "$0") | cut -c1-16); output root $JDIR" \
    >> "$LOGD/chain_$(basename "$m" .json).log"
  lane "$m" & PIDS+=($!); NAMES+=("$(basename "$m" .json)")
done
ok=1
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}" && [ -e "$JDIR/receipts/${NAMES[$i]}.DONE" ]; then
    echo "lane ${NAMES[$i]}: done"
  else
    echo "lane ${NAMES[$i]}: FAILED (see $LOGD/chain_${NAMES[$i]}.log)"; ok=0
  fi
done
py "$SELDIR/sel_meter.py" total "$JDIR" "${NAMES[@]}" || { echo "chain total could not be computed" >&2; ok=0; }
[ $ok = 1 ]
