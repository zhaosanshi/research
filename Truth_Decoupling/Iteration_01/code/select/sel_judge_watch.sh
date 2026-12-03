#!/bin/bash
# sel_judge_watch.sh -- sel1203 executor B2 (Claude Opus 5.5), 2026-12-03 Beijing. Watcher for the judging side (GPT):
# started once, it grades every new batch manifest that appears in Iteration_01/results/sel_1203/judge/requests/, so the
# walk down the queue does not wait for a person each round. Each batch is run by sel_judge_chain.sh (sel_judge.py does
# the work: cache reuse, meter, cap per batch, off-peak waiting, receipt, DONE / FAILED marker).
#
# Loop, every SEL_WATCH_SLEEP seconds (default 120): list requests/*.json in name order; skip a batch that has
# receipts/<batch>.DONE or .FAILED or an active lock dir locks/<batch>.lock; start the next one (one at a time;
# SEL_WATCH_LANES allows more side by side). A FAILED batch is never retried automatically (to retry: remove its
# .FAILED marker by hand). A lane that ends without DONE and without FAILED (e.g. killed) gets a .FAILED marker written
# by the watcher, so it is not retried either.
#
# env:
#   SEL_KEY_FILE        DeepSeek key file as the container sees it (passed through; never opened or printed here)
#   SEL_CAP_CNY         cap per batch (passed to sel_judge.py --cap-cny)
#   SEL_TOTAL_CAP_CNY   required in paid mode: before a batch starts, (cost recorded in the receipts of the batches this
#                       watcher run started) + SEL_CAP_CNY x (running lanes + 1) must not exceed it; otherwise no new
#                       batch starts, the log says so, and the watcher exits 3 once running lanes have ended
#   SEL_JUDGE_ARGS      extra sel_judge.py arguments for every batch; with "--cache-only" no key and no caps are needed
#   SEL_WATCH_SLEEP     seconds between scans (default 120); SEL_WATCH_LANES lanes at once (default 1)
#   SEL_IN_CONTAINER / SEL_CONTAINER / SEL_USER / SEL_WORKDIR   as sel_judge_chain.sh
# Stop:
#   touch Iteration_01/results/sel_1203/judge/WATCH_STOP   no new batch starts; the watcher exits 0 when running lanes
#                                                          have ended (remove the file before the next start)
#   kill -TERM <pid in Iteration_01/results/sel_1203/judge/watch.lock/pid>   same as WATCH_STOP
#   Neither stops a lane that is already running. To abort a running lane, stop its python process INSIDE the
#   container by PID (killing the host-side docker exec does not stop it):
#     docker exec truth_dec ps -eo pid,args | grep "[s]el_judge.py --manifest .*<batch>"
#     docker exec truth_dec kill -TERM <pid>
#   the lane then ends without DONE and the watcher marks the batch FAILED.
# Single instance: lock dir Iteration_01/results/sel_1203/judge/watch.lock. Log (Beijing time):
# Iteration_01/results/sel_1203/judge/logs/watch.log; batches started by this run: logs/watch_run_<id>.batches.
# usage (host, from anywhere):
#   SEL_KEY_FILE=<key file> SEL_CAP_CNY=<cap per batch> SEL_TOTAL_CAP_CNY=<total> \
#     nohup bash Iteration_01/code/select/sel_judge_watch.sh > /dev/null 2>&1 &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd) || exit 2
cd "$HERE/../../.." || exit 2
export TZ=Asia/Shanghai
J=Iteration_01/results/sel_1203/judge
REQ=$J/requests
LOG=$J/logs/watch.log
SLEEP=${SEL_WATCH_SLEEP:-120}
LANES=${SEL_WATCH_LANES:-1}
mkdir -p "$J/logs" "$J/locks" "$J/receipts" "$REQ" || exit 2
say() { echo "$(date '+%F %T') [watch $$] $*" >> "$LOG"; }
[[ $SLEEP =~ ^[0-9]+$ ]] && [[ $LANES =~ ^[1-9][0-9]*$ ]] || { echo "SEL_WATCH_SLEEP / SEL_WATCH_LANES must be integers" >&2; exit 2; }
LOCK=$J/watch.lock
mkdir "$LOCK" 2>/dev/null || { echo "another watcher holds $LOCK (pid $(cat "$LOCK/pid" 2>/dev/null))" >&2; exit 2; }
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT
STOP=0
trap 'STOP=1; say "signal: no new batch will start"' TERM INT
CACHE_ONLY=0
case " ${SEL_JUDGE_ARGS:-} " in *" --cache-only "*) CACHE_ONLY=1 ;; esac
if [ $CACHE_ONLY = 0 ]; then
  for v in SEL_KEY_FILE SEL_CAP_CNY SEL_TOTAL_CAP_CNY; do
    [ -n "${!v:-}" ] || { say "refusing to start: $v is required in paid mode"; echo "$v is required in paid mode" >&2; exit 2; }
  done
fi
RUNID=$(date '+%Y%m%d_%H%M%S')_$$
STARTED=$J/logs/watch_run_$RUNID.batches
: > "$STARTED" || exit 2
say "start; mode $([ $CACHE_ONLY = 1 ] && echo cache-only || echo paid); key file argument given: $([ -n "${SEL_KEY_FILE:-}" ] && echo yes || echo no); cap per batch ${SEL_CAP_CNY:-none}; total cap ${SEL_TOTAL_CAP_CNY:-none}; lanes $LANES; sleep $SLEEP s; watcher sha256 $(sha256sum "$0" | cut -c1-16)"

spent() {   # cost (confirmed + held CNY) recorded in the receipts of the batches this run started
  python3 -I -B -c '
import json, sys
tot = 0.0
for b in open(sys.argv[1]).read().split():
    try:
        c = json.load(open("%s/receipts/%s.json" % (sys.argv[2], b)))["cost_cny"]
        tot += float(c["confirmed"]) + float(c["held"])
    except (OSError, ValueError, KeyError):
        pass
print("%.6f" % tot)' "$STARTED" "$J"
}
over_total() {   # $1 running lanes; true when spent + cap x (running + 1) > total
  python3 -I -B -c 'import sys; s, cap, n, tot = map(float, sys.argv[1:]); sys.exit(0 if s + cap * (n + 1) > tot else 1)' \
    "$(spent)" "$SEL_CAP_CNY" "$1" "$SEL_TOTAL_CAP_CNY"
}

declare -A PID=()
reap() {
  local b rc
  for b in "${!PID[@]}"; do
    kill -0 "${PID[$b]}" 2>/dev/null && continue
    wait "${PID[$b]}"; rc=$?
    if [ ! -e "$J/receipts/$b.DONE" ] && [ ! -e "$J/receipts/$b.FAILED" ]; then
      echo "lane ended without DONE (chain exit $rc; killed?), marked by the watcher" > "$J/receipts/$b.FAILED"
    fi
    say "batch $b ended: $([ -e "$J/receipts/$b.DONE" ] && echo DONE || echo FAILED) (chain exit $rc); spent so far $(spent) CNY"
    rmdir "$J/locks/$b.lock" 2>/dev/null || rm -rf "$J/locks/$b.lock"
    unset "PID[$b]"
  done
}
CAPPED=0
declare -A NOTED=()
while :; do
  reap
  if [ -e "$J/WATCH_STOP" ] || [ $STOP = 1 ] || [ $CAPPED = 1 ]; then
    if [ ${#PID[@]} = 0 ]; then
      if [ $CAPPED = 1 ]; then say "stopped: total cap reached"; exit 3; fi
      say "stopped ($([ $STOP = 1 ] && echo signal || echo WATCH_STOP)); no lane running"; exit 0
    fi
  else
    for f in $(ls "$REQ"/*.json 2>/dev/null | sort); do
      [ ${#PID[@]} -ge "$LANES" ] && break
      b=$(basename "$f" .json)
      [ -e "$J/receipts/$b.DONE" ] || [ -e "$J/receipts/$b.FAILED" ] && continue
      [ -n "${PID[$b]:-}" ] && continue
      if [ -e "$J/locks/$b.lock" ]; then
        [ -n "${NOTED[$b]:-}" ] || { say "skip $b: lock dir $J/locks/$b.lock exists (active, or left by a stopped watcher)"; NOTED[$b]=1; }
        continue
      fi
      if [ $CACHE_ONLY = 0 ] && over_total "${#PID[@]}"; then
        say "refusing to start $b: spent $(spent) + cap $SEL_CAP_CNY x $(( ${#PID[@]} + 1 )) would pass the total $SEL_TOTAL_CAP_CNY CNY"
        CAPPED=1; break
      fi
      mkdir "$J/locks/$b.lock" 2>/dev/null || continue
      echo "$b" >> "$STARTED"
      say "start batch $b"
      bash "$HERE/sel_judge_chain.sh" "$f" >> "$LOG" 2>&1 &
      PID[$b]=$!
    done
  fi
  for ((i = 0; i < SLEEP; i++)); do
    sleep 1
    [ $STOP = 1 ] && break
    [ -e "$J/WATCH_STOP" ] && break
    for b in "${!PID[@]}"; do kill -0 "${PID[$b]}" 2>/dev/null || break 2; done
  done
done
