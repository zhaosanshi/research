#!/bin/bash
# q27c_cut_1202.sh -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Coordinator 06:15 (owner's request): C34 strengths 0.5
# and 1 fail the TriviaQA screen, so their GSM8K 304 arms are not needed. This script
#   1. waits until the running ccap c34 GSM job has finished arm neutral:C34.w.m0.25 (log line "neutral:C34.w.m0.25: 304
#      items" and the output JSON parses with 304 rows);
#   2. stops that job by PID: the container python (PY), then, if still alive after its launcher's own cleanup, the
#      launcher bash (LAUNCH), its memory sampler subshell (SAMP) and the docker exec client (DEX); every PID is checked
#      against its expected command line before the signal; no pattern kill;
#   3. starts GSM8K 304 for strength 2 only: Q27C_TAG=c34 q27c_step2_1202.sh ccap 34 2 (the MMLU 1,000 file of tag c34
#      exists and is kept by the launcher; GSM arm neutral:C34.w.m2 into the same out dir; marker Q27C_S2_ccap_c34_DONE);
#   4. restarts the full-check chain q27c_full_1202.sh chain (it waits for that marker).
# usage (host, project dir): bash Iteration_01/diag/q27c_cut_1202.sh PY LAUNCH SAMP DEX      Log: q27c_cut_1202.log
cd /data/sanshizhao/Truth_Decoupling || exit 2
L=Iteration_01/logs/newsets_20261119; LOG=$L/q27c_cut_1202.log
PY=${1:?}; LAUNCH=${2:?}; SAMP=${3:?}; DEX=${4:?}
F=Iteration_01/capability/efull_1201/qwen3.8-27b/q27c_1202/gsm304_C34/b8/neutral--C34-w-m0-25-at-prompt.json
CLOG=$L/q27c_s2_ccap_c34_1202.log
say() { echo "$(TZ=Asia/Shanghai date '+%F %T') q27c cut: $*" >> $LOG; }
is() { tr '\0' ' ' < /proc/$1/cmdline 2>/dev/null | grep -q -- "$2"; }
stop() {  # stop PID PATTERN NAME: TERM if the PID still runs the expected command
  if is $1 "$2"; then kill $1 && say "TERM sent to $3 $1"; else say "$3 $1 already gone"; fi
}
say "start; launcher sha256 $(sha256sum $0 | cut -c1-16); PY $PY LAUNCH $LAUNCH SAMP $SAMP DEX $DEX"
is $PY "ns_positions.py prompt gen" || { say "PID $PY is not the GSM python; stop"; exit 1; }
is $LAUNCH "q27c_step2_1202.sh ccap 34" || { say "PID $LAUNCH is not the ccap launcher; stop"; exit 1; }
until grep -q "neutral:C34.w.m0.25: 304 items" $CLOG && python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if len(d["rows"]) == 304 else 1)' $F 2>/dev/null; do
  is $PY "ns_positions.py prompt gen" || { say "GSM python gone before arm 0.25 was complete; stop"; exit 1; }
  sleep 20
done
say "arm 0.25 complete: $(grep -a 'neutral:C34.w.m0.25: 304 items' $CLOG | tail -1); $F has 304 rows"
stop $PY "ns_positions.py prompt gen" "GSM python"
for i in $(seq 1 36); do is $LAUNCH "q27c_step2_1202.sh ccap 34" || break; sleep 5; done
stop $LAUNCH "q27c_step2_1202.sh ccap 34" "launcher"
stop $SAMP "q27c_step2_1202.sh ccap 34" "sampler subshell"
stop $DEX "docker exec" "docker exec client"
sleep 15
for p in $PY $LAUNCH $SAMP $DEX; do [ -e /proc/$p ] && say "still alive: $p $(tr '\0' ' ' < /proc/$p/cmdline | cut -c1-80)"; done
say "out dir now: $(ls Iteration_01/capability/efull_1201/qwen3.8-27b/q27c_1202/gsm304_C34/b8/ | tr '\n' ' ')"
say "launcher log tail: $(grep 'q27c s2' $CLOG | tail -2 | tr '\n' ' ')"
Q27C_TAG=c34 nohup setsid bash Iteration_01/diag/q27c_step2_1202.sh ccap 34 2 > /dev/null 2>&1 < /dev/null &
say "started ccap 34 2 (strength 2 GSM8K 304)"
sleep 5
[ -d $L/.q27c_full ] && say "chain lock dir present; chain not restarted" || {
  nohup setsid bash Iteration_01/diag/q27c_full_1202.sh chain > $L/q27c_full_1202.out 2>&1 < /dev/null &
  say "restarted full-check chain"; }
