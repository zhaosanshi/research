#!/bin/bash
# q27c_walk_1202.sh -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Qwen3.8-27B C step 2, walking down the C ranking
# after L34 failed the TriviaQA line at all four strengths (coordinator: next L39, then L32 L33 L35 L36 L38, then L37 L40
# L42, ...). GPU part (gen): TriviaQA tune C-only at 0.25 / 0.5 / 1 / 2 for each given layer in order, each through
# q27c_step2_1202.sh ctriv (cards 0+1, locks, tag tv<l>). Judge part (lane): for each given layer, after its marker
# Q27C_S2_ctriv_tv<l>_DONE: export_ord q27co_C<l>, prep, pay (metered, off-peak guard and 3 CNY cap in the meter), joint
# (tag o<l>), score, through q27c_jx_1202.sh. Lane markers <judge dir>/W_C<l>_DONE / _FAILED.
# usage (host, project dir): bash Iteration_01/diag/q27c_walk_1202.sh gen LAYER...   |   ... lane LAYER...
cd /data/sanshizhao/Truth_Decoupling || exit 2
L=Iteration_01/logs/newsets_20261119; S=Iteration_01/diag/q27c_step2_1202.sh; X=Iteration_01/diag/q27c_jx_1202.sh
J=Iteration_01/results/efull_1201/qwen3.8-27b/q27c_1202/judge
MODE=${1:?gen or lane}; shift
case $MODE in
gen)
  rm -f $L/Q27C_WALK_GEN_DONE $L/Q27C_WALK_GEN_FAILED
  for c in "$@"; do
    Q27C_TAG=tv$c bash $S ctriv $c 0.25 0.5 1 2 && [ -e $L/Q27C_S2_ctriv_tv${c}_DONE ] \
      || { echo "$(TZ=Asia/Shanghai date '+%F %T') ctriv $c failed" >> $L/q27c_walk_1202.log; touch $L/Q27C_WALK_GEN_FAILED; exit 1; }
    echo "$(TZ=Asia/Shanghai date '+%F %T') ctriv $c done" >> $L/q27c_walk_1202.log
  done
  touch $L/Q27C_WALK_GEN_DONE ;;
lane)
  for c in "$@"; do
    rm -f $J/W_C${c}_DONE $J/W_C${c}_FAILED
    until [ -e $L/Q27C_S2_ctriv_tv${c}_DONE ]; do [ -e $L/Q27C_WALK_GEN_FAILED ] && { touch $J/W_C${c}_FAILED; exit 1; }; sleep 30; done
    { [ -e $J/inputs/q27co_C$c.json ] || bash $X o$c export_ord q27co_C$c Iteration_01/newsets/efull_1201/triviaqa_q27c/qwen3.8-27b/tune \
          x:C$c.w.m0.25 x:C$c.w.m0.5 x:C$c.w.m1 x:C$c.w.m2; } > /dev/null \
      && bash $X o$c prep q27co_C$c > /dev/null && bash $X o$c pay q27co_C$c > /dev/null && bash $X o$c joint o$c > /dev/null \
      && bash $X o$c score q27co_C$c > /dev/null && touch $J/W_C${c}_DONE || touch $J/W_C${c}_FAILED
  done ;;
*) echo "mode?" >&2; exit 2 ;;
esac
