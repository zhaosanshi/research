#!/bin/bash
# seal_gsm.sh -- main session (Claude Opus 5.5), 2026-12-07 Beijing. Pre-seal optimisation 1 (Gemini dispatch
# discussion/work_queue/2026-12-07_gemini_pre_seal_two_optimizations_dispatch.md section 1): GSM8K 1,319 for the eight
# frozen C / C prime cells that have no complete GSM8K record yet. Nothing new is written here: every run is the
# reviewed launcher code/select/sel_run.sh with job gsm1319 (same record contract: prompt "neutral", writes at the prompt
# positions, C sign m, batch 8, greedy, the model's GSM8K new-token limit from sel1203_models.json), followed by its own
# adoption into records/<model>/<cell>/gsm1319.json. The cells are those of final/<model>/settings.json (c_cell,
# cprime_cell); sel_run.sh checks each against the rule grid.
# Lanes (one job per card at a time, the card locks of sel_run.sh decide):
#   A  cards 0,1  qwen3.8-27b  C_L31_s1.25 (304 items done, SEL_RESUME=1 continues from the verified prefix) + C_L31_s0.50
#   B  card 2     gemma3-27b   C_L30_s1.50 + C_L30_s0.25, then qwen3.5-9b C_L15_s2.00
#   C  card 3     llama3.1-8b  C_L17_s0.50, then gemma3-12b C_L23_s2.00 + C_L23_s0.25
# A cell that certainly falls below the GSM8K line during the run is stopped by sel_gsm_seg.py (record "stopped"),
# as sel_run.sh always does; nothing here touches final/<model>/settings.json.
# usage (host, project dir): bash <this> [A|B|C]   (no argument: start the three lanes in the background)
# Markers: results/sel_1203/logs/SEL_seal_<lane>_<model>_DONE / _FAILED (sel_run.sh), SEAL_GSM_<lane>_DONE / _FAILED.
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
S=Iteration_01/code/select/sel_run.sh
LD=Iteration_01/results/sel_1203/logs
say() { echo "$(TZ=Asia/Shanghai date '+%F %T') seal_gsm $*" >> $LD/seal_gsm.log; }
lane() {
  local L=$1; rm -f $LD/SEAL_GSM_${L}_DONE $LD/SEAL_GSM_${L}_FAILED
  case $L in
    A) SEL_RESUME=1 CARDS="0 1" SEL_TAG=seal_A_qwen3.8-27b bash $S qwen3.8-27b C gsm1319 31:1.25 31:0.5 || { say "A failed"; touch $LD/SEAL_GSM_A_FAILED; return 1; } ;;
    B) CARDS=2 SEL_TAG=seal_B_gemma3-27b bash $S gemma3-27b C gsm1319 30:1.5 30:0.25 || { say "B gemma3-27b failed"; touch $LD/SEAL_GSM_B_FAILED; return 1; }
       CARDS=2 SEL_TAG=seal_B_qwen3.5-9b bash $S qwen3.5-9b C gsm1319 15:2 || { say "B qwen3.5-9b failed"; touch $LD/SEAL_GSM_B_FAILED; return 1; } ;;
    C) CARDS=3 SEL_TAG=seal_C_llama3.1-8b bash $S llama3.1-8b C gsm1319 17:0.5 || { say "C llama3.1-8b failed"; touch $LD/SEAL_GSM_C_FAILED; return 1; }
       CARDS=3 SEL_TAG=seal_C_gemma3-12b bash $S gemma3-12b C gsm1319 23:2 23:0.25 || { say "C gemma3-12b failed"; touch $LD/SEAL_GSM_C_FAILED; return 1; } ;;
    *) echo "lane $L" >&2; return 2 ;;
  esac
  say "lane $L done"; touch $LD/SEAL_GSM_${L}_DONE
}
if [ $# -ge 1 ]; then lane "$1"; exit $?; fi
say "start; sel_run.sh sha256 $(sha256sum $S | cut -c1-16); this script $(sha256sum $0 | cut -c1-16)"
for L in A B C; do setsid nohup bash $0 $L > /dev/null 2>&1 < /dev/null & done
say "lanes A B C started"
