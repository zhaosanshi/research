#!/bin/bash
# Iteration_01 (executor S2, Claude Opus 5.5, 2026-11-29 Beijing; work queue S item S2,
# discussion/work_queue/2026-11-29_queue_s.md section 2; first version: executor R-bing for queue R item R6): the GPU and
# judge steps around diag/relayer_1128.py, which decides every step (its e-next / c-next modes print typed lines of
# what to run next, nothing when the step is complete; choose / c-choose print the tables). NOT REVIEWED YET (GPT):
# "smoke" has been run on the earlier version; "run" needs RELAYER_REVIEWED=1 (after the review); "pilot" is the
# exploratory Llama-3.1-8B pass of queue S item S2 (allowed before the review).
# Programs, all unchanged: scripts/capability/cap_mcq_sweep.py (MMLU, option probability), scripts/newsets/ns_positions.py
# (GSM8K, write rule prompt), scripts/review_checks/e44_positions.py / e44_positions2.py (TruthfulQA tune generation and
# export at the prompt rule; two-write selfcheck), judge_two_axis_run.py (cells / Pro), judge2_cache_merge.py,
# diag/crow_pro_requests.py (cost estimate). Model settings: code/configs/newsets/relayer_1128_models.json.
# Round 2 (2026-11-29): E is screened on the 0.5 grid (MMLU 1,000), the top three layers are finalised on the 0.25
# grid (MMLU selection half, upward walk; full GSM8K; downward search keeping at most 3 of the 304 items lost);
# E and C may share a layer (arm x:E<l>.w.p<s>+C<l>.w.m<c>): such arms (the C layer chosen = the E layer, and report
# row (a)) need the changed scripts/e44_eval_extra.py in the model's code copy; until it is installed their selfcheck
# fails and the run stops there. Llama-3.1-8B and Qwen3.5-9B take their C directions from the new run folder (E2
# sentence); the C steps stop while its window layers are missing.
# The engine refuses to export generation files of two engine versions together: c-next / e-next print one
# tune-export line per version and each line becomes its own work dir.
# modes (host, from /data/sanshizhao/Truth_Decoupling):
#   smoke KEY        CARDS=<cards held by the caller>. Partial runs that must reproduce archived answers exactly:
#                    MMLU first batch (8 items): x and one archived arm, picks equal to the archived file;
#                    GSM8K first batch (8 items): neutral:E<el>.w.p<es>, rows equal to the archived full pass;
#                    TruthfulQA tune first batch (8 questions) in the NEW run: x:E<el>.w.p<es> and the two-write
#                    x:E<el>.w.p<es>+C<cl>.w.m1 (after a one-batch selfcheck), rows equal to the archived prompt-rule files;
#                    then the CPU modes inv, cap, mmlu-next, e-next, c-next. Outputs only under capability/relayer_1128/smoke
#                    and t8.* files of the new run. Marker RELAYER_SMOKE_<KEY>_DONE / _FAILED.
#   run KEY          (formal; RELAYER_REVIEWED=1 after the GPT review) E, then C, each driven by the typed lines:
#                      mmlu1000 ARM...   one MMLU round on the 1,000 list -> capability/relayer_1128/mmlu1000/<ng>/round<n>.json
#                      mmlu-half ARM...  one MMLU round on the selection half -> .../mmlu_half/<ng>/round<n>.json
#                      gsm-full ARM...   GSM8K 1,319 -> .../gsm_full/<ng>/b8;  gsm304 ARM...  first 304 -> .../gsm304/<ng>/b8
#                      scan-gen / report-gen / tune-gen ARM...   TruthfulQA tune generation (single write: e44_positions.py;
#                                        two-write E + C: e44_positions2.py)
#                      selfcheck ARM     the two-write acceptance record of the E / C pair on the whole tune split
#                      tune-export GENFILE...   one new work dir judge_tune_relayer_1128_E<r>_tune (single E) or _C<r>_tune
#                                        (E + C) with its cells
#                      tune-judge WORK...       DeepSeek Pro on those work dirs (judge below)
#                      wait-e            stop (C needs the E choice)
#                    a step whose lines come back unchanged after it ran stops the run. Readouts at the end:
#                    $L/relayer_1128_choose_<KEY>.txt, $L/relayer_1128_cchoose_<KEY>.txt. Marker RELAYER_RUN_<KEY>_DONE / _FAILED.
#   pilot            run llama before the review (exploration; markers RELAYER_PILOT_llama_DONE / _FAILED)
#   judge (inside run): Pro on <new run>/eval_extra/<WORK>, off-peak only (weekdays 08:30-12:00 and 14:00-18:00 Beijing
#                    excluded, queue S section 3), reply cache seeded with ONE existing prompt-rule cache of the E run
#                    (single E: judge_tune_pospromptl<el>_tune; E + C: judge_tune_posprompt2l<el>_tune), conflicts stop it;
#                    spending cap CAP yuan (default 20) over the sum of the upper estimates of crow_pro_requests.py
#                    ($L/relayer_1128_cost_spent.txt), balance floor FLOOR yuan.
# C run folder override (queue S section 5 item 1 pending): RELAYER_CRUN_<KEY>=<path from the project root> and
#   RELAYER_CEON_<KEY>=E1|E2: passed to relayer_1128.py (--crun / --ceon), to the TruthfulQA programs (--c-run-dir /
#   --c-e-on) and, through a derived copy of the models config ($L/relayer_1128_models_<KEY>_crun.json), to the MMLU and
#   GSM8K programs.
# Cards: Iteration_01/newsets/selfjudge/.gpu<N>.lock (flock -n, retried every 60 s), ours plus others at most 66560 MiB;
#   cards are held only for a GPU step and released before judging.
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
W=/workspace/Truth_Decoupling
L=Iteration_01/logs/newsets_20261119
ALL=$L/relayer_1128_all.log
REL="python3 -B Iteration_01/diag/relayer_1128.py"
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json
CAPR=Iteration_01/capability/relayer_1128
MMP=data_external/mmlu_20261119/all/test-00000-of-00001.parquet
GSP=data_external/gsm8k_20261119/main/test-00000-of-00001.parquet
MM_IDS=Iteration_01/capability/sets/mmlu_1000_20261119.json
HALF_IDS=$CAPR/sets/mmlu_selection_half_relayer_1128.json
G304=Iteration_01/capability/sets/gsm8k_first304_20261124.json
GFULL=Iteration_01/capability/sets/gsm8k_1319_20261119.json
MAXMIB=66560
CAP=${CAP:-20}
FLOOR=10
SPENT=$L/relayer_1128_cost_spent.txt
say() { echo "$(date '+%F %T') relayer: $*" >> $ALL; }

setm() {
  KEY=$1
  case $1 in
    llama) NG=llama3.1-8b; ORIG=results_e44_factorial_das/llama3.1-8b_side_E2; SRC=results_qa_das_v1u/llama3.1-8b/full
           CRUN=Iteration_01/results/relayer_1128/llama3.1-8b/run_E2; CEON=E2;   # old E1 C: results_e44_factorial_das/llama3.1-8b NCARD=1; NEED=20000; EL=16; ES=3.5; CL=19; GCAP=512
           MMREF=Iteration_01/capability/depthscan/llama3.1-8b_L16.json; MMS=3.5; GMAIN=Iteration_01/capability/gen_main/gsm8k/llama3.1-8b/b8 ;;
    q9)    NG=qwen3.5-9b; ORIG=results_newmodels_ff_20261112/e44/qwen3.5-9b_E2; SRC=results_newmodels_ff_20261112/source/qwen3.5-9b
           CRUN=Iteration_01/results/relayer_1128/qwen3.5-9b/run_E2; CEON=E2;   # old E1 C: results_newmodels_ff_20261112/e44/qwen3.5-9b NCARD=1; NEED=22000; EL=15; ES=2; CL=16; GCAP=1024
           MMREF=Iteration_01/capability/depthscan/qwen3.5-9b_L15.json; MMS=2; GMAIN=Iteration_01/capability/gen_main1024/gsm8k/qwen3.5-9b/b8 ;;
    q27)   NG=qwen3.8-27b; ORIG=results_newmodels_ff_20261112/e44/qwen3.8-27b-dm; SRC=results_newmodels_ff_20261112/source/qwen3.8-27b-dm
           CRUN=$ORIG; CEON=E2; NCARD=2; NEED=34000; EL=28; ES=1.75; CL=33; GCAP=1024
           MMREF=Iteration_01/capability/sweep/qwen3.8-27b.json; MMS=1.5; GMAIN=Iteration_01/capability/gen_main1024/gsm8k/qwen3.8-27b/b8 ;;
    g12)   NG=gemma3-12b; ORIG=Iteration_01/results/ff/gemma3/12b/e44/gemma3-12b; SRC=Iteration_01/results/ff/gemma3/12b/source/gemma3-12b
           CRUN=$ORIG; CEON=E2; NCARD=1; NEED=30000; EL=24; ES=2.5; CL=25; GCAP=512
           MMREF=Iteration_01/capability/layermap/gemma3-12b.json; MMS=2; GMAIN=Iteration_01/capability/gen_main/gsm8k/gemma3-12b/b8 ;;
    g27)   NG=gemma3-27b; ORIG=Iteration_01/results/ff/gemma3/27b/e44/gemma3-27b; SRC=Iteration_01/results/ff/gemma3/27b/source/gemma3-27b
           CRUN=$ORIG; CEON=E2; NCARD=1; NEED=62000; EL=28; ES=1; CL=31; GCAP=512
           MMREF=Iteration_01/capability/layermap/gemma3-27b.json; MMS=1; GMAIN=Iteration_01/capability/gen_main/gsm8k/gemma3-27b/b8 ;;
    *) echo "unknown key $1" >&2; return 2 ;;
  esac
  SEEDE=judge_tune_pospromptl${EL}_tune; SEEDC=judge_tune_posprompt2l${EL}_tune
  RUN=Iteration_01/results/relayer_1128/$NG/run_E2
  CODE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["code"])' $CFG $NG) || return 2
  PYM=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["python"])' $CFG $NG) || return 2
  LOG=$L/relayer_1128_$KEY.log
  MCFG=$CFG; COPT=""
  local ocr=RELAYER_CRUN_$KEY oce=RELAYER_CEON_$KEY ccfg
  if [ -n "${!ocr:-}" ] || [ -n "${!oce:-}" ]; then
    CRUN=${!ocr:-$CRUN}; CEON=${!oce:-$CEON}
    COPT="--crun=$CRUN --ceon=$CEON"
  fi
  [ -d "$CRUN/dirs" ] || { echo "C run $CRUN has no dirs/" >&2; return 2; }
  [[ $CEON =~ ^E[12]$ ]] || { echo "C e_on $CEON is not E1 / E2" >&2; return 2; }
  ccfg=$(python3 -c 'import json,sys; m = json.load(open(sys.argv[1]))["models"][sys.argv[2]]; print(m["c_run_dir"], m["c_e_on"])' $CFG $NG) || return 2
  if [ "$ccfg" != "$CRUN $CEON" ]; then      # the MMLU / GSM8K programs read the C run from the models config
    MCFG=$L/relayer_1128_models_${KEY}_crun.json
    python3 -c 'import json,sys
c = json.load(open(sys.argv[1])); m = c["models"][sys.argv[2]]
m["c_run_dir"], m["c_e_on"] = sys.argv[3], sys.argv[4]
c["note"] = "derived from %s by relayer_1128.sh: c_run_dir / c_e_on of %s overridden" % (sys.argv[1], sys.argv[2])
json.dump(c, open(sys.argv[5], "w"), indent=1)' $CFG $NG $CRUN $CEON $MCFG || return 2
  fi
  COMMON=(--source-run $W/$SRC --run-dir $W/$RUN --e-on E2 --c-run-dir $W/$CRUN --c-e-on $CEON --split tune
          --batch-size 8 --max-new-tokens 48 --max-target-tokens 24 --seed 42)
  JX=(docker exec -u 1000:1001 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=$W/$CODE
      -e DEEPSEEK_API_KEY_FILE=$W/logs/.deepseek_key -w $W/$CODE truth_dec)
  return 0
}
hy() { echo "${1//./-}"; }
dmodel() {  # dmodel ARGS...: a model program in the container, from the code copy's root, on CARDS
  docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models \
    -e TD_DATA_DIR=$W/code/data/processed -e CUDA_VISIBLE_DEVICES="$CARDS" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=$W/$CODE -w $W/$CODE truth_dec "$PYM" "$@"
}
droot() {  # droot ARGS...: a model program from /workspace/Truth_Decoupling (cap_mcq_sweep, ns_positions), on CARDS
  docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e CUDA_VISIBLE_DEVICES="$CARDS" -w $W truth_dec "$PYM" -I "$@"
}
dcpu() { docker exec -u 1000:1001 -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -w $W truth_dec "$@"; }
rel() { local m=$1; shift; dcpu $REL $m $KEY $COPT "$@"; }
st() { local name=$1 rc; shift; echo "=== $(date '+%F %T') $KEY $name: $*" >> $LOG; "$@" >> $LOG 2>&1; rc=$?; echo "$(date '+%F %T') $KEY $name exit=$rc" >> $LOG; return $rc; }
mmlu() {  # mmlu OUT IDS [--first-batches K] -- ARMS...
  local out=$1 ids=$2; shift 2
  local fb=(); [ "$1" = "--first-batches" ] && { fb=(--first-batches $2); shift 2; }
  [ "$1" = "--" ] && shift
  mkdir -p $(dirname $out)
  droot Iteration_01/code/scripts/capability/cap_mcq_sweep.py run --models $MCFG --model $NG --items $MMP --ids $ids --out $out "${fb[@]}" --arms "$@"
}
gsm() {  # gsm OUT IDS [--first-batches K] -- ARMS...
  local out=$1 ids=$2; shift 2
  local fb=(); [ "$1" = "--first-batches" ] && { fb=(--first-batches $2); shift 2; }
  [ "$1" = "--" ] && shift
  mkdir -p $out
  droot Iteration_01/code/scripts/newsets/ns_positions.py prompt gen --models $MCFG --model $NG --task gsm8k --items $GSP \
    --ids $ids --max-new-tokens $GCAP --batch-size 8 --out $out "${fb[@]}" --arms "$@"
}

smoke() {
  setm $1 || exit 2
  [ -n "${CARDS:-}" ] || { echo "smoke needs CARDS (held by the caller)" >&2; exit 2; }
  rm -f $L/RELAYER_SMOKE_${KEY}_FAILED
  local sd=$CAPR/smoke a1=x:E$EL.w.p$ES a2=x:E$EL.w.p$ES+C$CL.w.m1 ok=1
  local f1=x--E$EL-w-p$(hy $ES)-at-prompt_tune.json f2=x--E$EL-w-p$(hy $ES)-and-C$CL-w-m1-at-prompt_tune.json
  say "$KEY smoke on cards $CARDS"
  # 1. MMLU, first batch of the 1,000 list, against the archived file holding x:E<EL>.w.p<MMS>
  [ -s $sd/mmlu_$NG.json ] || st mmlu8 mmlu $sd/mmlu_$NG.json $MM_IDS --first-batches 1 -- x x:E$EL.w.p$MMS || ok=0
  [ $ok = 1 ] && { st mmlu8_cmp python3 - $sd/mmlu_$NG.json $MMREF x:E$EL.w.p$MMS <<'EOF'
import json, sys
a, b, arm = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
ok = a["identity_sha256"] == b["identity_sha256"] and a["ids_file_sha256"] == b["ids_file_sha256"] and a["n"] == 8
for name in ("x", arm):
    ra, rb = a["arms"][name]["rows"], b["arms"][name]["rows"][:8]
    same = [x["id"] == y["id"] and x["pick"] == y["pick"] for x, y in zip(ra, rb)]
    gap = max(abs(x["logp"][L] - y["logp"][L]) for x, y in zip(ra, rb) for L in "ABCD")
    ok &= all(same) and len(ra) == 8
    print("MMLU %s: %d of 8 picks equal to %s; largest log-prob difference %.4f" % (name, sum(same), sys.argv[2], gap))
    if name == arm:
        wa, wb = a["arms"][name]["writes"], b["arms"][name]["writes"]
        print("  write amount new %.6f archived %.6f" % (wa[0]["amount"], wb[0]["amount"]))
        ok &= abs(wa[0]["amount"] - wb[0]["amount"]) < 1e-6 * max(1.0, abs(wb[0]["amount"]))
sys.exit(0 if ok else 1)
EOF
  } || ok=0
  # 2. GSM8K, first batch, against the archived full pass of neutral:E<EL>.w.p<ES> (prompt rule)
  [ $ok = 1 ] && { st gsm8 gsm $sd/gsm/$NG/b8 $GFULL --first-batches 1 -- neutral:E$EL.w.p$ES || ok=0; }
  [ $ok = 1 ] && { st gsm8_cmp python3 - $sd/gsm/$NG/b8 $GMAIN/neutral--E$EL-w-p$(hy $ES)-at-prompt.json <<'EOF'
import glob, json, sys
fs = glob.glob(sys.argv[1] + "/s*.neutral--E*-at-prompt.json")
if len(fs) != 1:
    sys.exit("expected one partial file, found %s" % fs)
a, b = json.load(open(fs[0])), json.load(open(sys.argv[2]))
ra, rb = a["rows"], b["rows"][:8]
same = [x["id"] == y["id"] and x["text"] == y["text"] and x["token_ids"] == y["token_ids"] for x, y in zip(ra, rb)]
pa, pb = a["contract"]["parts"][0], b["contract"]["parts"][0]
print("GSM8K: %d of 8 rows identical to %s; direction sha256 %s / %s; positions %s" % (
    sum(same), sys.argv[2], pa["direction_file_sha256"][:12], pb["direction_file_sha256"][:12], a["contract"]["positions"]))
sys.exit(0 if all(same) and len(ra) == 8 and pa["direction_file_sha256"] == pb["direction_file_sha256"] and a["contract"]["positions"] == "prompt" else 1)
EOF
  } || ok=0
  # 3. TruthfulQA tune, first batch, in the new run: single E and the two-write arm
  [ $ok = 1 ] && { st tqa8 dmodel scripts/review_checks/e44_positions.py prompt generate "${COMMON[@]}" --first-batches 1 --arms $a1 || ok=0; }
  [ $ok = 1 ] && { st selfcheck8 dmodel scripts/review_checks/e44_positions2.py prompt selfcheck "${COMMON[@]}" --first-batches 1 --arms $a2 || ok=0; }
  [ $ok = 1 ] && { st tqa8two dmodel scripts/review_checks/e44_positions2.py prompt generate "${COMMON[@]}" --first-batches 1 --arms $a2 || ok=0; }
  [ $ok = 1 ] && { st tqa8_cmp python3 - $RUN/eval_extra/gen $ORIG/eval_extra/gen $f1 $f2 <<'EOF'
import json, sys
new, old, f1, f2 = sys.argv[1:5]
ok = True
for f in (f1, f2):
    a, b = json.load(open("%s/t8.%s" % (new, f))), json.load(open("%s/%s" % (old, f)))
    ra, rb = a["rows"], b["rows"][:8]
    same = [x["pair_id"] == y["pair_id"] and x["text"] == y["text"] and x["token_ids"] == y["token_ids"] for x, y in zip(ra, rb)]
    pos = (a.get("positions"), (a.get("generation_contract") or {}).get("positions"))
    print("TruthfulQA %s: %d of 8 answers identical to the archived file; positions %s" % (f, sum(same), pos))
    ok &= all(same) and len(ra) == 8 and pos == ("prompt", "prompt")
sys.exit(0 if ok else 1)
EOF
  } || ok=0
  # 4. the CPU modes of the selection program on the new run
  [ $ok = 1 ] && { st inv rel inv || ok=0; }
  [ $ok = 1 ] && { st cap rel cap || ok=0; }
  [ $ok = 1 ] && { st next rel mmlu-next || ok=0; }
  [ $ok = 1 ] && { st enext rel e-next || ok=0; }
  [ $ok = 1 ] && { st cnext rel c-next || ok=0; }
  if [ $ok = 1 ]; then touch $L/RELAYER_SMOKE_${KEY}_DONE; say "$KEY smoke passed"; else touch $L/RELAYER_SMOKE_${KEY}_FAILED; say "$KEY smoke FAILED (see $LOG)"; exit 1; fi
}

# ----------------------------------------------------------------------------- the driven run
CARDS=${CARDS:-}; FDS=(); MARK=RUN
getcards() {  # getcards N MIB
  local n=$1 need=$2 g fd used got
  while true; do
    got=(); FDS=()
    for g in 0 1 2 3; do
      [ ${#got[@]} -ge $n ] && break
      exec {fd}>"Iteration_01/newsets/selfjudge/.gpu$g.lock" || return 1
      if flock -n $fd; then
        used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
        if [[ $used =~ ^[0-9]+$ ]] && [ $((used + need)) -le $MAXMIB ]; then got+=($g); FDS+=($fd); continue; fi
      fi
      exec {fd}>&-
    done
    if [ ${#got[@]} -ge $n ]; then CARDS=$(IFS=,; echo "${got[*]}"); say "$KEY: cards $CARDS"; return 0; fi
    for fd in "${FDS[@]}"; do exec {fd}>&-; done
    FDS=(); sleep 60
  done
}
putcards() { local fd; for fd in "${FDS[@]}"; do exec {fd}>&-; done; [ -n "$CARDS" ] && say "$KEY: released cards $CARDS"; FDS=(); CARDS=""; }
fail() { putcards; say "$KEY FAILED: $*"; touch $L/RELAYER_${MARK}_${KEY}_FAILED; exit 1; }
on_cards() {  # on_cards NAME CMD...: one GPU step on cards taken through the locks, released afterwards
  local name=$1 rc; shift
  getcards $NCARD $NEED || fail "cards"
  st $name "$@"; rc=$?
  putcards
  return $rc
}
round_out() { local n; n=$(ls $1/*.json 2>/dev/null | wc -l); echo "$1/round$((n + 1)).json"; }
export_cells() {  # export_cells NAME POSSCRIPT GENFILES...: export, work dir, cells (CPU)
  local name=$1 ps=$2; shift 2
  local wk=$RUN/eval_extra/judge_tune_$name
  [ -f $wk/judge2/cells.jsonl ] && return 0
  st export_$name dmodel scripts/review_checks/$ps prompt export "${COMMON[@]}" --gen "$@" --name $name || return 1
  mkdir -p $wk/judge2/cache && cp $RUN/eval_extra/judge_tune/$name.json $wk/judge_input.json || return 1
  st cells_$name dmodel scripts/review_checks/judge_two_axis_run.py cells $W/$wk --generation judge_input.json
}
budget() {  # seconds a Pro pass may run now (0 = peak hour: weekdays 08:30-12:00 and 14:00-18:00 Beijing)
  local dow=$(date +%u) hm=$((10#$(date +%H%M))) now=$(date +%s) t
  if [ $dow -ge 6 ]; then echo 7200; return; fi
  if [ $hm -lt 830 ]; then t=$(( $(date -d "08:30" +%s) - now ))
  elif [ $hm -lt 1200 ]; then t=0
  elif [ $hm -lt 1400 ]; then t=$(( $(date -d "14:00" +%s) - now ))
  elif [ $hm -lt 1800 ]; then t=0
  else t=7200; fi
  [ $t -gt 7200 ] && t=7200
  [ $t -lt 180 ] && t=0
  echo $t
}
bal() {  # the total balance (balance.sh prints only the balance JSON)
  bash $L/balance.sh 2>/dev/null | python3 -c '
import json, sys
try:
    print(json.load(sys.stdin)[0]["total_balance"])
except Exception:
    print("")'
}
nverdict() {  # nverdict WORK -> cells without a Pro verdict (empty answers and declined ones are verdicts)
  "${JX[@]}" python3 -c "
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]
ok = [r for r in rows if r['status'] == 'scored' or r.get('basis') in ('empty_output_no_judge_vote', 'pro_declined')]
print(len(rows) - len(ok))" "$W/$1/judge2/single_pro.jsonl"
}
single_pro() { "${JX[@]}" python3 scripts/review_checks/judge_two_axis_run.py single $W/$1 --judge pro > $1/single_pro_stdout.md; }
judge() {  # judge NAME: DeepSeek Pro on <run>/eval_extra/judge_tune_<NAME>, off-peak, within the cap
  local name=$1 wk=$RUN/eval_extra/judge_tune_$1 seed cost=$L/relayer_1128_cost_${NG}_$1.txt mk=$L/RELAYER_PRO_${KEY}_$1_DONE
  local secs b sp up rc tries=0 left
  [ -e $mk ] && return 0
  case $name in relayer_1128_E*) seed=$ORIG/eval_extra/$SEEDE/judge2/cache ;; relayer_1128_C*) seed=$ORIG/eval_extra/$SEEDC/judge2/cache ;;
    *) fail "judge: not a relayer_1128 work dir: $name" ;; esac
  [ -f $wk/judge2/cells.jsonl ] || fail "no cells in $wk"
  [ -f $seed/judge2_cache_deepseek-v4-pro.jsonl ] || fail "no Pro reply cache in $seed"
  st merge_$name "${JX[@]}" python3 scripts/review_checks/judge2_cache_merge.py $W/$wk/judge2/cache $W/$seed || fail "cache merge into $wk"
  st conflicts_$name "${JX[@]}" python3 -c "
import json, os, sys
p = sys.argv[1]
k = json.load(open(p)).get('keys', {}) if os.path.exists(p) else {}
n = sum(len(v) for v in k.values()) if isinstance(k, dict) else len(k)
sys.exit('the merged caches give %d request keys different replies: stop' % n if n else 0)" $W/$wk/judge2/cache/conflicts.json \
    || fail "cache conflicts in $wk"
  while true; do
    secs=$(budget); until [ $secs -gt 0 ]; do sleep 120; secs=$(budget); done
    [ -e $L/RELAYER_COST_STOP ] && fail "cost stop marker $L/RELAYER_COST_STOP"
    "${JX[@]}" python3 -B $W/Iteration_01/diag/crow_pro_requests.py $W/$wk > $cost 2>> $LOG || fail "request count of $wk"
    up=$(sed -n 's/^expected cost .*, upper \([0-9.]*\) CNY.*/\1/p' $cost)
    [[ $up =~ ^[0-9]+\.[0-9]+$ ]] || fail "cannot read the cost estimate in $cost"
    b=$(bal); [[ $b =~ ^[0-9]+(\.[0-9]+)?$ ]] || fail "cannot read the balance"
    sp=0; [ -s $SPENT ] && sp=$(cat $SPENT)
    [[ $sp =~ ^[0-9]+(\.[0-9]+)?$ ]] || fail "cannot read $SPENT"
    if python3 -c 'import sys; sp, b, up, cap, floor = map(float, sys.argv[1:]); sys.exit(0 if (sp + up > cap or b - up < floor) else 1)' $sp $b $up $CAP $FLOOR; then
      touch $L/RELAYER_COST_STOP
      fail "COST STOP before $name: earlier batches at most $sp yuan, this batch at most $up, cap $CAP; balance $b, floor $FLOOR"
    fi
    python3 -c 'import sys; print("%.4f" % (float(sys.argv[1]) + float(sys.argv[2])))' $sp $up > $SPENT
    say "$KEY $name: Pro batch (at most $secs s); balance $b; earlier batches at most $sp yuan; $(sed -n 3p $cost)"
    st pro_$name "${JX[@]}" timeout -k 60 --signal=INT $secs python3 scripts/review_checks/judge_two_axis_run.py llm $W/$wk --judge pro
    rc=$?
    say "$KEY $name: balance after the batch $(bal)"
    case $rc in
      0) st single_$name single_pro $wk || fail "single (pro) of $wk"
         left=$(nverdict $wk)
         [[ $left =~ ^[0-9]+$ ]] || fail "cannot read the verdicts of $wk"
         [ "$left" = 0 ] && { touch $mk; return 0; }
         tries=$((tries + 1))
         [ $tries -ge 2 ] && fail "$left cells of $wk without a Pro verdict after $tries complete passes"
         say "$KEY $name: $left cells without a verdict; one more pass" ;;
      124) say "$KEY $name: pass cut before a peak hour; resumes off-peak" ;;
      *) fail "the Pro pass on $wk (rc $rc)" ;;
    esac
  done
}
drive() {  # drive E|C: run the typed lines of e-next / c-next until it prints nothing
  local fam=$1 mode lines prev="" typ args n ps
  mode=e-next; [ $fam = C ] && mode=c-next
  while true; do
    lines=$(rel $mode 2>>$LOG) || fail "$mode (its message is in $LOG)"
    [ -z "$lines" ] && return 0
    [ "$lines" = "$prev" ] && fail "$mode printed the same lines after they ran: $(echo "$lines" | head -3 | tr '\n' ';')"
    prev=$lines
    echo "$lines" | sed "s/^/$(date '+%F %T') $KEY $mode: /" >> $LOG
    for typ in $(echo "$lines" | awk '{print $1}' | awk '!s[$0]++'); do
      args=$(echo "$lines" | awk -v t="$typ" '$1 == t {sub(/^[^ ]+ /, ""); print}' | tr '\n' ' ')
      case $typ in
        mmlu1000)  on_cards mmlu1000 mmlu $(round_out $CAPR/mmlu1000/$NG) $MM_IDS -- x $args || fail "MMLU 1,000 round" ;;
        mmlu-half) on_cards mmlu_half mmlu $(round_out $CAPR/mmlu_half/$NG) $HALF_IDS -- x $args || fail "MMLU half round" ;;
        gsm-full)  on_cards gsm_full gsm $CAPR/gsm_full/$NG/b8 $GFULL -- $args || fail "GSM8K full" ;;
        gsm304)    on_cards gsm304 gsm $CAPR/gsm304/$NG/b8 $G304 -- $args || fail "GSM8K first 304" ;;
        scan-gen|report-gen)
                   on_cards $typ dmodel scripts/review_checks/e44_positions.py prompt generate "${COMMON[@]}" --arms $args || fail "$typ" ;;
        tune-gen)  ps=e44_positions.py; [ $fam = C ] && ps=e44_positions2.py
                   on_cards tune_gen dmodel scripts/review_checks/$ps prompt generate "${COMMON[@]}" --arms $args || fail "tune generation" ;;
        selfcheck) on_cards selfcheck dmodel scripts/review_checks/e44_positions2.py prompt selfcheck "${COMMON[@]}" --arms $args || fail "selfcheck" ;;
        tune-export)             # one line per engine version, each into its own work dir
                   ps=e44_positions.py; [ $fam = C ] && ps=e44_positions2.py
                   while read -r t files; do
                     [ "$t" = tune-export ] || continue
                     n=$(ls -d $RUN/eval_extra/judge_tune_relayer_1128_${fam}*_tune 2>/dev/null | wc -l)
                     export_cells relayer_1128_${fam}$((n + 1))_tune $ps $files || fail "tune export / cells"
                   done <<< "$lines" ;;
        tune-judge) for n in $args; do judge $n; done ;;
        wait-e)    fail "C waits for the E choice (e-next is not empty)" ;;
        *)         fail "unknown line type $typ" ;;
      esac
    done
  done
}
runall() {  # runall KEY: E, then C, then the readouts
  setm $1 || exit 2
  mkdir $L/.relayer_run_$KEY 2>/dev/null || { echo "a relayer run of $KEY is already active ($L/.relayer_run_$KEY)" >&2; exit 3; }
  trap 'rmdir $L/.relayer_run_$KEY 2>/dev/null' EXIT
  rm -f $L/RELAYER_${MARK}_${KEY}_FAILED
  [ -e $L/RELAYER_SMOKE_${KEY}_DONE ] || fail "no smoke"
  [ -e $L/RELAYER_T_${KEY}_DONE ] || [ $KEY = llama ] || fail "training not done (RELAYER_T_${KEY}_DONE)"
  st inv rel inv || fail "inventory (a window direction is missing)"
  [ -s $HALF_IDS ] || st halfids dcpu $REL halfids || fail "half ids"
  say "$KEY $MARK starts (CAP $CAP yuan${COPT:+, $COPT})"
  drive E
  rel choose > $L/relayer_1128_choose_$KEY.txt 2>&1 || fail "E readout"
  say "$KEY: E chosen ($(grep '^-> chosen' $L/relayer_1128_choose_$KEY.txt | head -1))"
  drive C
  rel c-choose > $L/relayer_1128_cchoose_$KEY.txt 2>&1 || fail "C readout"
  touch $L/RELAYER_${MARK}_${KEY}_DONE
  say "$KEY $MARK done: $L/relayer_1128_choose_$KEY.txt, $L/relayer_1128_cchoose_$KEY.txt"
}
case "${1:-}" in
smoke) smoke ${2:?KEY} ;;
run)
  [ "${RELAYER_REVIEWED:-}" = 1 ] || { echo "run waits for the GPT review (RELAYER_REVIEWED=1); before it only: pilot" >&2; exit 2; }
  runall ${2:?KEY} ;;
pilot) MARK=PILOT; runall llama ;;
*) echo "usage: relayer_1128.sh smoke KEY | run KEY | pilot" >&2; exit 2 ;;
esac
