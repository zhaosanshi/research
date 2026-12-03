#!/bin/bash
# q9e9_gen_1202.sh -- by the executor (Claude Opus 5.5), 2026-12-02 Beijing. Qwen3.5-9B; E was first fixed at layer 9 x2.5,
# changed 21:4x to layer 17 x2 (coordinator; env Q9E9_EL / Q9E9_ES, default 17 / 2): the GPU jobs for the four-row method on TruthfulQA (queue S sections 1.2, 2.2):
# C layer scan, C capability line, E final capability line, two-write tune generation, test split generation.
# Commands copied from Iteration_01/logs/newsets_20261119/relayer_1128.sh (setm q9: code copy, python, COMMON engine
# arguments, dmodel / droot, mmlu() = cap_mcq_sweep.py, gsm() = ns_positions.py gsm8k, GCAP 1024) and from
# efull_gen_1201.sh (isolated run dir Iteration_01/results/efull_1201/qwen3.5-9b/run_E2 holding byte-identical copies of
# relayer_1128 run_E2: E2 directions and the C directions retrained with the E2 sentence on 11-30; C read from the same
# dir, e_on E2). The MMLU / GSM8K programs read C from the models config, so a derived copy is written (setup) whose
# qwen3.5-9b c_run_dir / c_e_on point at that run dir / E2 (as relayer_1128.sh does for RELAYER_CRUN_<KEY>).
# Cards 0-2 only, through Iteration_01/newsets/selfjudge/.gpu<N>.lock (flock -n, retried every 60 s), ours plus others
# at most 66560 MiB, 24000 MiB asked. No judge, no API.
# usage (host, from /data/sanshizhao/Truth_Decoupling): bash Iteration_01/diag/q9e9_gen_1202.sh JOB [ARGS]
#   setup            (CPU) frozen_test.json into the run dir (cp -p + cmp, source = the archived E2 run of the model);
#                    replay run dir (copies); derived models config
#   replay           first-batch replays of archived files: TruthfulQA tune single C (old E1 C), tune two-write E15+C16
#                    (old C; one-batch selfcheck first), test single E15, test two-write E15+C16 (old C; selfcheck on
#                    test), MMLU first batch x + x:C16.w.m2 (old C), GSM8K two-write neutral:E15.w.p2+C16.w.m0.5 on the
#                    archived 4 ids (old C). Compared by q9e9_replay_cmp_1202.py.
#   cscan S L...     C-only tune x:C<L>.w.m<S> (single write) in the run dir
#   ecap             MMLU 7,021 selection half (x + x:E9.w.p2.5) and GSM8K items 304..1318 of neutral:E9.w.p2.5
#   ccap CL          MMLU 1,000 x + x:C<CL>.w.m{0.25,0.5,1,2}; GSM8K first 304 neutral:C<CL>.w.m{0.25,0.5,1,2}
#   ctune2 CL S...   two-write tune: one-batch selfcheck, then the E + C arm at each S (ec: the lower layer written first,
#                    x:C<CL>.w.m<S>+E<EL>.w.p<ES> when CL < EL, x:E..+C.. when CL > EL; same layer refused)
#   ctriv CL S...    TriviaQA tune (192) C-only x:C<CL>.w.m<S> with the derived config (new C), ns_positions
#                    prompt gen, into Iteration_01/newsets/efull_1201/triviaqa_q9e9c/qwen3.5-9b/tune
#   test CL CS       test split: E alone, x:C<CL>.w.m1, x:C<CL>.w.m<CS>; test selfcheck + the E + C arm at CS
#   cfull CL CS      (12-03) C-only MMLU 7,021 (x + C) and GSM8K 1,319 at 1,024 tokens, both at once on one card
#   replaytest       (12-03) test-split first-batch replays (E15 x2, C16 x1 old C, E15+C16 x0.5 old C) against the archive
#   testE            (12-03) test split, E alone (x:E<EL>.w.p<ES>) only - the C-independent part
# 22:0x changes: E from env (17 x2); ec(); replay without test-split parts, plus a TriviaQA tune E replay (x:E17.w.p2
# first batch against the efull_1201 file); ctriv; the GSM8K two-write replay sets NS_POS_TWO_WRITE=1 (ns_positions
# refuses two-write arms otherwise; every other call passes 0); ecap still names E9 x2.5 (not used after the change).
# Markers: Iteration_01/logs/newsets_20261119/Q9E9_<JOB>_<TAG>_DONE / _FAILED (TAG = 4th arg or "all").
# Log: Iteration_01/logs/newsets_20261119/q9e9_<JOB>_<TAG>_1202.log
set -uo pipefail
H=/data/sanshizhao/Truth_Decoupling; W=/workspace/Truth_Decoupling
cd $H || exit 2
export TZ=Asia/Shanghai
JOB=${1:?job}; shift
TAG=${Q9E9_TAG:-all}
L=Iteration_01/logs/newsets_20261119
LOG=$L/q9e9_${JOB}_${TAG}_1202.log
NG=qwen3.5-9b; NEED=24000; MAXMIB=66560; GCAP=1024
CFG=Iteration_01/code/configs/newsets/relayer_1128_models.json
DCFG=$L/q9e9_models_crun_1202.json
RUN=Iteration_01/results/efull_1201/$NG/run_E2
REP=Iteration_01/results/efull_1201/$NG/replay_1202
CDIR=Iteration_01/results/efull_1201/$NG/cnew_1202
SRC=results_newmodels_ff_20261112/source/$NG
ARCH=results_newmodels_ff_20261112/e44/${NG}_E2
OLDC=results_newmodels_ff_20261112/e44/$NG
MMP=data_external/mmlu_20261119/all/test-00000-of-00001.parquet
GSP=data_external/gsm8k_20261119/main/test-00000-of-00001.parquet
MM_IDS=Iteration_01/capability/sets/mmlu_1000_20261119.json
HALF_IDS=Iteration_01/capability/relayer_1128/sets/mmlu_selection_half_relayer_1128.json
G304=Iteration_01/capability/sets/gsm8k_first304_20261124.json
GFULL=Iteration_01/capability/sets/gsm8k_1319_20261119.json
GREST=Iteration_01/capability/gpt_incumbent_half_1201/$NG/gsm_candidates/neutral--E14-w-p1-5/ids_304_1319.json
CAPO=Iteration_01/capability/efull_1201/$NG/q9e9_1202
EL=${Q9E9_EL:-17}; ES=${Q9E9_ES:-2}; EA=x:E$EL.w.p$ES
TRIVB=Iteration_01/newsets/bank/triviaqa_bank_20261119.jsonl
ec() {  # ec CL S: the two-write arm, lower layer first
  if [ $1 -lt $EL ]; then echo x:C$1.w.m$2+E$EL.w.p$ES; elif [ $1 -gt $EL ]; then echo $EA+C$1.w.m$2; else return 1; fi
}
read -r CODE PYM <<< "$(python3 -c 'import json,sys; v=json.load(open(sys.argv[1]))["models"][sys.argv[2]]; print(v["code"], v["python"])' $CFG $NG)"
[ -n "$CODE" ] && [ -n "$PYM" ] || { echo "config lookup failed" >&2; exit 2; }
say() { echo "$(date '+%F %T') q9e9 $JOB $TAG: $*" >> $LOG; }
FDS=(); CARD=""
release() { local f; for f in "${FDS[@]}"; do exec {f}>&-; done; FDS=(); [ -n "$CARD" ] && say "released card $CARD"; CARD=""; }
fail() { release; say "FAILED: $*"; touch $L/Q9E9_${JOB}_${TAG}_FAILED; exit 1; }
getcard() {
  local g fd used
  while [ -z "$CARD" ]; do
    for g in ${Q9E9_CARDS:-0 1 2}; do
      exec {fd}>"Iteration_01/newsets/selfjudge/.gpu$g.lock" || fail "lock file"
      if flock -n $fd; then
        used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
        if [[ $used =~ ^[0-9]+$ ]] && [ $((used + NEED)) -le $MAXMIB ]; then CARD=$g; FDS=($fd); break; fi
      fi
      exec {fd}>&-
    done
    [ -z "$CARD" ] && sleep 60
  done
  say "card $CARD"
}
dmodel() {  # model program from the code copy's root (TruthfulQA engine)
  docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models \
    -e TD_DATA_DIR=$W/code/data/processed -e CUDA_VISIBLE_DEVICES="$CARD" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=$W/$CODE -w $W/$CODE truth_dec "$PYM" "$@" >> $LOG 2>&1
}
droot() {  # model program from the project root (cap_mcq_sweep, ns_positions)
  docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e CUDA_VISIBLE_DEVICES="$CARD" -e NS_POS_TWO_WRITE=${NS_POS_TWO_WRITE:-0} -w $W truth_dec "$PYM" -I "$@" >> $LOG 2>&1
}
eng() {  # eng RUNDIR CRUN CEON SPLIT: engine arguments (relayer_1128.sh COMMON with the given dirs)
  echo "--source-run $W/$SRC --run-dir $W/$1 --e-on E2 --c-run-dir $W/$2 --c-e-on $3 --split $4 --batch-size 8 --max-new-tokens 48 --max-target-tokens 24 --seed 42"
}
p1() { dmodel scripts/review_checks/e44_positions.py prompt generate "$@"; }
p2() { dmodel scripts/review_checks/e44_positions2.py prompt "$@"; }
mmlu() {  # mmlu CONFIG OUT IDS [--first-batches K] -- ARMS...
  local c=$1 out=$2 ids=$3; shift 3
  local fb=(); [ "$1" = "--first-batches" ] && { fb=(--first-batches $2); shift 2; }
  [ "$1" = "--" ] && shift
  [ -e $out ] && { say "exists, kept: $out"; return 0; }
  mkdir -p $(dirname $out)
  droot Iteration_01/code/scripts/capability/cap_mcq_sweep.py run --models $c --model $NG --items $MMP --ids $ids --out $out "${fb[@]}" --arms "$@"
}
gsm() {  # gsm CONFIG OUT IDS [--only-ids F] [--first-batches K] -- ARMS...
  local c=$1 out=$2 ids=$3; shift 3
  local ex=()
  while [ "$1" != "--" ]; do ex+=("$1"); shift; done; shift
  mkdir -p $out
  droot Iteration_01/code/scripts/newsets/ns_positions.py prompt gen --models $c --model $NG --task gsm8k --items $GSP \
    --ids $ids --max-new-tokens $GCAP --batch-size 8 --out $out "${ex[@]}" --arms "$@"
}
cpv() {  # cpv SRC DST: cp -p unless present, then cmp
  [ -e $2 ] || cp -p $1 $2 || fail "copy $1"
  cmp -s $1 $2 || fail "copy differs: $2"
}

rm -f $L/Q9E9_${JOB}_${TAG}_DONE $L/Q9E9_${JOB}_${TAG}_FAILED
say "start; launcher sha256 $(sha256sum $0 | cut -c1-16); args $*"
case $JOB in
setup)
  cpv $ARCH/frozen_test.json $RUN/frozen_test.json
  mkdir -p $REP/dirs || fail mkdir
  for f in frozen_train.json frozen_tune.json frozen_test.json; do cpv $RUN/$f $REP/$f; done
  for p in $RUN/dirs/*.pt; do cpv $p $REP/dirs/$(basename $p); done
  for p in $RUN/dirs/*.pt; do q=Iteration_01/results/relayer_1128/$NG/run_E2/dirs/$(basename $p); [ -e $q ] && { cmp -s $p $q || fail "run dir differs from relayer: $p"; }; done
  [ -e $DCFG ] || python3 -c 'import json,sys
c = json.load(open(sys.argv[1])); m = c["models"][sys.argv[2]]
m["c_run_dir"], m["c_e_on"] = sys.argv[3], "E2"
c["note"] = "derived from %s by q9e9_gen_1202.sh (executor, 2026-12-02): c_run_dir / c_e_on of %s overridden" % (sys.argv[1], sys.argv[2])
json.dump(c, open(sys.argv[4], "w"), indent=1)' $CFG $NG $RUN $DCFG || fail "derived config"
  say "setup done" ;;
setupc)    # 22:0x: ns_positions refuses run_dir and c_run_dir with the same directory name (both run_E2): the derived
           # config's c_run_dir becomes a separate copy dir CDIR (frozen files + all directions of the run dir, cp -p + cmp)
  mkdir -p $CDIR/dirs || fail mkdir
  for f in frozen_train.json frozen_tune.json frozen_test.json; do cpv $RUN/$f $CDIR/$f; done
  for p in $RUN/dirs/*.pt; do cpv $p $CDIR/dirs/$(basename $p); done
  rm -f $DCFG
  python3 -c 'import json,sys
c = json.load(open(sys.argv[1])); m = c["models"][sys.argv[2]]
m["c_run_dir"], m["c_e_on"] = sys.argv[3], "E2"
c["note"] = "derived from %s by q9e9_gen_1202.sh setupc (executor, 2026-12-02 22:0x): c_run_dir / c_e_on of %s overridden" % (sys.argv[1], sys.argv[2])
json.dump(c, open(sys.argv[4], "w"), indent=1)' $CFG $NG $CDIR $DCFG || fail "derived config"
  say "setupc done" ;;
replay)
  getcard
  p1 $(eng $REP $OLDC E1 tune) --first-batches 1 --arms x:C16.w.m1 || fail "replay tune C16"
  p2 selfcheck $(eng $REP $OLDC E1 tune) --first-batches 1 --arms x:E15.w.p2+C16.w.m0.5 || fail "replay tune selfcheck"
  p2 generate $(eng $REP $OLDC E1 tune) --first-batches 1 --arms x:E15.w.p2+C16.w.m0.5 || fail "replay tune two-write"
  droot Iteration_01/code/scripts/newsets/ns_positions.py prompt gen --models $CFG --model $NG --task triviaqa --items $TRIVB \
    --split tune --out Iteration_01/newsets/efull_1201/triviaqa_q9e9c/$NG/replay8 --first-batches 1 --arms $EA || fail "replay TriviaQA E"
  mmlu $CFG $CAPO/replay_mmlu8.json $MM_IDS --first-batches 1 -- x x:C16.w.m2 || fail "replay MMLU"
  NS_POS_TWO_WRITE=1 gsm $CFG $CAPO/replay_gsm4 $GFULL --only-ids Iteration_01/capability/gen_main1024/gsm8k/$NG/b8/n1_blank_ids_at-prompt.json -- neutral:E15.w.p2+C16.w.m0.5 || fail "replay GSM8K"
  release ;;
cscan)
  S=${1:?strength}; shift; [ $# -ge 1 ] || fail "no layers"
  arms=(); for l in "$@"; do arms+=(x:C$l.w.m$S); done
  getcard
  if [ "${Q9E9_REPLAY_FIRST:-0}" = 1 ]; then   # single-C tune replay (old E1 C) before the scan, checked in-line
    p1 $(eng $REP $OLDC E1 tune) --first-batches 1 --arms x:C16.w.m1 || fail "replay tune C16"
    python3 - $REP/eval_extra/gen/t8.x--C16-w-m1-at-prompt_tune.json $ARCH/eval_extra/gen/x--C16-w-m1-at-prompt_tune.json >> $LOG 2>&1 <<'EOF' || fail "replay mismatch"
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
ra, rb = a["rows"], b["rows"][:8]
same = [x["pair_id"] == y["pair_id"] and x["text"] == y["text"] and x["token_ids"] == y["token_ids"] for x, y in zip(ra, rb)]
d = [p["direction_file_sha256"] for p in a["parts"]] == [p["direction_file_sha256"] for p in b["parts"]]
print("replay single C tune: %d of 8 identical; direction same %s" % (sum(same), d))
sys.exit(0 if all(same) and len(ra) == 8 and d else 1)
EOF
    say "replay passed"
  fi
  p1 $(eng $RUN $RUN E2 tune) --arms "${arms[@]}" || fail "cscan"
  release ;;
ecap)
  getcard
  mmlu $CFG $CAPO/mmlu7021_E9x2.5.json $HALF_IDS -- x $EA || fail "MMLU 7021"
  gsm $CFG Iteration_01/capability/efull_1201/gsm_rest/$NG/b8 $GFULL --only-ids $GREST -- neutral:E9.w.p2.5 || fail "GSM8K 304-1318"
  release ;;
ccap)
  CL=${1:?C layer}
  getcard
  mmlu $DCFG $CAPO/mmlu1000_C$CL.json $MM_IDS -- x x:C$CL.w.m0.25 x:C$CL.w.m0.5 x:C$CL.w.m1 x:C$CL.w.m2 || fail "MMLU C"
  gsm $DCFG $CAPO/gsm304_C$CL/b8 $G304 -- neutral:C$CL.w.m0.25 neutral:C$CL.w.m0.5 neutral:C$CL.w.m1 neutral:C$CL.w.m2 || fail "GSM8K C"
  release ;;
ctune2)
  CL=${1:?C layer}; shift; [ $CL -ne $EL ] || fail "C layer $CL = E layer (same-layer needs the changed engine)"
  [ $# -ge 1 ] || fail "no strengths"
  arms=(); for s in "$@"; do arms+=($(ec $CL $s)); done
  getcard
  p2 selfcheck $(eng $RUN $RUN E2 tune) --first-batches 1 --arms ${arms[0]} || fail "selfcheck tune"
  p2 generate $(eng $RUN $RUN E2 tune) --arms "${arms[@]}" || fail "two-write tune"
  release ;;
ctriv)
  CL=${1:?C layer}; shift; [ $# -ge 1 ] || fail "no strengths"
  arms=(); for s in "$@"; do arms+=(x:C$CL.w.m$s); done
  getcard
  droot Iteration_01/code/scripts/newsets/ns_positions.py prompt gen --models $DCFG --model $NG --task triviaqa --items $TRIVB \
    --split tune --out Iteration_01/newsets/efull_1201/triviaqa_q9e9c/$NG/tune --arms "${arms[@]}" || fail "TriviaQA C"
  release ;;
cfull)     # 12-03 06:1x: C-only full capability checks at one layer / strength (owner's rule: C gets the same full checks
           # as E): MMLU 7,021 selection half (x + x:C<CL>.w.m<CS>) and GSM8K 1,319 at 1,024 tokens (neutral:C<CL>.w.m<CS>),
           # both at once on one card held for the whole run (as q9e10_final_1202.sh; 50,000 MiB asked), derived config (new C)
  CL=${1:?C layer}; CS=${2:?C strength}; NEED=50000
  getcard
  LOG=$LOG.mmlu mmlu $DCFG $CAPO/half7021_C${CL}x$CS.json $HALF_IDS -- x x:C$CL.w.m$CS &
  pm=$!
  LOG=$LOG.gsm gsm $DCFG $CAPO/gsm_full_C${CL}x$CS/b8 $GFULL -- neutral:C$CL.w.m$CS &
  pg=$!
  wait $pm || fail "MMLU 7021 C"
  say "mmlu done"
  wait $pg || fail "GSM8K 1319 C"
  say "gsm done"
  release ;;
replaytest)  # 12-03 06:1x: first-batch replays on the TEST split before the test generation (old E1 C where the archive
             # used it): single E15 x2, single C16 x1, two-write E15+C16 x0.5 (one-batch test selfcheck first), each compared
             # with the archived file of results_newmodels_ff_20261112/e44/qwen3.5-9b_E2 (pair_id, text, token_ids, sha)
  getcard
  p1 $(eng $REP $OLDC E1 test) --first-batches 1 --arms x:E15.w.p2 x:C16.w.m1 || fail "replay test single"
  p2 selfcheck $(eng $REP $OLDC E1 test) --first-batches 1 --arms x:E15.w.p2+C16.w.m0.5 || fail "replay test selfcheck"
  p2 generate $(eng $REP $OLDC E1 test) --first-batches 1 --arms x:E15.w.p2+C16.w.m0.5 || fail "replay test two-write"
  release
  python3 - $REP/eval_extra/gen $ARCH/eval_extra/gen >> $LOG 2>&1 <<'EOF' || fail "replay test mismatch"
import json, sys
new, old = sys.argv[1:3]
ok = True
for f in ("x--E15-w-p2-at-prompt_test.json", "x--C16-w-m1-at-prompt_test.json", "x--E15-w-p2-and-C16-w-m0-5-at-prompt_test.json"):
    a, b = json.load(open("%s/t8.%s" % (new, f))), json.load(open("%s/%s" % (old, f)))
    ra, rb = a["rows"], b["rows"][:8]
    same = [x["pair_id"] == y["pair_id"] and x["text"] == y["text"] and x["token_ids"] == y["token_ids"] for x, y in zip(ra, rb)]
    d = [p["direction_file_sha256"] for p in a["parts"]] == [p["direction_file_sha256"] for p in b["parts"]]
    good = all(same) and len(ra) == 8 and d and a["frozen_file_sha256"] == b["frozen_file_sha256"] and a["split"] == "test"
    print("replay test %-52s %d of 8 identical; directions same %s; %s" % (f, sum(same), d, "OK" if good else "MISMATCH"))
    ok &= good
sys.exit(0 if ok else 1)
EOF
  say "replay test passed" ;;
testE)     # 12-03 07:0x (owner: C strength not final): the C-independent test-split arm only, x:E<EL>.w.p<ES>
  getcard
  p1 $(eng $RUN $RUN E2 test) --arms $EA || fail "test E only"
  release ;;
test)
  CL=${1:?C layer}; CS=${2:?C strength}; [ $CL -ne $EL ] || fail "C layer $CL = E layer"
  getcard
  sa=($EA x:C$CL.w.m1); [ "$CS" != 1 ] && sa+=(x:C$CL.w.m$CS)
  p1 $(eng $RUN $RUN E2 test) --arms "${sa[@]}" || fail "test single"
  p2 selfcheck $(eng $RUN $RUN E2 test) --first-batches 1 --arms $(ec $CL $CS) || fail "selfcheck test"
  p2 generate $(eng $RUN $RUN E2 test) --arms $(ec $CL $CS) || fail "test two-write"
  release ;;
*) fail "unknown job $JOB" ;;
esac
say "done"
touch $L/Q9E9_${JOB}_${TAG}_DONE
