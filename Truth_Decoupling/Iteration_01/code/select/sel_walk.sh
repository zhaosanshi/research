#!/bin/bash
# sel_walk.sh -- main session (Claude Fable 5.2), 2026-12-04 Beijing. Walks down the queue of ONE model and ONE
# direction (rule file section 7.1): asks the ledger what is needed next, runs it, asks again, until the ledger's
# pick is final. It decides nothing itself: which cells are in the queue, which pass and which cell is chosen all
# come from sel_ledger.py; the GPU work goes through sel_run.sh and the judging through sel_judge_batch.sh.
#
# One round does ONE of these, in this order (cheapest check first; the order never changes a choice):
#   1. MMLU 7,021 for the first SEL_WALK_K cells of the queue that are still pending and have no MMLU record
#      (skipping layers that already have a qualified cell). Running a few more cells than the three the rule
#      strictly needs only saves model loads; a cell that turns out not to be needed is simply never used.
#   2. TriviaQA 1,000 for the cells the ledger names (sel_ledger.py next): answers (sel_run.sh ... triv) if a cell
#      has no complete triv_answers record, then one judge batch (sel_judge_batch.sh ... triv).
#   3. GSM8K 1,319 for the cells the ledger names (sel_run.sh ... gsm1319; segments, stops a cell that has
#      certainly failed).
# The walk stops with WALK_<MODEL>_<DIR>_DONE when the pick is final (the choice is in the log and in the ledger),
# and with _FAILED when a step fails or a round would repeat the previous round (no progress).
# Stop request: touch Iteration_01/results/sel_1203/logs/WALK_STOP (checked before every round).
#
# usage (host, from /data/sanshizhao/Truth_Decoupling):
#   [CARDS="2"] [SEL_WALK_K=6] [SEL_WALK_CAP=300] [DRYRUN=1] bash Iteration_01/code/select/sel_walk.sh MODEL E|C
#   SEL_WALK_CAP: cap in credits of one TriviaQA judge batch. DRYRUN=1 prints the first round and exits.
# Log: Iteration_01/results/sel_1203/logs/walk_<MODEL>_<DIR>.log
set -uo pipefail
H=/data/sanshizhao/Truth_Decoupling
cd $H || exit 2
export TZ=Asia/Shanghai
NG=${1:?model}; DIR=${2:?E or C}
case $DIR in E|C) ;; *) echo "sel_walk: direction" >&2; exit 2 ;; esac
[[ $NG =~ ^[A-Za-z0-9._-]+$ ]] || { echo "sel_walk: model name" >&2; exit 2; }
SEL=Iteration_01/code/select
OUTR=Iteration_01/results/sel_1203
LOGD=$OUTR/logs; LOG=$LOGD/walk_${NG}_${DIR}.log
K=${SEL_WALK_K:-6}; CAP=${SEL_WALK_CAP:-300}; DRY=${DRYRUN:-0}
N_TUNE=$(python3 -I -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["sets"]["triv_tune"]["n"])' Iteration_01/code/configs/newsets/sel1203_models.json) || exit 2
[[ $N_TUNE =~ ^[0-9]+$ ]] || { echo "sel_walk: triv_tune n" >&2; exit 2; }
[[ $K =~ ^[0-9]+$ ]] && [ "$K" -ge 1 ] || { echo "sel_walk: SEL_WALK_K" >&2; exit 2; }
mkdir -p $LOGD || exit 2
if [ "$DRY" = 1 ]; then say() { echo "walk $NG $DIR (dry): $*"; }; else say() { echo "$(date '+%F %T') walk $NG $DIR: $*" >> $LOG; }; fi
fail() { say "FAILED: $*"; [ "$DRY" = 1 ] || touch $LOGD/WALK_${NG}_${DIR}_FAILED; exit 1; }

# one line: FINAL <cell|none> | MMLU L:S ... | TRIV L:S ... | GSM L:S ... | STUCK <why>
decide() {
  python3 -I -B - "$SEL" "$OUTR/records" "$NG" "$DIR" "$K" <<'PY'
import json
import os
import subprocess
import sys
sel, rec, model, direction, k = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])


def ledger(cmd):
    p = subprocess.run([sys.executable, "-I", "-B", os.path.join(sel, "sel_ledger.py"), "--json", cmd, model, direction],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if p.returncode != 0:
        print("STUCK ledger %s exit %d: %s" % (cmd, p.returncode, p.stderr.strip().splitlines()[-1][:200] if p.stderr.strip() else ""))
        sys.exit(0)
    return json.loads(p.stdout)


def spec(cell):
    _, layer, strength = cell.split("_")
    return "%d:%g" % (int(layer[1:]), float(strength[1:]))


pick = ledger("pick")
if pick.get("final"):
    print("FINAL %s" % (pick.get("choice") or "none"))
    sys.exit(0)
rows = ledger("status")["rows"]
done_layers = {r["layer"] for r in rows if r["verdict"] == "qualified"}
cand = [r for r in rows if r["verdict"] == "pending" and r["layer"] not in done_layers]
mmlu = [r["cell"] for r in cand[:k] if r["lines"]["mmlu7021"]["detail"] == "missing"]
if mmlu:
    print("MMLU " + " ".join(spec(c) for c in mmlu))
    sys.exit(0)
nxt = ledger("next")["next"]
triv = [e["cell"] for e in nxt if any(m["kind"] == "triv_scores" for m in e["missing"])]
if triv:
    print("TRIV " + " ".join(spec(c) for c in triv))
    sys.exit(0)
gsm = [e["cell"] for e in nxt if any(m["kind"] == "gsm1319" for m in e["missing"])]
if gsm:
    print("GSM " + " ".join(spec(c) for c in gsm))
    sys.exit(0)
print("STUCK not final (%s) and nothing to run" % pick.get("why_not_final"))
PY
}

# cells (L:S) of the list that have no complete triv_answers record, each with what is missing: "both" (no answers
# yet) or "sel808" (the record already holds exactly the first N_TUNE items, i.e. the tune split from an earlier run:
# only the new split is generated, so that no split ever has two generation files)
need_triv_answers() {
  python3 -I -B - "$SEL" "$OUTR/records" "$NG" "$DIR" "$N_TUNE" "$@" <<'PY'
import json
import os
import sys
sel, rec, model, direction, n_tune = sys.argv[1:6]
sys.path.insert(0, sel)
import sel_rule
for s in sys.argv[6:]:
    layer, strength = s.split(":")
    p = os.path.join(rec, model, sel_rule.cell_id(direction, int(layer), float(strength)), "triv_answers.json")
    what = "both"
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f:
            r = json.load(f)
        if r.get("status") == "complete":
            continue
        if len(r.get("items", {})) == int(n_tune):
            what = "sel808"
    print(s, what)
PY
}

cell_ids() {   # L:S ... -> canonical cell ids
  python3 -I -B -c 'import sys; sys.path.insert(0, sys.argv[1]); import sel_rule
for s in sys.argv[3:]:
    l, st = s.split(":"); print(sel_rule.cell_id(sys.argv[2], int(l), float(st)))' "$SEL" "$DIR" "$@"
}

if [ "$DRY" != 1 ]; then
  mkdir $LOGD/.walk_${NG}_${DIR} 2>/dev/null || { echo "sel_walk: a walk for $NG $DIR is already active" >&2; exit 2; }
  trap 'rmdir $LOGD/.walk_${NG}_${DIR} 2>/dev/null' EXIT
  rm -f $LOGD/WALK_${NG}_${DIR}_DONE $LOGD/WALK_${NG}_${DIR}_FAILED
  say "start; K $K; judge cap $CAP credits per batch; cards [${CARDS:-config}]; walk sha256 $(sha256sum $0 | cut -c1-16)"
fi

prev=""
for round in $(seq 1 60); do
  if [ -e $LOGD/WALK_STOP ]; then say "WALK_STOP present; stopping before round $round"; exit 3; fi
  line=$(decide) || fail "decide"
  [ -n "$line" ] || fail "empty decision"
  say "round $round: $line"
  what=${line%% *}; rest=${line#* }
  [ "$DRY" = 1 ] && exit 0
  case $what in
    FINAL) say "pick is final: $rest"; echo "$rest" > $LOGD/WALK_${NG}_${DIR}_DONE; exit 0 ;;
    STUCK) fail "$rest" ;;
  esac
  [ "$line" != "$prev" ] || fail "no progress: round $round would repeat [$line]"
  prev=$line
  read -r -a CELLS <<< "$rest"
  tag=w_${NG}_${DIR}_r${round}_$(date +%m%d_%H%M%S)
  case $what in
    MMLU)
      SEL_TAG=${tag}_mmlu bash $SEL/sel_run.sh $NG $DIR mmlu7021 "${CELLS[@]}" || fail "mmlu round $round (log sel_${tag}_mmlu.log)" ;;
    TRIV)
      BOTH=(); ONLY808=()
      while read -r c w; do
        [ -n "$c" ] || continue
        if [ "$w" = sel808 ]; then ONLY808+=($c); else BOTH+=($c); fi
      done < <(need_triv_answers "${CELLS[@]}")
      if [ ${#BOTH[@]} -gt 0 ]; then
        SEL_TAG=${tag}_triv bash $SEL/sel_run.sh $NG $DIR triv "${BOTH[@]}" || fail "triv answers round $round (log sel_${tag}_triv.log)"
      fi
      if [ ${#ONLY808[@]} -gt 0 ]; then
        SEL_TRIV_SPLITS=sel808 SEL_TAG=${tag}_triv808 bash $SEL/sel_run.sh $NG $DIR triv "${ONLY808[@]}" || fail "triv sel808 answers round $round (log sel_${tag}_triv808.log)"
      fi
      mapfile -t IDS < <(cell_ids "${CELLS[@]}")
      [ ${#IDS[@]} -eq ${#CELLS[@]} ] || fail "cell ids"
      bash $SEL/sel_judge_batch.sh ${tag}_triv $NG triv $CAP --dir $DIR --cells "${IDS[@]}" || {
        say "judge batch ${tag}_triv failed; one retry in 5 minutes"; sleep 300
        bash $SEL/sel_judge_batch.sh ${tag}_trivb $NG triv $CAP --dir $DIR --cells "${IDS[@]}" || fail "triv judge round $round (log judge_${tag}_triv*.log)"; } ;;
    GSM)
      SEL_TAG=${tag}_gsm bash $SEL/sel_run.sh $NG $DIR gsm1319 "${CELLS[@]}" || fail "gsm round $round (log sel_${tag}_gsm.log)" ;;
    *) fail "unknown decision [$line]" ;;
  esac
done
fail "60 rounds without a final pick"
