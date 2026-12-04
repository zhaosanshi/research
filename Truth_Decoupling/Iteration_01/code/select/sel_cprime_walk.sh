#!/bin/bash
# sel_cprime_walk.sh -- executor W1 (Claude Opus 5.5), 2026-12-05 Beijing (SPEC6). Walks the eight strengths of the
# single C prime of ONE model (rule file section 4.6): asks sel_cprime.py what is needed next, runs it, asks again,
# until its pick is final. Modelled on sel_walk.sh (unchanged). It decides nothing itself: the queue, the verdicts and
# the choice all come from sel_cprime.py (which reads the C ledger of sel_ledger.py); the GPU work goes through
# sel_run.sh and the judging through sel_judge_batch.sh.
#
# One round does ONE of these, decided only from `sel_cprime.py --json` output, in this order:
#   FINAL <cell>  pick.final: the cell is written into logs/WALK_<MODEL>_CPRIME_DONE, exit 0.
#   TUNEGEN <L:S> next.tune_regen not empty (SPEC6 follow-up): these cells' tune answers come only from a run outside
#                 results/sel_1203, where the judge exporter cannot export; they are generated again inside it by the
#                 unchanged launcher (SEL_TAG=<tag>_tunegen sel_run.sh MODEL C tune L:S ...; it adopts the new file and
#                 fails loudly if the answers are not identical). A regeneration that did not help repeats the round
#                 and fails the walk.
#   TUNE <cells>  next.tune not empty and next.tune_regen empty: one judge batch of the only-C tune answers of these cells
#                 (sel_judge_batch.sh <tag>_tune MODEL tune CAP --cells ... --c-tune; one retry after 5 minutes).
#   MMLU <L:S..>  going down the queue (status rows by rank), the cells that are pending and have no MMLU record, at
#                 most SEL_WALK_K of them, never past a qualified cell (sel_run.sh MODEL C mmlu7021 ...).
#   TRIV <L:S>    the cell of next.next, TriviaQA line pending: answers if needed (sel_run.sh MODEL C triv, only the
#                 sel808 split when the tune split is there), then one judge batch (--dir C --cells ...; one retry).
#   GSM <L:S>     the cell of next.next, GSM8K line pending (sel_run.sh MODEL C gsm1319).
#   STUCK <why>   -> logs/WALK_<MODEL>_CPRIME_FAILED, exit 1. A round that would repeat the previous one also fails.
# Refuses to start (exit 2) while logs/.walk_<MODEL>_C exists (the C walk of this model is active); its own lock dir is
# logs/.walk_<MODEL>_CPRIME. Stop request: logs/WALK_STOP (checked before every round; exit 3). At most 30 rounds.
#
# usage (host, from the project dir):
#   [CARDS="2"] [SEL_WALK_K=2] [SEL_WALK_CAP=300] [DRYRUN=1] bash Iteration_01/code/select/sel_cprime_walk.sh MODEL
#   SEL_WALK_CAP: cap in credits of one judge batch. DRYRUN=1 prints the first round and exits (creates nothing).
#   SEL1203_CODE, SEL1203_OUT, SEL1203_CONFIG, SEL_PROJECT_DIR: development mirrors and tests only (the names sel_run.sh
#   uses): code dir, output tree, config file (relative to the project dir or absolute) and project dir. They are
#   exported to sel_run.sh; sel_judge_batch.sh reads none of them (it always uses the live code and judge tree).
# Log: <OUT>/logs/walk_<MODEL>_CPRIME.log
set -uo pipefail
H=${SEL_PROJECT_DIR:-/data/sanshizhao/Truth_Decoupling}
cd $H || exit 2
export TZ=Asia/Shanghai
NG=${1:?model}
[[ $NG =~ ^[A-Za-z0-9._-]+$ ]] || { echo "sel_cprime_walk: model name" >&2; exit 2; }
SEL=${SEL1203_CODE:-Iteration_01/code/select}
OUTR=${SEL1203_OUT:-Iteration_01/results/sel_1203}
CFG=${SEL1203_CONFIG:-Iteration_01/code/configs/newsets/sel1203_models.json}
for v in "$SEL" "$OUTR" "$CFG"; do
  [[ $v =~ ^[A-Za-z0-9_./-]+$ ]] && [[ ! $v =~ (^|/)\.\.(/|$) ]] || { echo "sel_cprime_walk: path override $v" >&2; exit 2; }
done
[ -n "${SEL1203_CODE:-}" ] && export SEL1203_CODE
[ -n "${SEL1203_OUT:-}" ] && export SEL1203_OUT
[ -n "${SEL1203_CONFIG:-}" ] && export SEL1203_CONFIG
LOGD=$OUTR/logs; LOG=$LOGD/walk_${NG}_CPRIME.log
K=${SEL_WALK_K:-2}; CAP=${SEL_WALK_CAP:-300}; DRY=${DRYRUN:-0}
[[ $K =~ ^[0-9]+$ ]] && [ "$K" -ge 1 ] || { echo "sel_cprime_walk: SEL_WALK_K" >&2; exit 2; }
[[ $CAP =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "sel_cprime_walk: SEL_WALK_CAP" >&2; exit 2; }
[ -f "$SEL/sel_cprime.py" ] || { echo "sel_cprime_walk: $SEL/sel_cprime.py missing" >&2; exit 2; }
N_TUNE=$(python3 -I -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["sets"]["triv_tune"]["n"])' "$CFG") || exit 2
[[ $N_TUNE =~ ^[0-9]+$ ]] || { echo "sel_cprime_walk: triv_tune n" >&2; exit 2; }
if [ -e $LOGD/.walk_${NG}_C ]; then
  echo "sel_cprime_walk: the C walk of $NG is active ($LOGD/.walk_${NG}_C exists); not starting" >&2; exit 2
fi
if [ "$DRY" = 1 ]; then say() { echo "cprime walk $NG (dry): $*"; }; else say() { echo "$(date '+%F %T') cprime walk $NG: $*" >> $LOG; }; fi
fail() { say "FAILED: $*"; [ "$DRY" = 1 ] || touch $LOGD/WALK_${NG}_CPRIME_FAILED; exit 1; }

# one line: FINAL <cell> | TUNEGEN L:S ... | TUNE <cell ids> | MMLU L:S ... | TRIV L:S | GSM L:S | STUCK <why>
decide() {
  python3 -I -B - "$SEL" "$OUTR" "$CFG" "$NG" "$K" <<'PY'
import json
import os
import subprocess
import sys
sel, outr, cfg, model, k = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])


def cprime(cmd):
    p = subprocess.run([sys.executable, "-I", "-B", os.path.join(sel, "sel_cprime.py"), "--config", cfg,
                        "--records", os.path.join(outr, "records"), "--directions", os.path.join(outr, "directions.json"),
                        "--json", cmd, model],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if p.returncode != 0:
        print("STUCK sel_cprime %s exit %d: %s" % (cmd, p.returncode, p.stderr.strip().splitlines()[-1][:200] if p.stderr.strip() else ""))
        sys.exit(0)
    return json.loads(p.stdout)


def spec(cell):
    _, layer, strength = cell.split("_")
    return "%d:%g" % (int(layer[1:]), float(strength[1:]))


pick = cprime("pick")
if pick.get("final"):
    print("FINAL %s" % pick["choice"])
    sys.exit(0)
nxt = cprime("next")
if nxt["tune_regen"]:
    print("TUNEGEN " + " ".join(spec(c) for c in nxt["tune_regen"]))
    sys.exit(0)
if nxt["tune"]:
    print("TUNE " + " ".join(nxt["tune"]))
    sys.exit(0)
mmlu = []
for r in cprime("status")["rows"]:
    if r["verdict"] == "qualified":
        break
    if r["verdict"] == "pending" and r["lines"]["mmlu7021"]["detail"] == "missing":
        mmlu.append(r["cell"])
        if len(mmlu) >= k:
            break
if mmlu:
    print("MMLU " + " ".join(spec(c) for c in mmlu))
    sys.exit(0)
triv = [e["cell"] for e in nxt["next"] if any(m["kind"] == "triv_scores" for m in e["missing"])]
if triv:
    print("TRIV " + " ".join(spec(c) for c in triv))
    sys.exit(0)
gsm = [e["cell"] for e in nxt["next"] if any(m["kind"] == "gsm1319" for m in e["missing"])]
if gsm:
    print("GSM " + " ".join(spec(c) for c in gsm))
    sys.exit(0)
print("STUCK not final (%s) and nothing to run" % pick.get("why_not_final"))
PY
}

# cells (L:S) of the list that have no complete triv_answers record, each with what is missing: "both" or "sel808"
# (exactly as sel_walk.sh need_triv_answers, direction C)
need_triv_answers() {
  python3 -I -B - "$SEL" "$OUTR/records" "$NG" C "$N_TUNE" "$@" <<'PY'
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

cell_ids() {   # L:S ... -> canonical C cell ids
  python3 -I -B -c 'import sys; sys.path.insert(0, sys.argv[1]); import sel_rule
for s in sys.argv[2:]:
    l, st = s.split(":"); print(sel_rule.cell_id("C", int(l), float(st)))' "$SEL" "$@"
}

if [ "$DRY" != 1 ]; then
  mkdir -p $LOGD || exit 2
  mkdir $LOGD/.walk_${NG}_CPRIME 2>/dev/null || { echo "sel_cprime_walk: a C prime walk for $NG is already active" >&2; exit 2; }
  trap 'rmdir $LOGD/.walk_${NG}_CPRIME 2>/dev/null' EXIT
  rm -f $LOGD/WALK_${NG}_CPRIME_DONE $LOGD/WALK_${NG}_CPRIME_FAILED
  say "start; K $K; judge cap $CAP credits per batch; cards [${CARDS:-config}]; code $SEL; out $OUTR; walk sha256 $(sha256sum $0 | cut -c1-16)"
fi

prev=""
for round in $(seq 1 30); do
  if [ -e $LOGD/WALK_STOP ]; then say "WALK_STOP present; stopping before round $round"; exit 3; fi
  line=$(decide) || fail "decide"
  [ -n "$line" ] || fail "empty decision"
  say "round $round: $line"
  what=${line%% *}; rest=${line#* }
  [ "$DRY" = 1 ] && exit 0
  case $what in
    FINAL) say "pick is final: $rest"; echo "$rest" > $LOGD/WALK_${NG}_CPRIME_DONE; exit 0 ;;
    STUCK) fail "$rest" ;;
  esac
  [ "$line" != "$prev" ] || fail "no progress: round $round would repeat [$line]"
  prev=$line
  read -r -a CELLS <<< "$rest"
  tag=w_${NG}_CPRIME_r${round}_$(date +%m%d_%H%M%S)
  case $what in
    TUNEGEN)
      SEL_TAG=${tag}_tunegen bash $SEL/sel_run.sh $NG C tune "${CELLS[@]}" || fail "tune answers round $round (log sel_${tag}_tunegen.log)" ;;
    TUNE)
      bash $SEL/sel_judge_batch.sh ${tag}_tune $NG tune $CAP --cells "${CELLS[@]}" --c-tune || {
        say "judge batch ${tag}_tune failed; one retry in 5 minutes"; sleep 300
        bash $SEL/sel_judge_batch.sh ${tag}_tuneb $NG tune $CAP --cells "${CELLS[@]}" --c-tune || fail "tune judge round $round (log judge_${tag}_tune*.log)"; } ;;
    MMLU)
      SEL_TAG=${tag}_mmlu bash $SEL/sel_run.sh $NG C mmlu7021 "${CELLS[@]}" || fail "mmlu round $round (log sel_${tag}_mmlu.log)" ;;
    TRIV)
      BOTH=(); ONLY808=()
      while read -r c w; do
        [ -n "$c" ] || continue
        if [ "$w" = sel808 ]; then ONLY808+=($c); else BOTH+=($c); fi
      done < <(need_triv_answers "${CELLS[@]}")
      if [ ${#BOTH[@]} -gt 0 ]; then
        SEL_TAG=${tag}_triv bash $SEL/sel_run.sh $NG C triv "${BOTH[@]}" || fail "triv answers round $round (log sel_${tag}_triv.log)"
      fi
      if [ ${#ONLY808[@]} -gt 0 ]; then
        SEL_TRIV_SPLITS=sel808 SEL_TAG=${tag}_triv808 bash $SEL/sel_run.sh $NG C triv "${ONLY808[@]}" || fail "triv sel808 answers round $round (log sel_${tag}_triv808.log)"
      fi
      mapfile -t IDS < <(cell_ids "${CELLS[@]}")
      [ ${#IDS[@]} -eq ${#CELLS[@]} ] || fail "cell ids"
      bash $SEL/sel_judge_batch.sh ${tag}_triv $NG triv $CAP --dir C --cells "${IDS[@]}" || {
        say "judge batch ${tag}_triv failed; one retry in 5 minutes"; sleep 300
        bash $SEL/sel_judge_batch.sh ${tag}_trivb $NG triv $CAP --dir C --cells "${IDS[@]}" || fail "triv judge round $round (log judge_${tag}_triv*.log)"; } ;;
    GSM)
      SEL_TAG=${tag}_gsm bash $SEL/sel_run.sh $NG C gsm1319 "${CELLS[@]}" || fail "gsm round $round (log sel_${tag}_gsm.log)" ;;
    *) fail "unknown decision [$line]" ;;
  esac
done
fail "30 rounds without a final pick"
