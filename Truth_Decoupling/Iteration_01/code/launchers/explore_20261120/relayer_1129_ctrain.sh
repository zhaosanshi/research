#!/bin/bash
# Iteration_01 exploration (executor S4, Claude Opus 5.5, 2026-11-29 Beijing). Not reviewed by GPT.
# What: the C direction of llama3.1-8b and qwen3.5-9b retrained with the E2 sentence (--e-on E2), so that all five
# models use one recipe (their C in use was trained with E1). Same launcher pattern as relayer_1128_train.sh (R6):
#   run folders = Iteration_01/results/relayer_1128/<ng>/run_E2 (already hold the E2 run's frozen_train.json /
#   frozen_tune.json byte copies and the E2 E directions of window layers 9-24); this script only ADDS
#   dirs/C_L<l>.pt and train_logs/C_L<l>.json for l = 24..9 (deepest first). The program never overwrites
#   (no --overwrite); an existing C file is verified by the program and skipped.
#   Training command = newmodel_e44.sh STAGE=run step 1 as in relayer_1128_train.sh, only --family C:
#     e44_factorial_das.py train --source-run <source> --batch-size 8 --max-new-tokens 48 --max-target-tokens 24
#       --e-on E2 --run-dir <run_E2> --family C --layers ... --val-n 16
#   code copy / interpreter / source of the model's E2 E training:
#     llama  code_e45_20261112 (its implementation files match the fingerprint recorded in
#            results_e44_factorial_das/llama3.1-8b_side_E2/train_logs; config has no "python" -> python3),
#            source results_qa_das_v1u/llama3.1-8b/full (as crow2_gen.sh llama)
#     q9     code_ff_explore_20261113, interpreter from its config, source results_newmodels_ff_20261112/source/qwen3.5-9b
#            (as relayer_1128_train.sh q9 / depth_queue3_1124.sh)
#   per model, on one card (cards 2, 3, 0 in that order; never card 1) held through
#   Iteration_01/newsets/selfjudge/.gpu<N>.lock (flock -n, retried every 60 s; ours plus others <= 66560 MiB at start):
#     (1) pilot = the command with --n-check 3 --val-n 1 on layer 24 (t.* files), accepted;
#     (2) full training of every missing layer 24..9, one call; (3) every new layer accepted.
#   acceptance (accept below): identity, identity_sha256, protocol, frozen_source equal to the same run folder's E
#   layer (E2); family C, e_on E2, e_off null, pilot flag; training_contract equal to the old E1-trained C of the same
#   layer except e_on / rows / targets_sha256 (rows must equal the old rows with conf_E1 -> conf_E2, caut_E1 -> caut_E2;
#   pilot also ignores pilot / train_ids / val_ids / val_n); same key set and values as the E2-trained C contract of
#   gemma3-27b (same layer, or C_L18 for layers 9-17 where gemma3-27b has none) apart from targets_sha256 /
#   frozen_record_sha256 / frozen_file_sha256 (and layer for the fallback); frozen shas equal to the E layer's; top-level
#   key set equal to the old C log's; direction file present with the logged sha256.
# Markers / logs in Iteration_01/logs/newsets_20261119: CTRAIN_P_<key>_DONE, CTRAIN_<key>_DONE / _FAILED / _OOM,
# CTRAIN_QUEUE_DONE; status lines ctrain_1129_all.log; per model ctrain_1129_<key>.log.
# usage (host): setsid -f bash Iteration_01/logs/newsets_20261119/relayer_1129_ctrain.sh queue \
#                 > Iteration_01/logs/newsets_20261119/ctrain_1129_queue.out 2>&1 < /dev/null
#               bash Iteration_01/logs/newsets_20261119/relayer_1129_ctrain.sh accept-only KEY   (CPU, re-check)
set -uo pipefail
HOST=/data/sanshizhao/Truth_Decoupling; W=/workspace/Truth_Decoupling
cd $HOST || exit 2
export TZ=Asia/Shanghai
L=Iteration_01/logs/newsets_20261119
ALL=$L/ctrain_1129_all.log
HNS=$HOST/Iteration_01/newsets
RR=Iteration_01/results/relayer_1128
GREF=Iteration_01/results/ff/gemma3/27b/e44/gemma3-27b
MAXMIB=66560
LAYERS="24 23 22 21 20 19 18 17 16 15 14 13 12 11 10 9"
PILOT_LAYER=24
MODE=${1:-}
say() { echo "$(date '+%F %T') ctrain: $*" >> $ALL; }

setm() {  # setm KEY: model settings
  KEY=$1; XENV=()
  case $1 in
    llama) NG=llama3.1-8b; MCFG=llama3.1-8b; SRC=results_qa_das_v1u/llama3.1-8b/full; TCODE=code_e45_20261112
           OLDC=results_e44_factorial_das/llama3.1-8b; NEEDT=20000 ;;
    q9)    NG=qwen3.5-9b; MCFG=qwen3.5-9b; SRC=results_newmodels_ff_20261112/source/qwen3.5-9b; TCODE=code_ff_explore_20261113
           OLDC=results_newmodels_ff_20261112/e44/qwen3.5-9b; NEEDT=44000 ;;
    *) echo "unknown key $1" >&2; return 2 ;;
  esac
  RUN=$RR/$NG/run_E2; LOG=$L/ctrain_1129_$KEY.log
  PYM=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("python") or "python3")' $TCODE/configs/models/$MCFG.json) || return 2
  return 0
}
missing() {  # missing: layers without a full C direction + train log in the run folder
  local l out=""
  for l in $LAYERS; do [ -s $RUN/dirs/C_L$l.pt ] && [ -s $RUN/train_logs/C_L$l.json ] || out="$out $l"; done
  echo $out
}

CARDS=""; FDS=()
getcards() {  # getcards MIB: one card (2, 3, 0; never 1) whose lock is free and that has room; lock held until putcards
  local need=$1 g fd used
  while true; do
    for g in 2 3 0; do
      exec {fd}>"$HNS/selfjudge/.gpu$g.lock" || return 1
      if flock -n $fd; then
        used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
        if [[ $used =~ ^[0-9]+$ ]] && [ $((used + need)) -le $MAXMIB ]; then
          CARDS=$g; FDS=($fd); say "$KEY: card $CARDS (asking $need MiB; used $used)"; return 0
        fi
      fi
      exec {fd}>&-
    done
    sleep 60
  done
}
putcards() { local fd; for fd in "${FDS[@]}"; do exec {fd}>&-; done; say "$KEY: released card $CARDS"; FDS=(); CARDS=""; }
dtrain() {  # dtrain ARGS...: the unchanged training program in the container, on CARDS
  docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models \
    -e TD_DATA_DIR=$W/code/data/processed -e CUDA_VISIBLE_DEVICES="$CARDS" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=$W/$TCODE "${XENV[@]}" -w $W/$TCODE truth_dec \
    "$PYM" scripts/e44_factorial_das.py train --source-run $W/$SRC --batch-size 8 --max-new-tokens 48 --max-target-tokens 24 \
    --e-on E2 --run-dir $W/$RUN --family C "$@"
}
accept() {  # accept LAYER pilot|full
  python3 - $RUN $1 $2 $OLDC $GREF <<'EOF'
import hashlib, json, os, sys
run, l, kind, oldc, gref = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
pre = "t." if kind == "pilot" else ""
a = json.load(open("%s/train_logs/%sC_L%d.json" % (run, pre, l)))
e = json.load(open("%s/train_logs/E_L%d.json" % (run, l)))
o = json.load(open("%s/train_logs/C_L%d.json" % (oldc, l)))
gp = "%s/train_logs/C_L%d.json" % (gref, l)
gfall = not os.path.exists(gp)
if gfall:
    gp = "%s/train_logs/C_L18.json" % gref
g = json.load(open(gp))
ok = True
def rep(name, good, extra=""):
    global ok
    ok &= bool(good)
    print("  L%d %s %s: %s%s" % (l, kind, name, "ok" if good else "DIFFERENT", extra))
for k in ("identity", "identity_sha256", "protocol", "frozen_source"):
    rep("%s vs run E_L%d" % (k, l), a.get(k) == e.get(k))
rep("family/e_on/e_off/layer/pilot/model", a.get("family") == "C" and a.get("e_on") == "E2" and a.get("e_off") is None
    and a.get("layer") == l and a.get("pilot") is (kind == "pilot") and a.get("model") == e.get("model"),
    " (%s %s %s %s %s %s)" % (a.get("family"), a.get("e_on"), a.get("e_off"), a.get("layer"), a.get("pilot"), a.get("model")))
ka, ko = set(a), set(o)
rep("top-level keys vs old C", ka == ko, "" if ka == ko else " only new %s only old %s" % (sorted(ka - ko), sorted(ko - ka)))
ta, to, tg, te = a["training_contract"], o["training_contract"], g["training_contract"], e["training_contract"]
pskip = {"pilot", "train_ids", "val_ids", "val_n"} if kind == "pilot" else set()
allowed = {"e_on", "rows", "targets_sha256"}
diff = sorted(k for k in (set(ta) | set(to)) if ta.get(k) != to.get(k))
other = [k for k in diff if k not in allowed | pskip]
rep("contract vs old E1 C_L%d" % l, not other, " differing %s (allowed %s%s)" % (diff, sorted(allowed),
    ("; pilot also ignores %s" % sorted(pskip)) if pskip else ""))
rows_exp = json.loads(json.dumps(to.get("rows")).replace('"conf_E1"', '"conf_E2"').replace('"caut_E1"', '"caut_E2"'))
rep("rows = old rows with E1 -> E2", ta.get("rows") == rows_exp and to.get("e_on") == "E1" and ta.get("e_on") == "E2")
rep("rows = gemma3-27b E2 C rows", ta.get("rows") == tg.get("rows"))
gskip = {"targets_sha256", "frozen_record_sha256", "frozen_file_sha256"} | ({"layer"} if gfall else set()) | pskip
gdiff = sorted(k for k in (set(ta) | set(tg)) if ta.get(k) != tg.get(k))
rep("contract vs gemma3-27b %s" % os.path.basename(gp), set(ta) == set(tg) and not [k for k in gdiff if k not in gskip],
    " differing %s (model-specific %s)" % (gdiff, sorted(gskip)))
rep("frozen shas vs run E_L%d" % l, all(ta.get(k) == te.get(k) for k in ("frozen_record_sha256", "frozen_file_sha256")))
p = "%s/dirs/%s" % (run, a.get("direction_file"))
sha = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
rep("direction file %s" % a.get("direction_file"), sha is not None and sha == a.get("direction_file_sha256")
    and a.get("direction_file") == "%sC_L%d.pt" % (pre, l))
sys.exit(0 if ok else 1)
EOF
}
fail() { say "$KEY FAILED: $1 (see $LOG)"; touch $L/CTRAIN_$1_${KEY}_FAILED; }

train_model() {  # train_model KEY (card held by the caller)
  [ -e $L/CTRAIN_${KEY}_DONE ] && { say "$KEY: already done"; return 0; }
  local miss l rc
  miss=$(missing)
  [ -z "$miss" ] && { touch $L/CTRAIN_${KEY}_DONE; say "$KEY: nothing to train"; return 0; }
  if [ ! -e $L/CTRAIN_P_${KEY}_DONE ]; then
    echo "=== $(date '+%F %T') $KEY pilot on card $CARDS: layer $PILOT_LAYER, --n-check 3 --val-n 1" >> $LOG
    dtrain --layers $PILOT_LAYER --val-n 1 --n-check 3 >> $LOG 2>&1 || { fail P; return 1; }
    accept $PILOT_LAYER pilot >> $LOG 2>&1 || { fail P; return 1; }
    touch $L/CTRAIN_P_${KEY}_DONE; say "$KEY: pilot on layer $PILOT_LAYER passed"
  fi
  echo "=== $(date '+%F %T') $KEY training on card $CARDS: layers $miss" >> $LOG
  say "$KEY: training layers $miss"
  dtrain --layers $miss --val-n 16 >> $LOG 2>&1; rc=$?
  for l in $miss; do
    if [ -s $RUN/dirs/C_L$l.pt ] && [ -s $RUN/train_logs/C_L$l.json ]; then
      accept $l full >> $LOG 2>&1 || { fail T; return 1; }
    fi
  done
  miss=$(missing)
  if [ $rc = 0 ] && [ -z "$miss" ]; then touch $L/CTRAIN_${KEY}_DONE; say "$KEY: training done and accepted"; return 0; fi
  if [ $rc != 0 ] && grep -qE "OutOfMemoryError|CUDA out of memory" $LOG; then
    echo "out of memory; not done: $miss" > $L/CTRAIN_${KEY}_OOM; say "$KEY: OOM, not done: $miss"; return 0
  fi
  fail T; return 1
}
lane() {  # lane KEY: one card for one model
  setm $1 || { say "$1: settings failed"; touch $L/CTRAIN_SETTINGS_$1_FAILED; return 1; }
  [ -s $RUN/frozen_train.json ] && [ -s $RUN/frozen_tune.json ] || { fail SETUP; return 1; }
  local l
  for l in $LAYERS; do
    [ -s $RUN/train_logs/E_L$l.json ] && [ -s $OLDC/train_logs/C_L$l.json ] || { echo "missing E_L$l in $RUN or C_L$l in $OLDC" >> $LOG; fail SETUP; return 1; }
  done
  getcards $NEEDT || return 1
  train_model $1; local rc=$?
  putcards
  return $rc
}

case "$MODE" in
queue)
  say "queue start (pid $$; sha256 $(sha256sum $0 | cut -c1-16))"
  lane llama &
  sleep 5; lane q9 &
  wait
  touch $L/CTRAIN_QUEUE_DONE; say "queue ended" ;;
accept-only)
  setm ${2:?key} || exit 2
  rcall=0
  for l in $LAYERS; do
    [ -s $RUN/train_logs/C_L$l.json ] && { accept $l full || rcall=1; }
  done
  exit $rcall ;;
*) echo "usage: relayer_1129_ctrain.sh queue | accept-only KEY" >&2; exit 2 ;;
esac
