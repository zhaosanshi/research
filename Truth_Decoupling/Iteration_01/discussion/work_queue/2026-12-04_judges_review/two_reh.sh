#!/bin/bash
# two_reh.sh -- main session (Claude Fable 5.2), 2026-12-04 Beijing. One-off rehearsal of the two-judge records on REAL
# cached replies, in a scratch tree only (results/sel_1203/dev_main/two_reh): for each named live batch, a copy of its
# manifest (new batch name, scratch records dir, one more seed cache dir = the second judge's fill cache) is built into
# score records by the mirror code select_dev_Y1 with both judge configs, --cache-only (no wire call, no key).
# Nothing live is written. Run on the host from the project root:
#   bash Iteration_01/results/sel_1203/dev_main/two_reh.sh BATCH [BATCH ...]
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
W=/workspace/Truth_Decoupling
O=Iteration_01/results/sel_1203
REH=$O/dev_main/two_reh
DEV=Iteration_01/code/select_dev_Y1
CFG=Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json
CFG2=Iteration_01/code/configs/judges/two_axis_v6_opus55.json
OPUS_CACHE=$O/judge_opus/cache/_fill/two_axis_v6_opus55
JD=$REH/judge
mkdir -p $JD/requests $REH/logs || exit 2
[ $# -ge 1 ] || { echo "two_reh: no batch" >&2; exit 2; }
rc_all=0
for b in "$@"; do
  [[ $b =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "two_reh: batch name" >&2; exit 2; }
  name=reh2_$b
  python3 -I -B - "$O/judge/requests/$b.json" "$JD/requests/$name.json" "$REH/records" "$name" "$OPUS_CACHE" <<'PY' || exit 2
import json, os, sys
src, dst, rec, name, opus = sys.argv[1:6]
m = json.load(open(src))
m["batch"] = name
live_rec = m["records_dir"]
m["records_dir"] = rec
# the order files of the live records (written by the adopt step) are copied into the scratch records dir, so that the
# rehearsed records carry the same order sha256 as the live ones (sel_judge.py writes its own file only when none is there)
import shutil
for e in m.get("entries") or []:
    a = os.path.join(live_rec, e["model"], "_orders", e["kind"] + ".json")
    b = os.path.join(rec, e["model"], "_orders", e["kind"] + ".json")
    if os.path.isfile(a) and not os.path.isfile(b):
        os.makedirs(os.path.dirname(b), exist_ok=True)
        shutil.copyfile(a, b)
ev = dict(m.get("evidence_sources") or {})
ev["seed_caches"] = list(ev.get("seed_caches") or []) + [opus]
m["evidence_sources"] = ev
# what a fresh export would store: the upper bound of the baseline record that THIS run compares with (the rehearsed
# two-judge baseline in the scratch records dir), not the one of the live single-judge record
import hashlib
fixed = 0
for e in m.get("entries") or []:
    if e.get("cell") == "x" or e.get("baseline_net_high") is None:
        continue
    bp = os.path.join(rec, e["model"], "x", {"tune": "tune_scores", "triv": "triv_scores"}[e["kind"]] + ".json")
    if not os.path.isfile(bp):
        continue
    raw = open(bp, "rb").read()
    e["baseline_net_high"] = sum(x["score_high"] for x in json.loads(raw)["items"].values())
    e["baseline_record"] = {"path": bp, "sha256": hashlib.sha256(raw).hexdigest()}
    fixed += 1
json.dump(m, open(dst, "w"))
print("manifest", name, "entries", len(m.get("entries") or []), "baseline bound taken from the rehearsed baseline:", fixed)
PY
  t0=$(date +%s)
  timeout 7200 docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -e SEL_JUDGE_DIR=$W/$JD -w $W truth_dec python3 -I -B \
    $DEV/sel_judge.py --manifest $JD/requests/$name.json --config $CFG --second-config $CFG2 --new-contract --screen none \
    --full --cache-only > $REH/logs/run_$b.log 2>&1
  rc=$?
  echo "$(date '+%F %T') $b rc $rc after $(( $(date +%s) - t0 )) s | $(grep -c ' unit ' $REH/logs/run_$b.log) unit lines | $(grep -E 'cache-only:|Traceback|Error|refus' $REH/logs/run_$b.log | tail -2 | cut -c1-300)"
  [ $rc -eq 0 ] || { rc_all=1; break; }
done
exit $rc_all
