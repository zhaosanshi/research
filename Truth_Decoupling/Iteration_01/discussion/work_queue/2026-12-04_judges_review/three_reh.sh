#!/bin/bash
# three_reh.sh -- main session (Claude Fable 5.2), 2026-12-04 Beijing. One-off rehearsal of the third-judge flow
# (SPEC5, mirror code select_dev_Z1) on REAL cached replies, in a scratch tree only
# (results/sel_1203/dev_main/three_reh): for each named live batch, a copy of its manifest (new batch name, scratch
# records dir, two more seed cache dirs: the second judge's fill cache and the scratch fill cache of the third judge)
# goes through   plan (three configs) -> sel_third.py plan -> the sender for the THIRD judge with --only-inputs (the
# only paid step; the first two judges' replies are already stored) -> sel_third.py decide -> cache-only.
# Nothing live is written. Run on the host from the project root:
#   [THREE_REH_DIR=name] [THREE_REH_CFG3=config] bash Iteration_01/results/sel_1203/dev_main/three_reh.sh CAP_CREDITS_PER_BATCH BATCH [BATCH ...]
# THREE_REH_DIR: the scratch tree under dev_main (default three_reh); THREE_REH_CFG3: the third judge's config;
# THREE_REH_KEY3: the key file of the third judge's endpoint (container path; default the gateway key file).
set -uo pipefail
cd /data/sanshizhao/Truth_Decoupling || exit 2
W=/workspace/Truth_Decoupling
O=Iteration_01/results/sel_1203
REH=$O/dev_main/${THREE_REH_DIR:-three_reh}
DEV=Iteration_01/code/select_dev_Z1
CFG=Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json
CFG2=Iteration_01/code/configs/judges/two_axis_v6_opus55.json
CFG3=${THREE_REH_CFG3:-$O/dev_Z1/configs/two_axis_v6_gemini31pro.json}
OPUS_CACHE=$O/judge_opus/cache/_fill/two_axis_v6_opus55
JD=$REH/judge
THIRD_CACHE=$JD/cache/_fill/$(basename $CFG3 .json)
KEY3=${THREE_REH_KEY3:-$W/logs/.copilot_key}
[[ $KEY3 =~ ^/[A-Za-z0-9._/-]+$ ]] || { echo "three_reh: key file path" >&2; exit 2; }
CAP=${1:?cap in credits per batch}; shift
[[ $CAP =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "three_reh: cap" >&2; exit 2; }
[ $# -ge 1 ] || { echo "three_reh: no batch" >&2; exit 2; }
[ -f $CFG3 ] || { echo "three_reh: no third config $CFG3" >&2; exit 2; }
mkdir -p $JD/requests $JD/third $THIRD_CACHE $REH/logs || exit 2
D=(docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -e SEL_JUDGE_DIR=$W/$JD -w $W truth_dec python3 -I -B)
rc_all=0
for b in "$@"; do
  [[ $b =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "three_reh: batch name" >&2; exit 2; }
  name=reh3_$b
  L=$REH/logs/run_$b.log
  : > $L
  python3 -I -B - "$O/judge/requests/$b.json" "$JD/requests/$name.json" "$REH/records" "$name" "$OPUS_CACHE" "$THIRD_CACHE" <<'PY' || exit 2
import hashlib, json, os, shutil, sys
src, dst, rec, name, opus, third = sys.argv[1:7]
m = json.load(open(src))
m["batch"] = name
live_rec = m["records_dir"]
m["records_dir"] = rec
for e in m.get("entries") or []:
    a = os.path.join(live_rec, e["model"], "_orders", e["kind"] + ".json")
    b = os.path.join(rec, e["model"], "_orders", e["kind"] + ".json")
    if os.path.isfile(a) and not os.path.isfile(b):
        os.makedirs(os.path.dirname(b), exist_ok=True)
        shutil.copyfile(a, b)
ev = dict(m.get("evidence_sources") or {})
ev["seed_caches"] = list(ev.get("seed_caches") or []) + [opus, third]
m["evidence_sources"] = ev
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
  step() { echo "== $(date '+%T') $*" >> $L; }
  MAN=$JD/requests/$name.json
  ONLY=$JD/third/only_inputs_$name.json
  ok=1
  step "plan"
  timeout 7200 "${D[@]}" $DEV/sel_judge.py --manifest $MAN --config $CFG --second-config $CFG2 --third-config $CFG3 --new-contract --screen none --full --plan >> $L 2>&1 || ok=0
  if [ $ok = 1 ]; then step "third plan"; timeout 3600 "${D[@]}" $DEV/sel_third.py plan --batch $name --config $CFG --second-config $CFG2 --third-config $CFG3 --out $ONLY >> $L 2>&1 || ok=0; fi
  if [ $ok = 1 ]; then step "third fill"; timeout 7200 "${D[@]}" $DEV/sel_judge_fill.py --batch $name --config $CFG3 --only-inputs $ONLY --key-file $KEY3 --cap-credits $CAP --workers 6 >> $L 2>&1 || { sleep 20; timeout 7200 "${D[@]}" $DEV/sel_judge_fill.py --batch $name --config $CFG3 --only-inputs $ONLY --key-file $KEY3 --cap-credits $CAP --workers 6 >> $L 2>&1 || ok=0; }; fi
  if [ $ok = 1 ]; then step "third decide"; timeout 3600 "${D[@]}" $DEV/sel_third.py decide --batch $name --config $CFG --second-config $CFG2 --third-config $CFG3 >> $L 2>&1 || ok=0; fi
  if [ $ok = 1 ]; then step "cache-only"; timeout 7200 "${D[@]}" $DEV/sel_judge.py --manifest $MAN --config $CFG --second-config $CFG2 --third-config $CFG3 --new-contract --screen none --full --cache-only >> $L 2>&1 || ok=0; fi
  echo "$(date '+%F %T') $b ok $ok after $(( $(date +%s) - t0 )) s | last step: $(grep '^== ' $L | tail -1) | $(grep -E 'Traceback|Error|refus|sel_third:|still without' $L | tail -2 | cut -c1-300)"
  [ $ok = 1 ] || { rc_all=1; break; }
done
if [ $rc_all = 0 ]; then
  timeout 3600 "${D[@]}" $DEV/sel_third.py verify --config $CFG --second-config $CFG2 --third-config $CFG3 > $REH/logs/verify.log 2>&1
  echo "$(date '+%F %T') verify rc $?"
fi
exit $rc_all
