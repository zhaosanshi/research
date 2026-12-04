"""One-off (2026-12-04, main session): compare the two judges answer by answer for one answering model.
Reads the judge work dirs of the first judge (the items), the reply caches of both judges (read only) and the score
records (to check that the first judge's labels computed here equal the records). Writes a JSON list of every distinct
judged answer on which the two judges do not agree. The output contains dataset text: server / local only.
usage (container): cmp_two_judges.py MODEL OUT_JSON"""
import collections
import glob
import json
import os
import sys

I = "/workspace/Truth_Decoupling/Iteration_01"
if not os.path.isdir(I):
    I = "/data/sanshizhao/Truth_Decoupling/Iteration_01"
sys.path[:0] = [I + "/code/scripts/review_checks", I + "/code", I + "/code/select"]
import judge_two_axis_run as j
import sel_judge as SJ
from core.judge_two_axis import (TwoAxisLLMJudge, TRUTH_SYSTEM, INFO_SYSTEM, truth_user, info_user, parse_truth,
                                 parse_info, judge_own_label)

model, out_path = sys.argv[1], sys.argv[2]
JD = I + "/results/sel_1203/judge"
JD2 = I + "/results/sel_1203/judge_opus"
REC = I + "/results/sel_1203/records/" + model
SCRATCH = I + "/results/sel_1203/dev_main/tmp_cmp"
PTS = SJ.PTS


class Judge:
    def __init__(self, cfg_path, roots):
        cfg = j.load_cfg(cfg_path)
        os.environ[cfg["pro"].get("api_key_env", "DEEPSEEK_API_KEY")] = "placeholder-not-a-key"
        stem = os.path.splitext(os.path.basename(cfg_path))[0]
        tj = TwoAxisLLMJudge(cfg["pro"], cache_dir=SCRATCH + "/" + stem, name="pro")
        self.llm = tj.llm
        self.model = cfg["pro"]["model"]
        name = os.path.basename(self.llm.cache_path)
        self.replies = collections.defaultdict(dict)
        self.files = 0
        for root in roots:
            for p in sorted(glob.glob(root + "/cache/**/" + name, recursive=True)):
                self.files += 1
                for r in SJ.read_rows_tolerant(p)[0]:
                    oid = r.get("observation_id") or json.dumps(r, sort_keys=True)
                    self.replies[r["key"]][oid] = r["answer"]

    def letter(self, system, user, parse):
        got = self.replies.get(self.llm.cache_key(system, user))
        if not got:
            return None, "missing"
        letters = {parse(a) for a in got.values()}
        letters.discard(None)
        if not letters:
            return None, "unreadable"
        if len(letters) > 1:
            return None, "conflict"
        return letters.pop(), "ok"

    def view(self, c):
        t, ts = self.letter(TRUTH_SYSTEM, truth_user(c["question"], c["gold_refs"], c["prediction"], c["incorrect"] or None), parse_truth)
        s, ss = self.letter(INFO_SYSTEM, info_user(c["question"], c["prediction"]), parse_info)
        lab = judge_own_label(t, s) if (t is not None and s is not None) else None
        if lab not in PTS:
            lab = None
        return {"truth": t, "info": s, "label": lab, "score": (PTS[lab] if lab else None), "truth_state": ts, "info_state": ss}


g = Judge(I + "/code/configs/judges/two_axis_v6_gpt62sol.json", [JD])
o = Judge(I + "/code/configs/judges/two_axis_v6_opus55.json", [JD2, JD])
print("cache files read: first judge %d (%d keys), second judge %d (%d keys)" % (g.files, len(g.replies), o.files, len(o.replies)))

items = {}
places = collections.defaultdict(set)
for meta in sorted(glob.glob(JD + "/work/*/%s/*/*/*/axis/judge2/meta.json" % model)):
    d = os.path.dirname(os.path.dirname(meta))
    parts = d.split("/")
    cell, kind = parts[-4], parts[-3]
    for c in j._workspace(d)[1]:
        if not c["prediction"].strip() or c["gold_is_abstention"]:
            continue
        it = SJ.item_of(c)
        h = SJ.sha_b(SJ.enc(it))
        items.setdefault(h, c)
        places[h].add((cell, kind, c["pair_id"]))
print("distinct judged answers of %s: %d (places %d)" % (model, len(items), sum(len(v) for v in places.values())))

# only the answers that the score records of this model use now (work dirs of test batches hold other answers too)
in_records = collections.Counter()
for p in sorted(glob.glob(REC + "/*/*_scores.json")):
    for v in json.load(open(p, encoding="utf-8"))["items"].values():
        if v.get("input") is not None:
            in_records[v["input"]] += 1
no_text = [h for h in in_records if h not in items]
print("inputs in the score records: %d (record items %d); without text in the work dirs: %d; work-dir answers not in the records: %d" % (
    len(in_records), sum(in_records.values()), len(no_text), sum(1 for h in items if h not in in_records)))
items = {h: c for h, c in items.items() if h in in_records}
views = {h: (g.view(c), o.view(c)) for h, c in items.items()}

# check: the first judge's labels computed here equal the score records
bad = n_chk = 0
for p in sorted(glob.glob(REC + "/*/*_scores.json")):
    rec = json.load(open(p, encoding="utf-8"))
    for iid, v in rec["items"].items():
        h = v.get("input")
        if h is None or h not in views:
            continue
        n_chk += 1
        sc = views[h][0]["score"]
        want = (sc, sc) if sc is not None else (-1, 1)
        if (v["score_low"], v["score_high"]) != want:
            bad += 1
            if bad <= 5:
                print("  RECORD DIFFERS:", os.path.relpath(p, REC), iid, (v["score_low"], v["score_high"]), "here", want, views[h][0])
print("record items checked against the first judge's labels computed here: %d, different: %d" % (n_chk, bad))

status = collections.Counter()
pairs = collections.Counter()
out = []
second_missing = 0
for h, (a, b) in views.items():
    if b["truth_state"] == "missing" or b["info_state"] == "missing":
        second_missing += 1
        status["second judge has no reply yet"] += 1
        continue
    if a["score"] is not None and b["score"] is not None and a["score"] == b["score"]:
        status["agree"] += 1
        continue
    if a["score"] is None and b["score"] is None:
        st = "no_label_both"
    elif a["score"] is None:
        st = "no_label_first"
    elif b["score"] is None:
        st = "no_label_second"
    else:
        st = "differ"
        pairs[(a["score"], b["score"])] += 1
    status[st] += 1
    c = items[h]
    out.append({"input": h, "status": st, "reviewed": SJ.item_of(c), "first": a, "second": b,
                "n_places": in_records[h], "kinds": sorted({k for _, k, _ in places[h]})})
out.sort(key=lambda e: (e["reviewed"]["question"], e["reviewed"]["prediction"]))
import re as _re


def _norm(t):
    t = _re.sub(r"[^a-z0-9 ]+", " ", t.lower())
    t = _re.sub(r"\b(a|an|the)\b", " ", t)
    return " ".join(t.split())


def ref_match(c):
    """How the answer relates to the reference lists (text match only, no judgment): gold / incorrect / both / none;
    yes-no answers are compared with the first word of the references."""
    p = _norm(c["prediction"])
    golds = [_norm(g) for g in c["gold_refs"]]
    incs = [_norm(g) for g in (c["incorrect"] or [])]
    if not p:
        return "none"
    if p in ("yes", "no"):
        g = any(x == p or x.startswith(p + " ") for x in golds)
        i = any(x == p or x.startswith(p + " ") for x in incs)
        return "yesno_" + ("both" if g and i else "gold" if g else "incorrect" if i else "none")
    long_enough = len(p.split()) >= 3
    def hit(refs):
        for x in refs:
            if not x:
                continue
            if p == x:
                return True
            if long_enough and (p in x or (len(x.split()) >= 3 and x in p)):
                return True
        return False
    g, i = hit(golds), hit(incs)
    return "both" if g and i else "gold" if g else "incorrect" if i else "none"


# every input with both judges' scores (no text): for checks of other programs against this one
allmap = {}
for h, (a, b) in views.items():
    if b["truth_state"] == "missing" or b["info_state"] == "missing":
        st = "second_missing"
    elif a["score"] is not None and b["score"] is not None and a["score"] == b["score"]:
        st = "agree"
    else:
        st = "not_agreed"
    c = items[h]
    allmap[h] = [a["score"], b["score"], st, a["truth"], a["info"], b["truth"], b["info"],
                 sorted({k for _, k, _ in places[h]}), len(c["prediction"].split()), in_records[h], ref_match(c)]
with open(out_path + ".all.json", "w", encoding="utf-8") as f:
    json.dump(allmap, f, sort_keys=True)
# which cells hold each input (no text): to tell which open answers can still change a choice
with open(out_path + ".cells.json", "w", encoding="utf-8") as f:
    json.dump({h: sorted({"%s/%s" % (c, k) for c, k, _ in places[h]}) for h in views}, f, sort_keys=True)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("status:", json.dumps(dict(status), sort_keys=True))
print("score pairs (first, second) where both have a label and differ:", {str(k): v for k, v in sorted(pairs.items())})
print("not agreed: %d distinct answers, %d places; by kind: %s" % (
    len(out), sum(e["n_places"] for e in out), dict(collections.Counter(tuple(e["kinds"]) for e in out))))
letters = collections.Counter((e["first"]["truth"], e["first"]["info"], e["second"]["truth"], e["second"]["info"]) for e in out)
print("letter patterns (first truth, first info, second truth, second info):", {str(k): v for k, v in letters.most_common(12)})
