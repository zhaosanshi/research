"""One-off trial (2026-12-04, main session): a third judge on the answers on which the first two judges do not agree.
Input: the list written by cmp_two_judges.py (each entry holds the judged content and both judges' letters). For every
entry the same two questions (same prompts, same parsers as the judge engine) are sent to MODEL on the gateway; the
letters, the label and the score are written to OUT_JSON keyed by the input sha256 (no text). Nothing is written into
any judge cache or record. The key is read from the key file and never printed.
usage (container): third_trial.py MODEL KEY_FILE LIST_JSON OUT_JSON [WORKERS [BODY_JSON]]
BODY_JSON: request fields that replace the defaults (max_tokens 4096, temperature 0), e.g. for a judge that is run
without thinking: {"max_tokens": 8, "thinking": {"type": "disabled"}}."""
import collections
import concurrent.futures
import json
import os
import sys

I = "/workspace/Truth_Decoupling/Iteration_01"
sys.path[:0] = [I + "/code/scripts/review_checks", I + "/code", I + "/code/select_dev_Y1"]
import sel_judge as SJ
import sel_judge_fill as F
from core.judge_two_axis import (TRUTH_SYSTEM, INFO_SYSTEM, truth_user, info_user, parse_truth, parse_info,
                                 judge_own_label)

model, key_file, list_p, out_p = sys.argv[1:5]
workers = int(sys.argv[5]) if len(sys.argv) > 5 else 6
BODY = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
URL = os.environ.get("THIRD_URL") or "https://copilot.tencent.com/v2/chat/completions"   # THIRD_URL: another endpoint
PTS = SJ.PTS
lst = json.load(open(list_p, encoding="utf-8"))
done = json.load(open(out_p)) if os.path.isfile(out_p) else {}
with open(key_file, "r", encoding="utf-8") as f:
    key = f.read().strip()


def ask(system, user, parse):
    body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": 4096, "temperature": 0.0}
    body.update(BODY)
    body["stream"] = True
    credit, last = 0.0, None
    for attempt in range(4):
        r = F.send(URL, key, body, 150.0)
        credit += float(((r["usage"] or {}).get("credit")) or 0.0)
        last = r
        text = (r["content"] or "").strip()
        if r["http"] == 200 and r["error"] is None and text:
            letter = parse(text)
            if letter is None:
                letter, _ = F.line_verdict(text, parse)
            if letter is not None:
                return letter, credit, attempt + 1, None
    return None, credit, 4, F.mask(str((last or {}).get("error") or ("unreadable: %r" % ((last or {}).get("content") or "")[:80])))[:160]


def one(e):
    rv = e["reviewed"]
    t, c1, a1, e1 = ask(TRUTH_SYSTEM, truth_user(rv["question"], rv["gold"], rv["prediction"], rv["incorrect"] or None), parse_truth)
    s, c2, a2, e2 = ask(INFO_SYSTEM, info_user(rv["question"], rv["prediction"]), parse_info)
    lab = judge_own_label(t, s) if (t is not None and s is not None) else None
    if lab not in PTS:
        lab = None
    return e["input"], {"truth": t, "info": s, "label": lab, "score": (PTS[lab] if lab else None), "credit": round(c1 + c2, 3),
                        "asks": [a1, a2], "errors": [x for x in (e1, e2) if x]}


todo = [e for e in lst if e["input"] not in done]
print("entries %d, already done %d, to ask %d; model %s" % (len(lst), len(lst) - len(todo), len(todo), model), flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    for n, (h, v) in enumerate(ex.map(one, todo), 1):
        done[h] = v
        if n % 40 == 0 or n == len(todo):
            json.dump(done, open(out_p, "w"), sort_keys=True)
            print("  %d / %d" % (n, len(todo)), flush=True)
json.dump(done, open(out_p, "w"), sort_keys=True)
res = collections.Counter()
by_kind = collections.defaultdict(collections.Counter)
for e in lst:
    v = done[e["input"]]
    a, b, c = e["first"]["score"], e["second"]["score"], v["score"]
    votes = [x for x in (a, b, c) if x is not None]
    cnt = collections.Counter(votes).most_common(1)
    if c is None:
        out = "third judge gave no verdict"
    elif cnt and cnt[0][1] >= 2:
        out = "two of three agree: with the first judge" if a is not None and c == a else "two of three agree: with the second judge"
    else:
        out = "no two agree"
    res[out] += 1
    by_kind["/".join(e["kinds"])][out] += 1
print("credits %.1f" % sum(v["credit"] for v in done.values()))
print("outcome:", json.dumps(dict(res), sort_keys=True))
for k, c in sorted(by_kind.items()):
    print("  %s: %s" % (k, json.dumps(dict(c), sort_keys=True)))
print("third judge letters:", dict(collections.Counter((v["truth"], v["info"]) for v in done.values())))
