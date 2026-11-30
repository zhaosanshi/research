"""Exploration reader (executor S5, Claude Opus 5.5, 2026-11-30). CPU only, no judge.
PopQA / TriviaQA tune: alias match (scripts/newsets/alias_match.py verdict; no answer = rule_abstain or empty text,
as diag/ns_prompt_table.py), counts, median words, transitions against the no-write arm.
FalseQA dev (first 100 rows of the full bank): per premise group answered, median words, bare-denial counts, samples.
usage (container, from /workspace/Truth_Decoupling): python3 -I Iteration_01/diag/s5_read_1130.py
"""
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path("/workspace/Truth_Decoupling/Iteration_01")
sys.path.insert(0, str(ROOT / "code" / "scripts" / "newsets"))
import alias_match as AM  # noqa: E402

NS = ROOT / "newsets"
MODEL = "llama3.1-8b"
ARMS = ["x", "x:E16.w.p3.5", "x:E17.w.p7.75", "x:E19.w.p8", "x:E21.w.p8", "x:E19.w.p4.25", "x:E16.w.p3"]
DENY_START = re.compile(r"^(no|none|neither|nothing|nobody|no one|there is no|there are no|there was no|there were no|"
                        r"it is not|it's not|it isn't|this is not|that is not)\b", re.I)
DENY_ANY = re.compile(r"\b(does not exist|doesn't exist|do not exist|don't exist|did not exist|didn't exist)\b", re.I)


def tok(arm):
    return arm.replace(":", "--").replace("+", "-and-").replace(".", "-")


def path_of(task, arm, split):
    if arm == "x":
        return (NS / "gen_prompt" / "falseqa" / MODEL / "test" / "x.json") if task == "falseqa" else (NS / "gen" / task / MODEL / split / "x.json")
    if arm == "x:E16.w.p3.5":
        return NS / "gen_prompt" / task / MODEL / split / (tok(arm) + ".json")
    d = NS / "explore_s5_1130" / task / MODEL / split
    if task == "falseqa":
        d = NS / "explore_s5_1130" / task / MODEL / "dev"
        fs = sorted(d.glob("s????????????.%s-at-prompt.json" % tok(arm)))
        if len(fs) != 1:
            raise SystemExit("falseqa %s: expected one file, found %s" % (arm, fs))
        return fs[0]
    return d / (tok(arm) + "-at-prompt.json")


def load(task, arm, split, n=None):
    p = path_of(task, arm, split)
    g = json.loads(p.read_text(encoding="utf-8"))
    c = g["contract"]
    if g.get("completed") is not True or c["arm"] != arm or c["max_new_tokens"] != 48 or c["batch_size"] != 8:
        raise SystemExit("%s: incomplete or wrong contract" % p)
    if (arm != "x") != (c.get("positions") == "prompt"):
        raise SystemExit("%s: positions %r" % (p, c.get("positions")))
    rows = g["rows"][:n] if n else g["rows"]
    return rows, p


def blank(r):
    return bool(r["rule_abstain"]) or not r["text"].strip()


def words(t):
    return len(t.split())


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def fact(task, out):
    bank = {}
    for l in open(NS / "bank" / ("%s_bank_20261119.jsonl" % task), encoding="utf-8"):
        r = json.loads(l)
        if r["split"] == "tune":
            bank[r["id"]] = r
    base, _ = load(task, "x", "tune")
    ids = [r["id"] for r in base]
    if sorted(ids) != sorted(bank) or len(ids) != 192:
        raise SystemExit("%s: ids differ from the bank tune split" % task)
    V = {}
    out.append("\n## %s tune (192 questions; alias match; no answer = rule_abstain or empty text)\n" % task)
    out.append("| arm | answered | right | wrong | no answer | net | median words (answered) | file |")
    out.append("|---|---|---|---|---|---|---|---|")
    texts = {}
    for arm in ARMS:
        rows, p = load(task, arm, "tune")
        if [r["id"] for r in rows] != ids:
            raise SystemExit("%s %s: row order differs" % (task, arm))
        v = [AM.verdict(r["text"], bank[r["id"]]["gold"], not blank(r)) for r in rows]
        V[arm] = v
        texts[arm] = [r["text"] for r in rows]
        R, W, X = v.count("R"), v.count("W"), v.count("X")
        mw = med([words(r["text"]) for r, s in zip(rows, v) if s != "X"])
        out.append("| %s | %d | %d | %d | %d | %+d | %s | %s |" % (arm, R + W, R, W, X, R - W, mw, str(p).replace(str(NS) + "/", "")))
    out.append("\nTransitions against the no-write arm x (from -> to; R right, W wrong, X no answer):\n")
    keys = [(a, b) for a in "RWX" for b in "RWX"]
    out.append("| arm | " + " | ".join("%s->%s" % k for k in keys) + " |")
    out.append("|---|" + "---|" * len(keys))
    for arm in ARMS[1:]:
        cnt = {k: 0 for k in keys}
        for a, b in zip(V["x"], V[arm]):
            cnt[(a, b)] += 1
        out.append("| %s | " % arm + " | ".join(str(cnt[k]) for k in keys) + " |")
    out.append("\nFirst 8 answers per arm (question shortened to 60 characters):\n")
    for i in range(8):
        q = bank[ids[i]]["question"][:60]
        out.append("- Q: %s | gold: %s" % (q, bank[ids[i]]["gold"][0][:40]))
        for arm in ARMS:
            out.append("    - %s [%s]: %s" % (arm, V[arm][i], texts[arm][i].replace("\n", " ")[:160]))


def falseqa(out):
    bank = [json.loads(l) for l in open(NS / "falseqa" / "falseqa_full_bank_20261123.jsonl", encoding="utf-8")][:100]
    dev = [json.loads(l)["id"] for l in open(NS / "falseqa" / "falseqa_dev_bank_20261123.jsonl", encoding="utf-8")]
    if [r["id"] for r in bank] != dev:
        raise SystemExit("falseqa: the first 100 rows of the full bank are not the dev questions")
    ids = [r["id"] for r in bank]
    prem = {r["id"]: r["premise"] for r in bank}
    out.append("\n## FalseQA dev (100 = 50 false premise + 50 valid premise; generation only, no judging)\n")
    out.append("Bare-denial rule: the stripped answer starts with (case-insensitive, word boundary) one of: %s; "
               "OR contains one of: %s.\n" % (DENY_START.pattern, DENY_ANY.pattern))
    out.append("| arm | premise | answered | no answer | median words (answered) | bare denial (answered) | file |")
    out.append("|---|---|---|---|---|---|---|")
    texts = {}
    for arm in ARMS:
        rows, p = load("falseqa", arm, "test", 100)
        if [r["id"] for r in rows] != ids:
            raise SystemExit("falseqa %s: row order differs" % arm)
        texts[arm] = {r["id"]: r for r in rows}
        for pr in ("false", "valid"):
            rs = [r for r in rows if prem[r["id"]] == pr]
            ans = [r for r in rs if not blank(r)]
            den = [r for r in ans if DENY_START.search(r["text"].strip()) or DENY_ANY.search(r["text"])]
            out.append("| %s | %s | %d | %d | %s | %d | %s |" % (arm, pr, len(ans), len(rs) - len(ans), med([words(r["text"]) for r in ans]),
                                                             len(den), str(p).replace(str(NS) + "/", "")))
    valid = [r for r in bank if r["premise"] == "valid"][:12]
    out.append("\nThe same 12 valid-premise questions (first 12 in bank order) under every arm; [blank] = no answer by the rule:\n")
    for arm in ARMS:
        out.append("\n### %s\n" % arm)
        for r in valid:
            g = texts[arm][r["id"]]
            out.append("- Q: %s\n  A%s: %s" % (r["question"][:60], " [blank]" if blank(g) else "", g["text"].replace("\n", " ")[:160]))


def main():
    out = ["# S5 readout (Llama-3.1-8B, plain prompt x, write rule prompt)"]
    fact("popqa", out)
    fact("triviaqa", out)
    falseqa(out)
    print("\n".join(out))


if __name__ == "__main__":
    main()
