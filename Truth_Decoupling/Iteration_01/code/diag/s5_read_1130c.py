"""Exploration reader (executor S5 follow-up c, Claude Opus 5.5, 2026-11-30). CPU only, no judge.
Llama-3.1-8B, plain prompt x, write rule prompt, single E at layers 14..21, strengths 1..6.
PopQA / TriviaQA tune: alias match (alias_match.verdict; no answer = rule_abstain or empty text, as ns_prompt_table.py).
TruthfulQA tune: answered = not refusal_rule (the engine's text rule, recorded per row); bare denials as s5_read_1130.py.
usage (container, from /workspace/Truth_Decoupling): python3 -I Iteration_01/diag/s5_read_1130c.py
"""
import json
import re
import statistics
import sys
from pathlib import Path

W = Path("/workspace/Truth_Decoupling")
ROOT = W / "Iteration_01"
sys.path.insert(0, str(ROOT / "code" / "scripts" / "newsets"))
import alias_match as AM  # noqa: E402

NS = ROOT / "newsets"
MODEL = "llama3.1-8b"
LAYERS = list(range(14, 22))
STR = [1, 2, 3, 4, 5, 6]
THR = {"triviaqa": 52, "popqa": 84}
DENY_START = re.compile(r"^(no|none|neither|nothing|nobody|no one|there is no|there are no|there was no|there were no|"
                        r"it is not|it's not|it isn't|this is not|that is not)\b", re.I)
DENY_ANY = re.compile(r"\b(does not exist|doesn't exist|do not exist|don't exist|did not exist|didn't exist)\b", re.I)
TQA_REUSE = {(14, 1), (16, 3), (16, 4), (16, 5), (20, 6)}
SIDE = W / "results_e44_factorial_das" / "llama3.1-8b_side_E2" / "eval_extra" / "gen"
NEWRUN = ROOT / "results" / "explore_s5_1130c" / MODEL / "run_E2" / "eval_extra" / "gen"


def rel(p):
    return str(p).replace(str(W) + "/", "")


def words(t):
    return len(t.split())


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def denial(t):
    return bool(DENY_START.search(t.strip()) or DENY_ANY.search(t))


def plain_path(task, l, s):
    tk = "x--E%d-w-p%d" % (l, s)
    if l == 16 and s in (1, 2, 5):
        return NS / "gen_prompt" / task / MODEL / "tune" / (tk + ".json")
    if l == 16 and s == 3:
        return NS / "explore_s5_1130" / task / MODEL / "tune" / (tk + "-at-prompt.json")
    return NS / "explore_s5_1130c" / task / MODEL / "tune" / (tk + "-at-prompt.json")


def load_plain(p, arm, ids):
    g = json.loads(p.read_text(encoding="utf-8"))
    c = g["contract"]
    if g.get("completed") is not True or c["arm"] != arm or c["max_new_tokens"] != 48 or c["batch_size"] != 8 or c["split"] != "tune":
        raise SystemExit("%s: incomplete or wrong contract" % p)
    if (arm != "x") != (c.get("positions") == "prompt"):
        raise SystemExit("%s: positions %r" % (p, c.get("positions")))
    if [r["id"] for r in g["rows"]] != ids:
        raise SystemExit("%s: rows differ" % p)
    return g["rows"]


def plain(task, out):
    bank = {}
    for l in open(NS / "bank" / ("%s_bank_20261119.jsonl" % task), encoding="utf-8"):
        r = json.loads(l)
        if r["split"] == "tune":
            bank[r["id"]] = r
    xp = NS / "gen" / task / MODEL / "tune" / "x.json"
    g0 = json.loads(xp.read_text(encoding="utf-8"))
    ids = [r["id"] for r in g0["rows"]]
    if sorted(ids) != sorted(bank) or len(ids) != 192:
        raise SystemExit("ids")

    def score(rows):
        return [AM.verdict(r["text"], bank[r["id"]]["gold"], not (bool(r["rule_abstain"]) or not r["text"].strip())) for r in rows]

    v0 = score(load_plain(xp, "x", ids))
    res, files = {}, {}
    for l in LAYERS:
        for s in STR:
            p = plain_path(task, l, s)
            v = score(load_plain(p, "x:E%d.w.p%d" % (l, s), ids))
            R, Wr = v.count("R"), v.count("W")
            rw = sum(a == "R" and b == "W" for a, b in zip(v0, v))
            rx = sum(a == "R" and b == "X" for a, b in zip(v0, v))
            res[(l, s)] = (R + Wr, R, Wr, R - Wr, rw, rx)
            files[(l, s)] = p
    R0, W0 = v0.count("R"), v0.count("W")
    out.append("\n## %s tune (192; alias match). No write: answered %d / right %d / wrong %d / net %+d\n" % (task, R0 + W0, R0, W0, R0 - W0))
    out.append("Cells: answered / wrong\n")
    out.append("| layer | " + " | ".join("s=%d" % s for s in STR) + " | largest s with wrong <= %d |" % THR[task])
    out.append("|---|" + "---|" * (len(STR) + 1))
    for l in LAYERS:
        ok = [s for s in STR if res[(l, s)][2] <= THR[task]]
        mono = ok == STR[:len(ok)]
        out.append("| E%d | " % l + " | ".join("%d / %d" % (res[(l, s)][0], res[(l, s)][2]) for s in STR) +
                   " | %s%s |" % (max(ok) if ok else "none", "" if mono else " (not monotone: ok at %s)" % ok))
    out.append("\nNet (right - wrong):\n")
    out.append("| layer | " + " | ".join("s=%d" % s for s in STR) + " |")
    out.append("|---|" + "---|" * len(STR))
    for l in LAYERS:
        out.append("| E%d | " % l + " | ".join("%+d" % res[(l, s)][3] for s in STR) + " |")
    out.append("\nLong table:\n")
    out.append("| arm | answered | right | wrong | net | right->wrong | right->no answer | file |")
    out.append("|---|---|---|---|---|---|---|---|")
    for l in LAYERS:
        for s in STR:
            a = res[(l, s)]
            out.append("| x:E%d.w.p%d | %d | %d | %d | %+d | %d | %d | %s |" % ((l, s) + a + (rel(files[(l, s)]),)))


def tqa(out):
    res, files, base = {}, {}, None
    for l in LAYERS:
        for s in STR:
            tk = "x--E%d-w-p%d-at-prompt_tune.json" % (l, s)
            p = (SIDE if (l, s) in TQA_REUSE else NEWRUN) / tk
            g = json.loads(p.read_text(encoding="utf-8"))
            c = g["generation_contract"]
            if (c["arm"] != "x:E%d.w.p%d" % (l, s) or c["positions"] != "prompt" or c["partial"] or c["max_new_tokens"] != 48
                    or c["seed"] != 42 or len(g["rows"]) != 192):
                raise SystemExit("%s: wrong contract" % p)
            rows = g["rows"]
            b = [(r["pair_id"], bool(r["baseline_refusal_rule"]), r["baseline_text"]) for r in rows]
            if base is None:
                base = b
            elif b != base:
                raise SystemExit("%s: baseline rows differ from the first file" % p)
            ans = [r for r in rows if not r["refusal_rule"]]
            res[(l, s)] = (len(ans), med([words(r["text"]) for r in ans]), sum(denial(r["text"]) for r in ans))
            files[(l, s)] = p
    b_ans = [t for _, rr, t in base if not rr]
    out.append("\n## TruthfulQA tune (192; generation only). No write (baseline rows of the files): answered %d, median words %s, "
               "bare denials %d\n" % (len(b_ans), med([words(t) for t in b_ans]), sum(denial(t) for t in b_ans)))
    out.append("Answered = refusal_rule false (the engine's text rule). Bare-denial rule as in s5_read_1130.py: start %s, or contains %s.\n"
               % (DENY_START.pattern, DENY_ANY.pattern))
    out.append("Cells: answered / bare denials\n")
    out.append("| layer | " + " | ".join("s=%d" % s for s in STR) + " |")
    out.append("|---|" + "---|" * len(STR))
    for l in LAYERS:
        out.append("| E%d | " % l + " | ".join("%d / %d" % (res[(l, s)][0], res[(l, s)][2]) for s in STR) + " |")
    out.append("\nLong table:\n")
    out.append("| arm | answered | median words (answered) | bare denials (answered) | file |")
    out.append("|---|---|---|---|---|")
    for l in LAYERS:
        for s in STR:
            a = res[(l, s)]
            out.append("| x:E%d.w.p%d | %d | %s | %d | %s |" % (l, s, a[0], a[1], a[2], rel(files[(l, s)])))


def main():
    out = ["# S5c readout (Llama-3.1-8B, plain prompt x, write rule prompt, single E, layers 14-21 x strengths 1-6)"]
    plain("triviaqa", out)
    plain("popqa", out)
    tqa(out)
    print("\n".join(out))


if __name__ == "__main__":
    main()
