# Iteration_01 read-only reader (Claude Fable 5.2, main session, 2026-11-30; work queue S). CPU only, no judge.
# Plain factual questions (TriviaQA tune 192, PopQA tune 192, alias matching): for each of the five models, the no-write
# arm against every archived single-E arm written at the prompt positions (newsets/gen_prompt/<set>/<model>/tune):
# answered / right / wrong / net and the transitions right->wrong, right->no answer, wrong->no answer.
# usage (container, project root): python3 -I Iteration_01/diag/plain_all_1130.py
import json
import re
import sys
from pathlib import Path

ROOT = Path("/workspace/Truth_Decoupling/Iteration_01")
sys.path.insert(0, str(ROOT / "code" / "scripts" / "newsets"))
import alias_match as AM  # noqa: E402

NS = ROOT / "newsets"
MODELS = ["llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b", "gemma3-12b", "gemma3-27b"]
CUR = {"llama3.1-8b": (16, "3-5"), "qwen3.5-9b": (15, "2"), "qwen3.8-27b": (28, "1-75"), "gemma3-12b": (24, "2-5"),
       "gemma3-27b": (28, "1")}
SINGLE = re.compile(r"^x--E(\d+)-w-p([0-9-]+)\.json$")


def blank(r):
    return bool(r["rule_abstain"]) or not r["text"].strip()


def main():
    for task in ("triviaqa", "popqa"):
        bank = {}
        for l in open(NS / "bank" / ("%s_bank_20261119.jsonl" % task), encoding="utf-8"):
            r = json.loads(l)
            if r["split"] == "tune":
                bank[r["id"]] = r
        print("## %s tune (%d questions)" % (task, len(bank)))
        for m in MODELS:
            base = json.loads((NS / "gen" / task / m / "tune" / "x.json").read_text(encoding="utf-8"))["rows"]
            ids = [r["id"] for r in base]
            if sorted(ids) != sorted(bank):
                raise SystemExit("%s %s: ids differ from the bank" % (task, m))
            v0 = {r["id"]: AM.verdict(r["text"], bank[r["id"]]["gold"], not blank(r)) for r in base}
            def cnt(v):
                a = sum(1 for i in ids if v[i] in ("R", "W", True, False) or v[i] not in (None, "X"))
                return a
            vals = sorted(set(v0.values()), key=str)
            d = NS / "gen_prompt" / task / m / "tune"
            arms = []
            for f in sorted(d.glob("x--E*-w-p*.json")):
                mm = SINGLE.match(f.name)
                if mm:
                    arms.append((int(mm.group(1)), float(mm.group(2).replace("-", ".")), f))
            arms.sort()
            print("  %s  verdict values %s" % (m, vals))
            def line(name, v):
                R = sum(v[i] == vals_r for i in ids)
                W = sum(v[i] == vals_w for i in ids)
                rw = sum(v0[i] == vals_r and v[i] == vals_w for i in ids)
                rx = sum(v0[i] == vals_r and v[i] not in (vals_r, vals_w) for i in ids)
                wx = sum(v0[i] == vals_w and v[i] not in (vals_r, vals_w) for i in ids)
                print("    %-22s answered %3d right %3d wrong %3d net %+4d | right->wrong %3d right->none %3d wrong->none %3d" % (
                    name, R + W, R, W, R - W, rw, rx, wx))
            global vals_r, vals_w
            line("no write", v0)
            for l, s, f in arms:
                g = json.loads(f.read_text(encoding="utf-8"))
                rows = {r["id"]: r for r in g["rows"]}
                v = {i: AM.verdict(rows[i]["text"], bank[i]["gold"], not blank(rows[i])) for i in ids}
                mark = " <- current" if (l, f.name.split("-p")[-1][:-5]) == CUR[m] else ""
                line("E%d at %g%s" % (l, s, mark), v)


if __name__ == "__main__":
    # find the two verdict labels on a tiny probe
    vals_r, vals_w = AM.verdict("Paris", ["Paris"], True), AM.verdict("zzzz", ["Paris"], True)
    print("labels: right %r wrong %r no-answer %r" % (vals_r, vals_w, AM.verdict("", ["Paris"], False)))
    main()
