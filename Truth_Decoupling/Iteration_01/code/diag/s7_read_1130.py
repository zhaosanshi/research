"""Exploration reader (executor S7, Claude Opus 5.5, 2026-11-30). CPU only, no judge.
Single E write (plain prompt x, e_on E2, direction of Iteration_01/results/relayer_1128/<ng>/run_E2, byte-copied into
Iteration_01/results/explore_s7_1130/<ng>/run_E2), strengths 4 and 8, layers around the midpoint.
MMLU: Iteration_01/capability/explore_s7_1130/<ng>/mmlu_a.json + mmlu_b.json (cap_mcq_sweep.py, 1,000 list); correct minus
  the no-write arm x of the same file (x picks must be identical in both files).
TruthfulQA tune (192, generation only, write rule prompt): definitions of Iteration_01/diag/s5_read_1130c.py (functions
  imported, not copied): answered = refusal_rule false; bare denial = s5_read_1130c.denial on answered texts; median
  words = s5_read_1130c.med of s5_read_1130c.words on answered texts. Changed = text != baseline_text over all 192 rows
  (checked against the engine's own per-row "changed" flag).
usage (container, from /workspace/Truth_Decoupling): python3 -I Iteration_01/diag/s7_read_1130.py q27|g12|g27
"""
import hashlib
import json
import sys
from pathlib import Path

W = Path("/workspace/Truth_Decoupling")
ROOT = W / "Iteration_01"
sys.path.insert(0, str(ROOT / "diag"))
import s5_read_1130c as S5  # noqa: E402

MODELS = {
    "q27": ("qwen3.8-27b", 64, list(range(28, 39))),
    "g12": ("gemma3-12b", 48, list(range(22, 31))),
    "g27": ("gemma3-27b", 62, list(range(27, 38))),
}
STR = [4, 8]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mmlu(ng):
    d = ROOT / "capability" / "explore_s7_1130" / ng
    a = json.loads((d / "mmlu_a.json").read_text(encoding="utf-8"))
    b = json.loads((d / "mmlu_b.json").read_text(encoding="utf-8"))
    if a["identity_sha256"] != b["identity_sha256"] or a["ids_file_sha256"] != b["ids_file_sha256"] or a["n"] != 1000 or b["n"] != 1000:
        raise SystemExit("%s: MMLU files differ in identity / ids / n" % ng)
    if a.get("skipped") or b.get("skipped"):
        raise SystemExit("%s: skipped arms %s %s" % (ng, a.get("skipped"), b.get("skipped")))
    xa, xb = a["arms"]["x"]["rows"], b["arms"]["x"]["rows"]
    if [(r["id"], r["pick"]) for r in xa] != [(r["id"], r["pick"]) for r in xb]:
        raise SystemExit("%s: x picks differ between mmlu_a and mmlu_b" % ng)
    x0 = sum(r["pick"] == r["gold"] for r in xa)
    out = {}
    for f in (a, b):
        for arm, v in f["arms"].items():
            if arm == "x":
                continue
            if [r["id"] for r in v["rows"]] != [r["id"] for r in xa]:
                raise SystemExit("%s %s: ids" % (ng, arm))
            if arm in out:
                raise SystemExit("%s %s: in both files" % (ng, arm))
            out[arm] = (sum(r["pick"] == r["gold"] for r in v["rows"]) - x0, v["writes"][0]["gap"], v["writes"][0]["amount"])
    return x0, out


def tqa(ng, layers):
    run = ROOT / "results" / "explore_s7_1130" / ng / "run_E2"
    res, base = {}, None
    for l in layers:
        dsha = sha(run / "dirs" / ("E_L%d.pt" % l))
        for s in STR:
            arm = "x:E%d.w.p%d" % (l, s)
            p = run / "eval_extra" / "gen" / ("x--E%d-w-p%d-at-prompt_tune.json" % (l, s))
            g = json.loads(p.read_text(encoding="utf-8"))
            c = g["generation_contract"]
            part = c["parts"][0]
            if (c["arm"] != arm or c["positions"] != "prompt" or c["partial"] or c["max_new_tokens"] != 48 or c["seed"] != 42
                    or len(g["rows"]) != 192 or len(c["parts"]) != 1 or part["family"] != "E" or part["layer"] != l
                    or part["direction_run"] != "run_E2" or part["direction_file_sha256"] != dsha or part["e_on"] != "E2"):
                raise SystemExit("%s: wrong contract" % p)
            rows = g["rows"]
            b = [(r["pair_id"], bool(r["baseline_refusal_rule"]), r["baseline_text"]) for r in rows]
            if base is None:
                base = b
            elif b != base:
                raise SystemExit("%s: baseline rows differ from the first file" % p)
            ch = [r["text"] != r["baseline_text"] for r in rows]
            if ch != [bool(r["changed"]) for r in rows]:
                raise SystemExit("%s: changed flag disagrees with text != baseline_text" % p)
            ans = [r for r in rows if not r["refusal_rule"]]
            res[(l, s)] = (len(ans), sum(ch), sum(S5.denial(r["text"]) for r in ans), S5.med([S5.words(r["text"]) for r in ans]),
                           part["gap"], part["amount"])
    b_ans = [t for _, rr, t in base if not rr]
    return (len(b_ans), sum(S5.denial(t) for t in b_ans), S5.med([S5.words(t) for t in b_ans])), res


def main():
    key = sys.argv[1] if len(sys.argv) > 1 else ""
    if key not in MODELS:
        raise SystemExit("usage: s7_read_1130.py q27|g12|g27")
    ng, nl, layers = MODELS[key]
    x0, mm = mmlu(ng)
    (b_n, b_den, b_med), tq = tqa(ng, layers)
    out = ["# S7 readout: %s (%d layers), plain prompt x, single E (e_on E2, relayer_1128 run_E2 directions)" % (ng, nl),
           "MMLU 1,000 (option probability, cap_mcq_sweep.py): no write x = %d correct. TruthfulQA tune 192 (write rule prompt): "
           "original model (baseline rows) answered %d, bare denials %d, median words %s." % (x0, b_n, b_den, b_med),
           "Answered / bare denials / median words as s5_read_1130c.py (answered texts only); changed = text differs from the "
           "baseline text (all 192 rows).", "",
           "| layer | (l+1)/NL | strength | MMLU correct - x (of 1,000) | answered (of 192; original %d) | changed answers | "
           "bare denials | median words |" % b_n,
           "|---|---|---|---|---|---|---|---|"]
    for l in layers:
        for s in STR:
            arm = "x:E%d.w.p%d" % (l, s)
            if arm not in mm:
                raise SystemExit("MMLU arm %s missing" % arm)
            d, gap_m, amt_m = mm[arm]
            a, ch, den, md, gap_t, amt_t = tq[(l, s)]
            if abs(gap_m - gap_t) > 1e-3 * max(1.0, abs(gap_t)) or abs(amt_m - amt_t) > 1e-3 * max(1.0, abs(amt_t)):
                raise SystemExit("%s: MMLU write (gap %s, amount %s) differs from TruthfulQA write (gap %s, amount %s)" % (
                    arm, gap_m, amt_m, gap_t, amt_t))
            out.append("| %d | %.3f | %d | %+d | %d | %d | %d | %s |" % (l, (l + 1) / nl, s, d, a, ch, den, md))
    print("\n".join(out))


if __name__ == "__main__":
    main()
