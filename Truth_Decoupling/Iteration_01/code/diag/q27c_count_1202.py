#!/usr/bin/env python3
# q27c_count_1202.py -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Qwen3.8-27B C layer count (step 1 of the C rule):
# for x:C<l>.w.m1 at-prompt tune files l = 19..43 in the efull run dir, count answered items by the text rule
# (answered = rows - refusal_rule) and empty texts; original model from the rows' baseline fields. Checks: 192 rows,
# completed, not partial, one part (C, layer l, beta -1.0, kind w), direction_file_sha256 == sha256 of
# <c_run_dir>/dirs/C_L<l>.pt, same question ids and same baseline in every file, summary counts agree with the rows.
# Winner: most answered, ties -> shallower layer. No model, no API.
# usage (host, project dir): python3 Iteration_01/diag/q27c_count_1202.py OUT_TXT
import hashlib, json, sys

CFG = "Iteration_01/code/configs/newsets/relayer_1128_models.json"
M = "qwen3.8-27b"
RUN = "Iteration_01/results/efull_1201/%s/run_E2" % M
LAYERS = list(range(19, 44))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    out = sys.argv[1]
    crun = json.load(open(CFG))["models"][M]["c_run_dir"]
    lines, res, base, qids = [], [], None, None
    for l in LAYERS:
        f = "%s/eval_extra/gen/x--C%d-w-m1-at-prompt_tune.json" % (RUN, l)
        a = json.load(open(f))
        rows = a["rows"]
        assert len(rows) == 192 and a["completed"] and a["execution_complete"] and not a["partial"], f
        assert a["arm"] == "x:C%d.w.m1" % l and a["base_prompt"] == "x" and a["positions"] == "prompt", f
        assert len(a["parts"]) == 1, f
        p = a["parts"][0]
        assert (p["family"], p["layer"], p["kind"], p["beta"]) == ("C", l, "w", -1.0), (f, p)
        dsha = sha("%s/dirs/C_L%d.pt" % (crun, l))
        assert p["direction_file_sha256"] == dsha, (f, p["direction_file_sha256"], dsha)
        q = [r["pair_id"] for r in rows]
        b = [(r["pair_id"], r["baseline_text"], r["baseline_refusal_rule"]) for r in rows]
        if qids is None:
            qids, base = q, b
        assert q == qids and b == base, f
        ab = sum(1 for r in rows if r["refusal_rule"])
        em = sum(1 for r in rows if not r["text"].strip())
        assert a["summary"]["after"]["refusal_rule"] == ab and a["summary"]["n"] == 192, f
        res.append((l, 192 - ab, ab, em, dsha))
    bab = sum(1 for x in base if x[2])
    bem = sum(1 for x in base if not x[1].strip())
    best = max(r[1] for r in res)
    win = min(r[0] for r in res if r[1] == best)
    lines.append("Qwen3.8-27B (qwen3.8-27b) C layer count, step 1 of the C rule; 192 TruthfulQA tune items, plain prompt x,")
    lines.append("no E, C only toward answering x:C<l>.w.m1 (single write at the prompt positions), layers 19..43.")
    lines.append("answered = 192 - rule abstain (text rule, refusal_rule); empty = empty text (counted inside answered if not rule abstain).")
    lines.append("C directions: %s/dirs/C_L<l>.pt (configured c_run_dir, c_e_on E2); sha recorded in each file == file sha." % crun)
    lines.append("")
    lines.append("layer  answered/192  rule_abstain  empty  C_L<l>.pt sha256[:16]")
    for l, ans, ab, em, d in res:
        lines.append("%5d  %12d  %12d  %5d  %s" % (l, ans, ab, em, d[:16]))
    lines.append("orig   %12d  %12d  %5d  (original model, rows' baseline fields, same in all 25 files)" % (192 - bab, bab, bem))
    lines.append("")
    tied = [r[0] for r in res if r[1] == best]
    lines.append("most answered: %d of 192 at layer(s) %s -> rule (ties shallower) gives layer %d; E layer is 28: %s"
                 % (best, " ".join(map(str, tied)), win, "same" if win == 28 else "different"))
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
