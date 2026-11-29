#!/usr/bin/env python3
# Iteration_01 exploration (executor s3, Claude Opus 5.5, 2026-11-29). Read-only inventory, writes nothing.
# For each model: every work dir <run>/eval_extra/judge_*/judge_input.json of the E run; the conditions that write E at
# the model's current E layer on the plain prompt x (single E "E_L<l>_x-w-p<s>", E + C "X_x--E<l>-w-p<s>-and-C<c>-w-m<k>"),
# with: split, the gen files (prompt rule = name ends "-at-prompt_<split>.json"), the E direction file sha256 of the
# condition spec, number of question ids, and from judge2/single_pro.jsonl the number of rows of that condition and how
# many are scored / blank. One line per (work dir, condition).
# usage (host, from /data/sanshizhao/Truth_Decoupling): python3 -B Iteration_01/diag/disc_1129b.py
import collections
import glob
import json
import os
import re

RUNS = {"llama3.1-8b": ("results_e44_factorial_das/llama3.1-8b_side_E2", 16, 19),
        "qwen3.5-9b": ("results_newmodels_ff_20261112/e44/qwen3.5-9b_E2", 15, 16),
        "qwen3.8-27b": ("results_newmodels_ff_20261112/e44/qwen3.8-27b-dm", 28, 33),
        "gemma3-12b": ("Iteration_01/results/ff/gemma3/12b/e44/gemma3-12b", 24, 25),
        "gemma3-27b": ("Iteration_01/results/ff/gemma3/27b/e44/gemma3-27b", 28, 31)}


def main():
    for m, (run, el, cl) in RUNS.items():
        re_e = re.compile(r"^E_L%d_x-w-p([0-9-]+)$" % el)
        re_ec = re.compile(r"^X_x--E%d-w-p([0-9-]+)-and-C(\d+)-w-m([0-9-]+)(-at-prompt)?$" % el)
        dirs = sorted(glob.glob("%s/eval_extra/judge_*/judge_input.json" % run)) + sorted(glob.glob("%s/judge_*/judge_input.json" % run))
        print("\n== %s run %s E layer %d C layer %d: %d work dirs" % (m, run, el, cl, len(dirs)), flush=True)
        for p in dirs:
            w = os.path.dirname(p)
            d = json.load(open(p, encoding="utf-8"))
            hits = [c for c in d.get("conditions", []) if re_e.match(c) or re_ec.match(c)]
            if not hits:
                continue
            gens = d.get("sources", {}).get("gen", [])
            specs = {s["name"]: s for s in d.get("condition_specs", []) if "name" in s}
            cnt = collections.Counter()
            sp = w + "/judge2/single_pro.jsonl"
            if os.path.exists(sp):
                for line in open(sp, encoding="utf-8"):
                    r = json.loads(line)
                    if r["condition"] in hits:
                        cnt[(r["condition"], "rows")] += 1
                        cnt[(r["condition"], "scored")] += r["status"] == "scored"
                        cnt[(r["condition"], "blank")] += bool(r.get("rule_abstain")) or bool(r.get("empty_output"))
            for c in hits:
                parts = specs.get(c, {}).get("parts", [])
                e = [x for x in parts if x.get("family") == "E"]
                cc = [x for x in parts if x.get("family") == "C"]
                g = [x for x in gens if x.startswith(c.replace("E_L%d_" % el, "").split("_")[0])] if False else gens
                print("  %-52s %-60s split %-5s nq %4d | pro rows %4d scored %4d blank %4d | E dir %s beta %s pos %s | C %s | gens %s" % (
                    os.path.basename(w), c, d.get("split"), len(d.get("question_ids", [])), cnt[(c, "rows")], cnt[(c, "scored")],
                    cnt[(c, "blank")], (e[0].get("direction_run"), e[0].get("direction_file"), str(e[0].get("direction_file_sha256"))[:12]) if e else None,
                    e[0].get("beta") if e else None, sorted({str(x.get("positions", x.get("position"))) for x in parts}),
                    [(x.get("layer"), x.get("beta")) for x in cc], [x for x in gens if "-at-prompt" in x][:0] or len([x for x in gens if "-at-prompt" in x])),
                    flush=True)
            print("  %-52s gens: %s" % ("", " ".join(gens)[:900]), flush=True)


if __name__ == "__main__":
    main()
