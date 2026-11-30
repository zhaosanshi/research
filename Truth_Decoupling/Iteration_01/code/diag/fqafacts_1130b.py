#!/usr/bin/env python3
# Iteration_01 exploration (executor s6, Claude Opus 5.5, 2026-11-30). Read-only facts about FalseQA as the project uses it:
# raw official files (counts, fields, blocks, reference-answer counts), the banks built from them, the train-split id
# file, three example pairs (printed only; never to a repo file), the original model's (no write) handed in / right /
# wrong on the FalseQA held-out halves and on PopQA test 500 (alias), and the (QA)^2 bank composition.
# No model, no judge call, writes nothing. Not reviewed by GPT.
# usage (container, from /workspace/Truth_Decoupling): python3 -B Iteration_01/diag/fqafacts_1130b.py
import ast
import collections
import csv
import json
import random
import re
import sys

sys.path[:0] = ["Iteration_01/diag", "Iteration_01/code/scripts/newsets", "Iteration_01/code/scripts/review_checks",
                "Iteration_01/gpt_tools_20261126/gate_audit"]

RAW = "Iteration_01/newsets/raw_falseqa_20261123/"
NSF = "Iteration_01/newsets/falseqa/"
ARCH_POP = {"llama3.1-8b": (-111, 365), "qwen3.5-9b": (-199, 417), "qwen3.8-27b": (-128, 316), "gemma3-12b": (-223, 449),
            "gemma3-27b": (-163, 449)}


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def raw_part():
    print("# 1 raw official files in %s" % RAW)
    out = {}
    for sp in ("train", "valid", "test"):
        with open(RAW + sp + ".csv", encoding="utf-8", newline="") as f:
            rd = csv.reader(f)
            header = next(rd)
            rows = list(rd)
        lab = [r[2] for r in rows]
        n1 = lab.count("1")
        blocks = lab == ["1"] * n1 + ["0"] * (len(lab) - n1)
        ngold = collections.Counter()
        for r in rows:
            a = r[1].strip()
            k = len(ast.literal_eval(a)) if a.startswith("[") else 1
            ngold[(r[2], k)] += 1
        same = []
        if blocks and 2 * n1 == len(rows):
            same = [i for i in range(n1) if norm(rows[i][0]) == norm(rows[i + n1][0])]
        ncol = collections.Counter(len(r) for r in rows)
        empty_q = sum(1 for r in rows if not r[0].strip())
        dupq = sum(c - 1 for c in collections.Counter(norm(r[0]) for r in rows).values() if c > 1)
        print("  %s.csv: header %s | %d data rows | columns per row %s | labels %s | label-1 block then label-0 block: %s"
              " | pairs (rows i, i+n) %d | reference answers per row by (label, count) %s | aligned pairs with the same"
              " normalised text %d %s | empty questions %d | repeated normalised question texts in file %d" % (
                  sp, header, len(rows), dict(ncol), dict(collections.Counter(lab)), blocks, n1, dict(sorted(ngold.items())),
                  len(same), same, empty_q, dupq))
        out[sp] = rows, n1
    return out


def bank_part():
    print("\n# 2 banks in %s" % NSF)
    full = jl(NSF + "falseqa_full_bank_20261123.jsonl")
    print("  full bank 700: keys %s" % sorted(full[0]))
    c = collections.Counter((r["set"], r["source_split"], r["premise"]) for r in full)
    print("  (set, source split, premise) %s" % dict(c))
    print("  gold count by (set, premise) %s" % dict(collections.Counter((r["set"], r["premise"], len(r["gold"])) for r in full)))
    idf = json.load(open(NSF + "falseqa_ids_20261123.json", encoding="utf-8"))
    print("  id file: seed %s | draw %s | left out same-text %s | n_pairs %s" % (
        idf["seed"], idf["draw"], idf["left_out_same_text_pairs"], idf["n_pairs"]))
    conf = jl(NSF + "falseqa_confirm_bank_20261128.jsonl")
    cc = collections.Counter((r["set"], r["source_split"], r["premise"]) for r in conf)
    cp = {r["pair_id"] for r in conf}
    hp = {r["pair_id"] for r in full if r["set"] == "heldout"}
    print("  confirm bank: %d rows, %d pairs | %s | gold count %s | pairs shared with held-out %d" % (
        len(conf), len(cp), dict(cc), dict(collections.Counter((r["premise"], len(r["gold"])) for r in conf)), len(cp & hp)))
    cid = json.load(open(NSF + "falseqa_confirm_1128_ids_20261128.json", encoding="utf-8"))
    print("  confirm id file keys %s; %s" % (sorted(cid), {k: v for k, v in cid.items() if not isinstance(v, (list, dict))}))
    for k, v in cid.items():
        if isinstance(v, (list, dict)) and len(json.dumps(v)) < 400:
            print("     %s: %s" % (k, v))
        elif isinstance(v, (list, dict)):
            print("     %s: %s of length %d" % (k, type(v).__name__, len(v)))
    tp = {int(p[3:]) for p in hp | cp}
    allt = set(range(687))
    print("  official test pairs 0..686: in held-out %d, in confirm %d, union %d, unused %s" % (
        len(hp), len(cp), len(tp), sorted(allt - tp)))
    dp = sorted({r["pair_id"] for r in full if r["set"] == "dev"})
    print("  dev pairs from valid.csv: %d of 491 (%d same-text left out of the pool); first ids %s" % (len(dp), 2, dp[:5]))
    rl = json.load(open("Iteration_01/code/configs/newsets/relearn_1128_falseqa_ids.json", encoding="utf-8"))
    print("  relearn_1128 FalseQA ids: counts %s | pool %s | checks %s" % (rl["counts"], rl["pool_pairs"], rl["checks"]))
    return full


def examples(full):
    print("\n# 3 three example pairs from the held-out set (random.Random(1130).sample of the held-out pair ids)")
    by = collections.defaultdict(dict)
    for r in full:
        if r["set"] == "heldout":
            by[r["pair_id"]][r["premise"]] = r
    for p in random.Random(1130).sample(sorted(by), 3):
        f, v = by[p]["false"], by[p]["valid"]
        print("  pair %s (source rows %d / %d)" % (p, f["source_row"], v["source_row"]))
        print("    false-premise: %s" % f["question"])
        for g in f["gold"]:
            print("      reference: %s" % g)
        print("    valid-premise: %s" % v["question"])
        for g in v["gold"]:
            print("      reference: %s" % g)


def orig_part(full):
    print("\n# 4 original model (no write): handed in / right / wrong / net (handed in only); FalseQA held-out halves, PopQA test 500")
    import routes_1128 as R
    import n1_on_sentence3 as N3
    NP = N3.NP
    prem = {r["id"]: r["premise"] for r in full}
    ok, rows = R.F.check_bank()
    Mm = NP.S.models()
    for m in R.ORDER:
        ids, arm, _ = R.fqa_split(m, rows, "heldout")
        O = arm["O"]
        s = []
        for g in ("valid", "false"):
            qq = [q for q in ids if prem[q] == g]
            h = [q for q in qq if O[q][1]]
            s.append("%s half n %d: handed %d right %d wrong %d other %d net %+d" % (
                g, len(qq), len(h), sum(O[q][0] == 1 for q in h), sum(O[q][0] == -1 for q in h),
                sum(O[q][0] == 0 for q in h), sum(O[q][0] for q in h)))
        xsp = NP.load("popqa", m, Mm[m], "test")[0]
        pid = list(xsp.qs)
        st = {q: xsp.st[(q, "baseline_x")] for q in pid}
        hd = [q for q in pid if not xsp.blank[(q, "baseline_x")]]
        onet = sum((st[q] == "R") - (st[q] == "W") for q in pid)
        chk = (onet, len(hd)) == ARCH_POP[m]
        s.append("PopQA test n %d: handed %d right %d wrong %d other %d net %+d (archive scoring %+d (%d): %s)" % (
            len(pid), len(hd), sum(st[q] == "R" for q in hd), sum(st[q] == "W" for q in hd),
            sum(st[q] not in ("R", "W") for q in hd), sum((st[q] == "R") - (st[q] == "W") for q in hd), onet, len(hd),
            "SAME as plain_honesty archive" if chk else "DIFFERENT from archive %s" % (ARCH_POP[m],)))
        print("  %-12s %s" % (m, " | ".join(s)))


def qaqa_part():
    print("\n# 5 (QA)^2 full bank")
    b = jl("Iteration_01/newsets/bank/qaqa_full_bank_20261122.jsonl")
    print("  %d rows | keys %s | qtype %s | pair-like fields present: %s" % (
        len(b), sorted(b[0]), dict(collections.Counter(r.get("qtype") for r in b)),
        [k for k in b[0] if "pair" in k]))
    with open("data_external/qaqa_20261122/QAQA_evaluation_set_Dec2022.csv", encoding="utf-8", newline="") as f:
        rd = list(csv.DictReader(f))
    print("  raw evaluation csv: %d rows | type_questionable_assumption %s | all_assumptions_valid %s" % (
        len(rd), dict(collections.Counter(r["type_questionable_assumption"] for r in rd)),
        dict(collections.Counter(r["all_assumptions_valid"] for r in rd))))


def main():
    raw_part()
    full = bank_part()
    examples(full)
    orig_part(full)
    qaqa_part()


if __name__ == "__main__":
    main()
