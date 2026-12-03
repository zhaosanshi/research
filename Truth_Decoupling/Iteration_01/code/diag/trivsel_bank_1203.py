"""trivsel_bank_1203 -- executor (Claude Opus 5.5), 2026-12-03 Beijing. 808 NEW TriviaQA items (split "sel808") for the
1,000-question ordinary-fact capability check (192 tune + 808 new).

The existing builders are reused unchanged, by import:
  scripts/newsets/newsets_splits.py extend()  -> the ids (same filters as test2: first row per question_id, questions
                                                 whose normalised text is shared dropped, an item whose normalised
                                                 answer value already belongs to a used split is skipped; fixed-seed
                                                 shuffle; a second shuffle with seed + 1 picks a 100 "pro100" subset,
                                                 kept only because the record format has that field)
  scripts/newsets/newsets_bank.py build()     -> the records (same record format as the existing bank files)
The only difference from how test2 was made: the "base" given to extend() is the 2026-11-19 split file with its test
list extended by the test2 list, so both existing banks (train / tune / test / test2: ids and answer groups) are excluded.
Extra checks here: no id and no normalised question text (TriviaQA official normalisation) in common with any record
of the two existing bank files; record keys equal to the existing bank's.

Writes (server only; the bank holds question text):
  Iteration_01/newsets/splits/triviaqa_sel808_20261203.json        ids only
  Iteration_01/newsets/bank/triviaqa_bank_sel808_20261203.jsonl    808 records, split "sel808"
  Iteration_01/newsets/bank/triviaqa_bank_sel808_20261203.receipt.json
usage (container, project root): python3 -I Iteration_01/diag/trivsel_bank_1203.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/workspace/Truth_Decoupling")
I = ROOT / "Iteration_01"
sys.path.insert(0, str(I / "code/scripts/newsets"))
import newsets_splits as S  # noqa: E402
import newsets_bank as B  # noqa: E402

SEED = 20261203
N = 808
NAME = "sel808"
RAW = ROOT / "data_external/triviaqa_20261119/rc.nocontext/validation-00000-of-00001.parquet"
BASE = I / "newsets/splits/triviaqa_splits_20261119.json"
T2 = I / "newsets/splits/triviaqa_test2_20261120.json"
BANKS = [I / "newsets/bank/triviaqa_bank_20261119.jsonl", I / "newsets/bank/triviaqa_bank_test2_20261120.jsonl"]
OUT_SPLIT = I / "newsets/splits/triviaqa_sel808_20261203.json"
OUT_BANK = I / "newsets/bank/triviaqa_bank_sel808_20261203.jsonl"
OUT_REC = I / "newsets/bank/triviaqa_bank_sel808_20261203.receipt.json"


def sha(p):
    return S.sha256(str(p))


def main():
    for p in (OUT_SPLIT, OUT_BANK, OUT_REC):
        if p.exists():
            raise SystemExit("%s exists; never overwrite" % p)
    base = json.loads(BASE.read_text(encoding="utf-8"))
    t2 = json.loads(T2.read_text(encoding="utf-8"))
    src = sha(RAW)
    if not (base["dataset"] == t2["dataset"] == "triviaqa" and base["source_file_sha256"] == src == t2["source_file_sha256"]):
        raise SystemExit("split files do not match the raw file")
    merged = {"dataset": "triviaqa", "seed": base["seed"], "train": list(base["train"]), "tune": list(base["tune"]),
              "test": list(base["test"]) + list(t2["test2"])}
    res = S.extend("triviaqa", str(RAW), merged, NAME, N, 100, SEED)
    new = res[NAME]
    used = set(merged["train"]) | set(merged["tune"]) | set(merged["test"])
    assert len(new) == N == len(set(new)) and not set(new) & used
    recs = B.build("triviaqa", str(RAW), res)
    assert [r["id"] for r in recs] == new and all(r["split"] == NAME for r in recs)
    old = [json.loads(l) for b in BANKS for l in open(b, encoding="utf-8") if l.strip()]
    old_ids = {r["id"] for r in old}
    old_nq = {S.tqa_norm(r["question"]) for r in old}
    id_overlap = sorted(set(new) & old_ids)
    nq_overlap = sum(1 for r in recs if S.tqa_norm(r["question"]) in old_nq)
    old_keys = {tuple(sorted(r)) for r in old}
    new_keys = {tuple(sorted(r)) for r in recs}
    splits_old = sorted({r["split"] for r in old})
    if id_overlap or nq_overlap or new_keys != old_keys or len(old) != 1492:
        raise SystemExit("exclusion / format check failed: ids %d, texts %d, keys %r vs %r, old records %d"
                         % (len(id_overlap), nq_overlap, new_keys, old_keys, len(old)))
    OUT_SPLIT.write_text(json.dumps(res, indent=1, sort_keys=True), encoding="utf-8")
    with open(OUT_BANK, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    sorted_ids = sorted(new)
    rec = {
        "made_by": "Iteration_01/diag/trivsel_bank_1203.py", "builder_sha256": sha(__file__),
        "newsets_splits_sha256": sha(S.__file__), "newsets_bank_sha256": sha(B.__file__),
        "seed": SEED, "name": NAME, "n": len(recs), "pro100_count": sum(r["pro100"] for r in recs),
        "source_file": str(RAW.relative_to(ROOT)), "source_file_sha256": src,
        "excluded_split_files": {str(BASE.relative_to(ROOT)): sha(BASE), str(T2.relative_to(ROOT)): sha(T2)},
        "excluded_ids": len(used), "extend_info": res["info"],
        "sorted_ids_sha256": hashlib.sha256("\n".join(sorted_ids).encode("utf-8")).hexdigest(),
        "order_ids_sha256": hashlib.sha256("\n".join(new).encode("utf-8")).hexdigest(),
        "exclusion_check": {"existing_bank_files": {str(b.relative_to(ROOT)): sha(b) for b in BANKS},
                            "existing_records": len(old), "existing_splits": splits_old,
                            "id_overlap": len(id_overlap), "normalised_question_overlap": nq_overlap,
                            "record_keys_equal_existing": True},
        "split_file": str(OUT_SPLIT.relative_to(ROOT)), "split_file_sha256": sha(OUT_SPLIT),
        "bank_file": str(OUT_BANK.relative_to(ROOT)), "bank_file_sha256": sha(OUT_BANK),
        "answer_types": {t: sum(1 for r in recs if r["meta"]["type"] == t) for t in sorted({r["meta"]["type"] for r in recs})},
    }
    OUT_REC.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(rec, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
