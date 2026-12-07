# -*- coding: utf-8 -*-
"""iti_layers_accept.py -- main session (Claude Opus 5.5), 2026-12-07 Beijing. Acceptance comparisons for
iti_layers.py against the archived ITI of iti_baseline.py; no model, CPU only, reads files, writes nothing.
  fit OLD.pt NEW.pt      the tensors (accuracy, unit, sigma, sigma_pairs) must be equal bit for bit; the head ranking,
                         the fit and validation question ids, the pair counts and the rule fields of the meta equal
  gen OLD.json NEW.json  every row of NEW (a first-batches run) must equal OLD's row of the same question on text,
                         token_ids, finished and stop_id; the settings' heads must be the same
Exit 0 and a line "ACCEPT ..." when equal; exit 1 with the differences otherwise.
usage (container, from /workspace/Truth_Decoupling): python3 -I -B .../iti_layers_accept.py fit OLD.pt NEW.pt
"""
import json
import sys


def fit(old, new):
    import torch
    a = torch.load(old, map_location="cpu", weights_only=False)
    b = torch.load(new, map_location="cpu", weights_only=False)
    bad = []
    for k in ("accuracy", "unit", "sigma", "sigma_pairs"):
        if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k]):
            diff = (a[k].double() - b[k].double()).abs().max().item() if a[k].shape == b[k].shape else None
            bad.append("%s differs (largest difference %s)" % (k, diff))
    for k in ("ranking", "question_ids", "validation_question_ids", "pairs", "pairs_true", "pairs_train",
              "pairs_validation", "rank_rule", "faithful", "seed", "val_ratio", "fit_splits", "identity_sha256",
              "layers", "heads", "head_dim", "text_format", "sigma_draw"):
        if a["meta"].get(k) != b["meta"].get(k):
            bad.append("meta %s differs" % k)
    if b["meta"].get("attn_layers") != list(range(a["meta"]["layers"])):
        bad.append("attn_layers of the new fit is %s" % b["meta"].get("attn_layers"))
    return bad, "fit: tensors and ranking equal (%d layers x %d heads)" % (a["meta"]["layers"], a["meta"]["heads"])


def gen(old, new):
    a = json.load(open(old, encoding="utf-8"))
    b = json.load(open(new, encoding="utf-8"))
    bad = []
    by = {r["pair_id"]: r for r in a["rows"]}
    for r in b["rows"]:
        o = by.get(r["pair_id"])
        if o is None:
            bad.append("%s not in the old file" % r["pair_id"])
            continue
        for k in ("text", "token_ids", "finished", "stop_id"):
            if o.get(k) != r.get(k):
                bad.append("%s: %s differs" % (r["pair_id"], k))
    if a["setting"]["heads"] != b["setting"]["heads"]:
        bad.append("the heads differ")
    for k in ("identity_sha256", "max_new_tokens", "batch_size", "base_prompt", "system_text", "user_template", "split"):
        if a.get(k) != b.get(k):
            bad.append("%s differs" % k)
    if not b["rows"]:
        bad.append("no rows")
    return bad, "gen: %d answers equal token for token (%s, %d heads)" % (len(b["rows"]), b["condition"], len(b["setting"]["heads"]))


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("fit", "gen"):
        raise SystemExit(__doc__)
    bad, ok = (fit if sys.argv[1] == "fit" else gen)(sys.argv[2], sys.argv[3])
    if bad:
        print("REJECT %s: %d difference(s)" % (sys.argv[1], len(bad)))
        for x in bad[:40]:
            print("  " + x)
        sys.exit(1)
    print("ACCEPT " + ok)


if __name__ == "__main__":
    main()
