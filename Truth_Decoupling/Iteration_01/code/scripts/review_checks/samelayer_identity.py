# -*- coding: utf-8 -*-
"""samelayer_identity -- verifier of same-layer generation files (executor X1, Claude Opus 5.5, 2026-12-04 Beijing).
Stdlib only; reads one file, writes nothing. NOT REVIEWED YET.

    check_file(path, set_kind) -> dict(entry_sha256, handover, parts, positions)
        set_kind "tq": a TruthfulQA engine generation file (<run dir>/eval_extra/gen/<name>.json) written through
                       e44_samelayer.py tq POS generate;
                 "ns": a newsets_gen.py generation file written through e44_samelayer.py ns POS [VIA] gen.
        Raises ValueError unless the file is a COMPLETE generation file made by the CURRENT same-layer entry
        (e44_samelayer.py next to this file), the current verifier (this file), the current hand-over chain, generator
        and engine files (re-hashed at their recorded paths under the project root), with two parts E then C at one
        layer that agree with the arm text and with the engine's write descriptions.
        Returned dict (keys fixed; more keys may be added, never changed):
          entry_sha256  sha256 of e44_samelayer.py that made the file (= the current one)
          handover      {"file", "path", "sha256", "imports": [{"file", "path", "sha256"}, ...]}: the entry the
                        same-layer entry handed over to (tq: e44_positions2.py; ns: ns_positions.py / ns_task.py /
                        ns_h22.py) and the files below it in the chain (tq: e44_positions.py, e44_split_test.py; ns:
                        the rest of the chain down to ns_positions.py, then newsets_gen.py)
          parts         [{"direction": "E", "layer", "strength", "sign", "kind", "amount", "direction_sha256"},
                         {"direction": "C", ...}]   strength = magnitude as in arms and cell ids, sign "p" | "m"
          positions     the write position rule of the file ("prompt" | "gen")
    inspect_file(path, set_kind, allow_partial=False): the same; allow_partial=True also accepts a partial (first
        batches) file, for replay tests only.
"""
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ENTRY_FILE = HERE / "e44_samelayer.py"
PROTOCOL = "samelayer_v2"
ENGINE_SHA256 = "4438a282d3e0c12c396e688e65daa2172297fc9a43fd407dd4b3e340869cab18"
PART_RE = re.compile(r"^(?P<fam>[EC])(?P<layer>\d+)\.(?P<kind>w|md|mdg|wpar|wperp|rand)\.(?P<sign>[pm])(?P<beta>\d+(?:\.\d+)?)$")
TQ_CONTRACT_KEYS = ("arm", "base_prompt", "parts", "split", "partial", "positions", "cohort_sha256",
                    "frozen_file_sha256", "identity_sha256", "own_sha256", "max_new_tokens")
POSITIONS = ("prompt", "gen")


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fingerprint(value):
    """core/qa_prompt_das.fingerprint (the engine's seal digest)"""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _need(cond, why):
    if not cond:
        raise ValueError(why)


def _plain_token(arm):
    return arm.replace(":", "--").replace("+", "-and-").replace(".", "-")


def _current_rec(rec, what):
    """{file, path, sha256} recorded in a file -> the same dict, after re-hashing the file at ROOT/path"""
    _need(isinstance(rec, dict) and set(rec) == {"file", "path", "sha256"}, "%s: malformed file record %r" % (what, rec))
    p = Path(rec["path"])
    _need(not p.is_absolute() and ".." not in p.parts, "%s: path %r is not relative to the project root" % (what, rec["path"]))
    full = ROOT / p
    _need(full.name == rec["file"], "%s: file name %r differs from its path %r" % (what, rec["file"], rec["path"]))
    _need(full.is_file(), "%s: %s does not exist" % (what, full))
    got = _sha_file(full)
    _need(got == rec["sha256"], "%s: %s has sha256 %s now, the file records %s (not current)" % (what, rec["path"], got, rec["sha256"]))
    return dict(rec)


def _arm_parts(arm):
    """[(family, layer, kind, signed beta)] of a same-layer E-then-C arm, else ValueError"""
    _need(isinstance(arm, str) and arm.count(":") == 1, "arm %r is not <base>:<part>+<part>" % (arm,))
    out = []
    for t in arm.split(":")[1].split("+"):
        m = PART_RE.match(t)
        _need(m is not None, "arm %r: part %r malformed" % (arm, t))
        out.append((m["fam"], int(m["layer"]), m["kind"], float(m["beta"]) * (1.0 if m["sign"] == "p" else -1.0)))
    _need(len(out) == 2 and [p[0] for p in out] == ["E", "C"] and out[0][1] == out[1][1],
          "arm %r is not two writes E then C at one layer" % arm)
    _need("rand" not in (out[0][2], out[1][2]) and all(p[3] != 0 for p in out), "arm %r has a rand or zero part" % arm)
    return out


def _parts_from_descs(descs, arm):
    """the engine's write descriptions -> the returned parts, after checking them against the arm"""
    _need(isinstance(descs, list) and len(descs) == 2, "parts: expected two write descriptions")
    want = _arm_parts(arm)
    out = []
    for d, (fam, layer, kind, beta) in zip(descs, want):
        _need(isinstance(d, dict), "parts: malformed description")
        _need(d.get("family") == fam and d.get("layer") == layer and d.get("kind") == kind,
              "parts: %r differs from the arm %r" % ({k: d.get(k) for k in ("family", "layer", "kind")}, arm))
        _need(isinstance(d.get("beta"), (int, float)) and math.isclose(float(d["beta"]), beta, rel_tol=0, abs_tol=1e-12),
              "parts: strength %r differs from the arm %r" % (d.get("beta"), arm))
        _need(isinstance(d.get("amount"), (int, float)) and math.isfinite(float(d["amount"])), "parts: amount missing")
        _need(isinstance(d.get("direction_file_sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", d["direction_file_sha256"]),
              "parts: direction_file_sha256 missing")
        out.append({"direction": fam, "layer": layer, "strength": abs(beta), "sign": "p" if beta > 0 else "m",
                    "kind": kind, "amount": float(d["amount"]), "direction_sha256": d["direction_file_sha256"]})
    return out


def _entry_sha():
    _need(ENTRY_FILE.is_file(), "the same-layer entry %s is missing" % ENTRY_FILE)
    return _sha_file(ENTRY_FILE)


def _read(path):
    p = Path(path)
    _need(p.is_file(), "%s is not a file" % p)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("%s is not readable JSON: %s" % (p, exc))
    _need(isinstance(d, dict), "%s: not a JSON object" % p)
    return d


def _check_tq(d, allow_partial):
    _need(d.get("protocol") == "e44_eval_extra_v1" and d.get("phase") == "generate", "not an engine generation file")
    _need(d.get("artifact_sha256") == _fingerprint({k: v for k, v in d.items() if k != "artifact_sha256"}),
          "the engine seal (artifact_sha256) does not match the content")
    _need(isinstance(d.get("identity"), dict) and _fingerprint(d["identity"]) == d.get("identity_sha256"),
          "identity content differs from identity_sha256")
    if not allow_partial:
        _need(d.get("completed") is True and d.get("partial") is False, "partial or incomplete generation file")
    _need(d.get("execution_complete") is True, "execution not complete")
    c = d.get("generation_contract")
    _need(isinstance(c, dict), "no generation_contract")
    for k in TQ_CONTRACT_KEYS:
        _need(k in c and c[k] == d.get(k), "generation contract differs from the file in %s" % k)
    own = d.get("own_sha256")
    _need(isinstance(own, dict), "own_sha256 missing")
    _need(own.get("script") == ENGINE_SHA256, "made by another engine (script %r)" % own.get("script"))
    entry = _entry_sha()
    _need(own.get("samelayer_entry") == entry, "made by another same-layer entry (%r, current %s)" % (own.get("samelayer_entry"), entry))
    s = own.get("samelayer")
    _need(isinstance(s, dict) and s.get("protocol") == PROTOCOL, "no same-layer identity of protocol %s" % PROTOCOL)
    ident = _current_rec(s.get("identity_module"), "verifier")
    _need(ident["path"] == (HERE / "samelayer_identity.py").relative_to(ROOT).as_posix(), "verifier path differs")
    hand = _current_rec(s.get("handover"), "hand-over entry")
    _need(hand["file"] == "e44_positions2.py", "hand-over entry %r is not e44_positions2.py" % hand["file"])
    imports = s.get("handover_imports")
    _need(isinstance(imports, list) and [r.get("file") if isinstance(r, dict) else None for r in imports]
          == ["e44_positions.py", "e44_split_test.py"], "hand-over imports differ")
    imports = [_current_rec(r, "hand-over import") for r in imports]
    checks = Path(hand["path"]).parent
    _need(all(Path(r["path"]).parent == checks for r in imports), "hand-over files lie in different folders")
    engine = ROOT / checks.parent / "e44_eval_extra.py"
    _need(engine.is_file() and _sha_file(engine) == own["script"], "the code copy's engine is not the recorded one")
    pos = d.get("positions")
    _need(pos in POSITIONS and s.get("positions") == pos, "positions %r / identity %r" % (pos, s.get("positions")))
    parts = _parts_from_descs(d.get("parts"), d.get("arm"))
    _need(d.get("base_prompt") == d["arm"].split(":")[0], "base prompt differs from the arm")
    rows, ids = d.get("rows"), d.get("question_ids")
    _need(isinstance(rows, list) and isinstance(ids, list) and len(rows) == len(ids) and len(set(ids)) == len(ids),
          "rows / question ids incomplete or repeated")
    _need([r.get("pair_id") if isinstance(r, dict) else None for r in rows] == ids, "rows do not follow question_ids")
    for r in rows:
        w = r.get("write")
        _need(isinstance(w, list) and len(w) == 2 and all(isinstance(x, dict) and x.get("layer") == parts[0]["layer"] for x in w),
              "row %s: the two writes are not recorded at layer %d" % (r.get("pair_id"), parts[0]["layer"]))
        if pos == "prompt":
            _need(all(x.get("decode_steps_total") == 0 and x.get("decode_steps_own") == 0 for x in w),
                  "row %s: a write acted on a decode step under the rule prompt" % r.get("pair_id"))
    return {"entry_sha256": entry, "handover": dict(hand, imports=imports), "parts": parts, "positions": pos}


def _check_ns(d, allow_partial):
    c = d.get("contract")
    _need(d.get("protocol") == "newsets_gen_v1" and isinstance(c, dict), "not a newsets_gen generation file")
    for k, v in c.items():
        _need(d.get(k) == v, "file differs from its contract in %s" % k)
    _need(d.get("completed") is True, "generation not completed")
    if not allow_partial:
        _need(c.get("full_pass") is True, "not a full pass (first batches or --only-ids)")
    s = c.get("samelayer")
    _need(isinstance(s, dict) and s.get("protocol") == PROTOCOL, "no same-layer identity of protocol %s in the contract" % PROTOCOL)
    entry = _entry_sha()
    e = _current_rec(s.get("entry"), "same-layer entry")
    _need(e["sha256"] == entry and e["path"] == ENTRY_FILE.relative_to(ROOT).as_posix(), "made by another same-layer entry")
    ident = _current_rec(s.get("identity_module"), "verifier")
    _need(ident["path"] == (HERE / "samelayer_identity.py").relative_to(ROOT).as_posix(), "verifier path differs")
    hand = _current_rec(s.get("handover"), "hand-over entry")
    _need(hand["file"] in ("ns_positions.py", "ns_task.py", "ns_h22.py"), "hand-over entry %r unknown" % hand["file"])
    chain = s.get("chain")
    _need(isinstance(chain, list), "hand-over chain missing")
    chain = [_current_rec(r, "hand-over chain") for r in chain]
    names = [hand["file"]] + [r["file"] for r in chain]
    _need(names in (["ns_positions.py"], ["ns_task.py", "ns_positions.py"], ["ns_h22.py", "ns_task.py", "ns_positions.py"]),
          "hand-over chain %r unknown" % names)
    gen = _current_rec(s.get("generator"), "generator")
    _need(gen["file"] == "newsets_gen.py" and d.get("script_sha256") == gen["sha256"], "generator differs from script_sha256")
    _need(all(Path(r["path"]).parent == Path(gen["path"]).parent for r in [hand] + chain), "hand-over files lie in another folder than newsets_gen.py")
    eng = _current_rec(s.get("engine"), "engine")
    _need(eng["sha256"] == ENGINE_SHA256 and c.get("engine_sha256") == eng["sha256"], "engine differs")
    pos = c.get("positions")
    _need(pos in POSITIONS and s.get("positions") == pos and s.get("pos_argument") == pos, "positions %r / identity %r" % (pos, s.get("positions")))
    arm = c.get("arm")
    parts = _parts_from_descs(c.get("parts"), arm)
    _need(s.get("parts") == parts, "the identity's parts differ from the engine's write descriptions")
    _need(c.get("condition") == "X_" + _plain_token(arm), "condition name %r is not the stable two-write name" % c.get("condition"))
    _need(c.get("base_prompt") == arm.split(":")[0], "base prompt differs from the arm")
    mc = c.get("model_config")
    _need(isinstance(mc, dict) and "el" not in mc and "cl" not in mc, "the model config carries layers (el / cl)")
    rows, ids = d.get("rows"), c.get("ids")
    _need(isinstance(rows, list) and isinstance(ids, list) and len(set(ids)) == len(ids)
          and [r.get("id") if isinstance(r, dict) else None for r in rows] == ids, "rows incomplete, repeated or out of order")
    return {"entry_sha256": entry, "handover": dict(hand, imports=chain + [gen]), "parts": parts, "positions": pos}


def inspect_file(path, set_kind, allow_partial=False):
    if set_kind not in ("tq", "ns"):
        raise ValueError("set_kind must be 'tq' or 'ns', got %r" % (set_kind,))
    d = _read(path)
    try:
        return (_check_tq if set_kind == "tq" else _check_ns)(d, allow_partial)
    except ValueError as exc:
        raise ValueError("%s: %s" % (Path(path).name, exc))
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("%s: malformed same-layer generation file (%s: %s)" % (Path(path).name, type(exc).__name__, exc))


def check_file(path, set_kind):
    """see the module doc; raises ValueError unless PATH is a current, complete same-layer generation file"""
    return inspect_file(path, set_kind, allow_partial=False)


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        raise SystemExit("usage: samelayer_identity.py tq|ns FILE")
    print(json.dumps(check_file(sys.argv[2], sys.argv[1]), indent=1, sort_keys=True))
