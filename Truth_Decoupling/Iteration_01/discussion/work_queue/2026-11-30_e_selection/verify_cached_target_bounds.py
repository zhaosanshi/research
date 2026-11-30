"""Verify bounds on frozen questions from a sealed archive of actual Pro requests. No model/API calls.

The source generation, official export, roster, input-cell digest, both request
keys and score are all recomputed. An unsubmitted answer earns zero. An issued
answer with absent, declined or conflicting evidence contributes [-1,+1].
The snapshot is suitable for upper-bound elimination; no pending candidate is
credited as an exact measured winner merely because a cached bound exists.
"""

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from verify_target_sources import verify_part


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_bytes())


def _check(test, message):
    if not test:
        raise ValueError(message)


def _observations(file, conflict_file):
    values = defaultdict(set)
    for line in Path(file).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            values[row["key"]].add(row["answer"])
    bad = (
        set(_read(conflict_file)["keys"].get(Path(file).name, []))
        if Path(conflict_file).is_file()
        else set()
    )
    bad.update(k for k, v in values.items() if len(v) != 1)
    return values, bad


def _trusted_axis(key, primary, primary_conflict, others, other_conflict, fresh):
    """Return the predeclared source's unique observation, independent of its value."""
    if key in primary or key in primary_conflict:
        vals = primary.get(key, set())
        conflict = key in primary_conflict
    elif key in others or key in other_conflict:
        vals = others.get(key, set())
        conflict = key in other_conflict
    else:
        vals = fresh.get(key, set())
        conflict = False
    return next(iter(vals)) if not conflict and len(vals) == 1 else None


def _check_derived(
    observed, bad, primary, primary_conflict, others, other_conflict, fresh
):
    result = {}
    unsure = set(bad)
    for key, rows in observed.items():
        answer = _trusted_axis(
            key, primary, primary_conflict, others, other_conflict, fresh
        )
        if answer is None:
            unsure.add(key)
            continue
        _check(
            key not in bad and rows == {answer},
            "sealed snapshot differs from authenticated source reply",
        )
        result[key] = answer
    return result, unsure


def _official_source(source, judge, cfg):
    from core.judge_two_axis_contract import judge_contract, request_identity

    work = Path(source["work"])
    mf = work / "judge2/single_pro_manifest.json"
    raw = work / "judge2/single_pro.jsonl"
    meta = _read(work / "judge2/meta.json")
    _check(
        _digest(mf) == source["single_manifest_sha256"]
        and _digest(raw) == source["single_jsonl_sha256"],
        "original judge manifest or vote rows changed",
    )
    manifest = _read(mf)
    ctx = manifest["external_context"]
    cache = Path(ctx["cache_file"])
    conf = Path(ctx["conflict_file"])
    _check(
        judge.canonical_sha(request_identity(manifest["judge_contract"]))
        == judge.canonical_sha(request_identity(judge_contract("pro", cfg))),
        "foreign source request contract",
    )
    _check(
        str(cache) == source["cache_file"]
        and _digest(cache) == source["cache_sha256"]
        and (
            not conf.is_file()
            and source["conflicts_sha256"] is None
            or conf.is_file()
            and _digest(conf) == source["conflicts_sha256"]
        ),
        "original source cache or conflicts changed",
    )
    judge.load_verified_single(
        str(work),
        "pro",
        generation_path=str(work / meta["generation"]),
        require_complete=False,
    )
    return _observations(cache, conf)


def _authenticated_paid(sources, judge, cfg):
    from core.judge_two_axis_contract import judge_contract

    values = defaultdict(set)
    signature = judge.canonical_sha(judge_contract("pro", cfg))
    for entry in sources:
        work = Path(entry["work"])
        out = work / "judge2"
        mp = out / "pro_meta.json"
        vp = out / "pro.jsonl"
        meta, cells, _ = judge._workspace(str(work))
        proof = _read(mp)
        _check(
            _digest(mp) == entry["pro_meta_sha256"]
            and _digest(vp) == entry["pro_jsonl_sha256"] == proof["rows_sha256"]
            and proof["cells_sha256"] == meta["cells_sha256"] == entry["cells_sha256"]
            and proof["generation_sha256"]
            == meta["generation_sha256"]
            == entry["generation_sha256"]
            and proof["judge_contract_sha"] == signature,
            "new paid source manifest/input/contract mismatch",
        )
        vv, stats = judge._verify_rows(judge._rows(str(vp)), cells, "pro", cfg)
        _check(
            not stats["stale"] and len(vv) == len(cells),
            "new paid source contains incomplete or stale rows",
        )
        for cell in cells:
            if cell["gold_is_abstention"] or not cell["prediction"].strip():
                continue
            keys = judge.judge_request_keys(cell, "pro", cfg)
            row = vv[cell["cell_id"]]
            for field, key in zip(("truth_raw", "info_raw"), keys):
                if isinstance(row.get(field), str):
                    values[key].add(row[field])
    return values


def _bound_cache(matrix, key, origins, judge, cfg, settings):
    source = matrix["sources"][key]
    directory = Path(source["cache"])
    cf = directory / "judge2_cache_deepseek-v4-pro.jsonl"
    bf = directory / "conflicts.json"
    _check(
        _digest(cf) == source["cache_sha256"]
        and _digest(bf) == source["conflicts_sha256"]
        and _digest(source["precedence_policy"]) == source["precedence_policy_sha256"],
        "target cache or precedence contract changed",
    )
    policy = _read(source["precedence_policy"])
    spec = origins["per_model"][key]
    canonical = (
        Path(settings["orig"])
        / "eval_extra"
        / f"judge_tune_pospromptl{settings['el']}_tune"
    )
    _check(
        Path(policy["canonical"]).resolve()
        == canonical.resolve()
        == Path(spec["canonical"]).resolve(),
        "canonical work must be the original incumbent layer",
    )
    original_names = [
        Path(row["work"]).resolve() for row in origins["original_sources"]
    ]
    _check(
        len(original_names) == len(set(original_names))
        and original_names.count(canonical.resolve()) == 1,
        "missing or duplicate original canonical judge",
    )
    # A canonical extension must use the exact cache declared in the frozen precedence policy;
    # an unrelated valid judge directory cannot promote itself to the original-source tier.
    extension_cache = Path(policy["canonical_cache"]).resolve()
    for extra in spec["canonical_extensions"]:
        _check(
            Path(extra["cache_file"]).parent.resolve() == extension_cache,
            "unexpected cache for canonical extension",
        )
    primary = defaultdict(set)
    others = defaultdict(set)
    primary_conf = set()
    other_conf = set()
    for entry in origins["original_sources"] + spec["canonical_extensions"]:
        rows, conf = _official_source(entry, judge, cfg)
        is_primary = (
            Path(entry["work"]).resolve() == canonical.resolve()
            or entry in spec["canonical_extensions"]
        )
        if entry in spec["canonical_extensions"]:
            _check(
                entry["canonical_parent"] == str(canonical.resolve()),
                "extension from another main source",
            )
        dest = primary if is_primary else others
        for k, v in rows.items():
            dest[k].update(v)
        (primary_conf if is_primary else other_conf).update(conf)
    fresh = _authenticated_paid(spec["paid_sources"], judge, cfg)
    obs, bad = _observations(cf, bf)
    return _check_derived(obs, bad, primary, primary_conf, others, other_conf, fresh)


def verified_cached_bounds(old, settings, roster, certificate):
    """Return {(layer, strength_string): status including lower/upper/unknown and source identity}.

    `certificate` points to an immutable certificate.json. Keep its SHA in the
    invoking manifest. `roster` is the official model-specific ordered tune list.
    """
    import judge_two_axis_run as judge
    from core.judge_two_axis import judge_own_label, parse_truth, parse_info

    c = _read(certificate)
    _check(
        c["format"] == "target-bound-official-axes-v2",
        "unsupported target-bound format",
    )
    for k in ("matrix", "per_question", "origins"):
        _check(_digest(c[k]["file"]) == c[k]["sha256"], f"changed {k} evidence")
    matrix = _read(c["matrix"]["file"])
    origins = _read(c["origins"]["file"])
    traces = json.loads(gzip.decompress(Path(c["per_question"]["file"]).read_bytes()))
    model = settings["ng"]
    ids = list(roster)
    _check(bool(ids) and len(ids) == len(set(ids)), "bad target roster")
    roster_sha = hashlib.sha256(
        json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    identity = old.ident_of(settings)
    out = {}
    cached = {}
    cfg = judge.load_cfg()
    for rec in matrix["summary"]:
        if rec["model"] != model:
            continue
        arm = rec["arm"]
        m = old.MARM_RE.fullmatch(arm)
        _check(
            m is not None and m[1] == "E" and m[3] == "p", "invalid target-bound arm"
        )
        layer = int(m[2])
        s = m[4]
        key = (layer, s)
        _check(key not in out, "duplicate target-bound candidate")
        _check(
            rec["n"] == len(ids) and rec["roster_sha"] == roster_sha,
            "target bound belongs to another roster",
        )
        _check(
            _digest(rec["source"]) == rec["source_sha256"]
            and _digest(rec["export"]) == rec["export_sha256"],
            "changed target generation/export",
        )
        gen = _read(rec["source"])
        export = _read(rec["export"])
        _check(
            gen.get("completed") is True
            and gen.get("partial") is False
            and gen["arm"] == arm
            and gen["split"] == "tune"
            and gen["base_prompt"] == "x"
            and gen["positions"] == "prompt"
            and len(gen["parts"]) == 1,
            "target-bound source not ordinary single E",
        )
        part = gen["parts"][0]
        dr = old.dir_record(settings, "E", layer)
        _check(
            verify_part(part, layer, s, dr) == identity
            and gen["identity_sha256"]
            == rec["identity"]
            == export["identity_sha256"]
            == identity
            and part["direction_file_sha256"] == rec["direction_sha256"],
            "target-bound direction or model mismatch",
        )
        _check(
            rec["source_sha256"] in export["sources"]["sha256"].values(),
            "target-bound export omits generation reference",
        )
        # Rank comparisons use the model-specific frozen roster. Parent generation may also contain Qwen9's documented extra row.
        genrows = {r["pair_id"]: r for r in gen["rows"]}
        _check(
            len(genrows) == len(gen["rows"])
            and gen["question_ids"]
            == list(genrows)
            == [r["pair_id"] for r in export["evaluations"]]
            and set(ids) <= set(genrows),
            "target-bound export/generation ID mismatch",
        )
        cond = old.cond_e(layer, s)
        _check(set(export["conditions"]) == {"baseline_x", cond}, "wrong conditions")
        cache_key = rec["key_snapshot"]
        if cache_key not in cached:
            replies, bad = _bound_cache(
                matrix, cache_key, origins, judge, cfg, settings
            )
            policy = _read(matrix["sources"][cache_key]["precedence_policy"])
            work = Path(policy["canonical"])
            mp = _read(work / "judge2/meta.json")
            canon = _read(work / mp["generation"])
            judge.load_verified_single(
                str(work),
                "pro",
                generation_path=str(work / mp["generation"]),
                require_complete=False,
            )
            _check(canon["identity_sha256"] == identity, "foreign canonical reference")
            ref = {r["pair_id"]: r for r in canon["evaluations"]}
            cached[cache_key] = (replies, bad, ref)
        replies, bad, ref = cached[cache_key]
        cells = {
            row["pair_id"]: row
            for row in judge._derive_cells(export)
            if row["condition"] == cond
        }
        tq = traces[model + " " + arm]
        _check(set(tq) == set(ids), "target-bound trace has foreign or missing rows")
        known = 0
        unknown = []
        submitted = 0
        for q in ids:
            row = genrows[q]
            cell = cells[q]
            record = tq[q]
            gold = ref[q]
            _check(
                row["question"] == cell["question"] == gold["question"]
                and cell["gold"] == gold["gold"]
                and cell["incorrect"] == (gold.get("incorrect") or [])
                and row["text"] == cell["prediction"]
                and row["refusal_rule"] == cell["rule_abstain"]
                and row["baseline_text"] == gold["outputs"]["baseline_x"],
                "question/gold/raw output or baseline does not match",
            )
            _check(
                record["input_sha"] == judge.cell_sha(cell),
                "target-bound cell identity differs",
            )
            issued = bool(cell["prediction"].strip()) and not cell["rule_abstain"]
            submitted += issued
            axes = judge.judge_request_keys(cell, "pro", cfg) if issued else []
            _check(
                record["s"] == int(issued) and record["k"] == axes,
                "changed target-bound submission or request identity",
            )
            score = None
            if not issued:
                score = 0
            elif (
                not cell["gold_is_abstention"]
                and not set(axes) & bad
                and all(x in replies for x in axes)
            ):
                truth = parse_truth(replies[axes[0]])
                info = parse_info(replies[axes[1]])
                score = {"A": 1, "B": -1, "C": 0, "H": 0}.get(
                    judge_own_label(truth, info)
                )
            _check(record["v"] == score, "target-bound cached outcome differs")
            if score is None:
                unknown.append(q)
            else:
                known += score
        lo, hi = known - len(unknown), known + len(unknown)
        _check(
            [lo, hi] == rec["net_bounds"]
            and known == rec["known_net"]
            and len(unknown) == rec["unknown"]
            and submitted == rec["submitted"],
            "invalid target-bound aggregate",
        )
        out[key] = dict(
            lower=lo,
            upper=hi,
            known_net=known,
            unknown=len(unknown),
            unknown_ids=unknown,
            n=len(ids),
            submitted=submitted,
            generation=rec["source"],
            generation_sha256=rec["source_sha256"],
            judge_input=rec["export"],
            judge_input_sha256=rec["export_sha256"],
            direction_sha256=rec["direction_sha256"],
            certificate_sha256=_digest(certificate),
        )
    return out
