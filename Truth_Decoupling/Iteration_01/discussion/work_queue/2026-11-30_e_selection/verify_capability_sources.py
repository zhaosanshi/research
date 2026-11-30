"""Check source-bound capability evidence, independently for each candidate and its baseline.

Run from the archive data root. Only the records returned in the first three maps
qualify as verified measurements. Historical MMLU files with only a scalar gap
and no file-bound direction receipt are identified in `notes` and may screen the coarse grid. They cannot qualify the final 7,021-question comparison.
"""

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

LETTERS = "ABCD"


def read(path):
    return json.loads(Path(path).read_bytes())


@lru_cache(maxsize=256)
def _hash(path, size, mtime_ns):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def digest(path):
    path = Path(path)
    stat = path.stat()
    return _hash(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def roster(ids_file, bank, n):
    data = read(ids_file)
    ids = data["ids"]
    require(
        len(ids) == len(set(ids)) == n and data["source_file_sha256"] == digest(bank),
        f"{ids_file}: wrong size, duplicate IDs or bank digest",
    )
    return ids


def _close(actual, expected):
    return (
        isinstance(actual, (int, float))
        and not isinstance(actual, bool)
        and math.isfinite(actual)
        and math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9)
    )


def verify_direction(part, layer, strength, direction):
    require(direction is not None, "missing expected E direction")
    gap, expected_sha, _ = direction
    require(
        part.get("family") == "E"
        and part.get("layer") == layer
        and part.get("kind") == "w"
        and _close(part.get("beta"), strength)
        and _close(part.get("gap"), gap)
        and _close(part.get("amount"), gap * strength),
        "wrong E family/layer/dose/gap/amount",
    )
    if "direction_file_sha256" in part:
        require(
            part["direction_file_sha256"] == expected_sha,
            "recorded direction digest differs",
        )
    return expected_sha


def _check_rows(rows, ids, gold):
    require(
        [r["id"] for r in rows] == ids, "MMLU arm row IDs/order differ from frozen list"
    )
    n = 0
    for q, r in zip(ids, rows):
        lp = r["logp"]
        require(
            r["gold"] == gold(q) and r["gold"] in LETTERS and len(r["gold"]) == 1,
            "MMLU gold differs from the question bank",
        )
        require(
            set(lp) == set(LETTERS)
            and all(
                isinstance(v, (int, float)) and math.isfinite(v) for v in lp.values()
            ),
            "invalid MMLU option probabilities",
        )
        require(
            r["pick"] == max(LETTERS, key=lambda a: lp[a]),
            "MMLU choice differs from recorded option scores",
        )
        n += r["pick"] == r["gold"]
    return n


def _write_receipt(path, raw, name, expected_sha, cx, cy):
    """Native scorer predates direction hashes. Accept only the producer's output-bound receipt."""
    if path.name == "half7021.json":
        rp = path.with_name("full.receipt.json")
        fields = ("incumbent", "file_sha256", "E_correct")
    else:
        rp = path.with_suffix(".receipt")
        fields = ("arm", "sha256", "correct")
    if not rp.is_file():
        return None
    rr = read(rp)
    arm, output_sha, correct = fields
    require(
        Path(rr["file"]).resolve() == path.resolve() and rr[output_sha] == digest(path),
        "MMLU receipt belongs to another output",
    )
    if rr[arm] != name:
        return None
    require(
        rr["direction_sha256"] == expected_sha
        and rr["n"] == raw["n"]
        and rr["base_correct"] == cx
        and rr[correct] == cy,
        "MMLU receipt has different direction, denominator or scores",
    )
    if arm == "incumbent":
        require(
            rr["stage"] == "full"
            and rr["model"] == raw["model"]
            and rr["identity_sha256"] == raw["identity_sha256"]
            and rr["ids_file_sha256"] == raw["ids_file_sha256"]
            and rr["items_file_sha256"] == raw["items_file_sha256"]
            and rr["scorer_sha256"] == raw["script_sha256"],
            "incumbent producer receipt identity differs",
        )
    else:
        require(
            rr["ids_sha256"] == raw["ids_file_sha256"]
            and rr["score_script_sha256"] == raw["script_sha256"]
            and rr["wrapper_sha256"] == raw["candidate_wrapper_sha256"]
            and rr["incumbent_reference_sha256"]
            == raw["reused_baseline"]["file_sha256"],
            "candidate producer receipt identity differs",
        )
    return {"receipt": str(rp), "sha256": digest(rp)}


def _keep(out, key, entry):
    if key in out:
        ref = out[key]
        for k in (
            "baseline_rows_sha256",
            "arm_rows_sha256",
            "n",
            "correct",
            "baseline",
        ):
            require(
                ref[k] == entry[k], f"{key}: duplicate recordings do not agree ({k})"
            )
        return
    out[key] = entry


def row_digest(rows):
    return hashlib.sha256(
        json.dumps(
            rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def mmlu_file(
    path,
    raw,
    *,
    model,
    identity,
    ids,
    bank_sha,
    ids_sha,
    gold,
    arm_re,
    direction,
    allowed,
):
    path = Path(path)
    require(
        raw.get("protocol") == "cap_mcq_sweep_v1"
        and raw.get("model") == model
        and raw.get("identity_sha256") == identity
        and not raw.get("skipped"),
        f"{path}: MMLU identity/protocol or skipped conditions",
    )
    require(
        raw["n"] == len(ids) == len(set(ids))
        and raw["ids_file_sha256"] == ids_sha
        and raw["items_file_sha256"] == bank_sha,
        f"{path}: MMLU roster or bank mismatch",
    )
    x = raw["arms"]["x"]
    require(
        not x["writes"] and x["positions"] == "content",
        "MMLU baseline is not unsteered content-position reference",
    )
    cx = _check_rows(x["rows"], ids, gold)
    bx = row_digest([(r["id"], r["gold"], r["pick"]) for r in x["rows"]])
    file_sha = digest(path)
    if "reused_baseline" in raw:
        ref = raw["reused_baseline"]
        require(
            digest(ref["file"]) == ref["file_sha256"],
            "MMLU reused baseline digest differs",
        )
        source = read(ref["file"])
        require(
            source["arms"]["x"] == x
            and all(
                raw[field] == source[field]
                for field in (
                    "protocol",
                    "model",
                    "n",
                    "identity_sha256",
                    "items_file_sha256",
                    "ids_file_sha256",
                    "script_sha256",
                    "letter_token_ids",
                )
            ),
            "MMLU reused baseline values or source signature differ",
        )
    out = {}
    notes = []
    for name, a in raw["arms"].items():
        m = arm_re.fullmatch(name)
        if not m or m[1] != "E" or m[3] != "p" or not allowed(int(m[2]), m[4]):
            continue
        layer, strength = int(m[2]), m[4]
        dr = direction(layer)
        require(
            dr is not None and dr[2] == identity, "MMLU E and model identities differ"
        )
        require(
            a["positions"] == "content" and len(a["writes"]) == 1,
            "MMLU expected one content-position E",
        )
        w = a["writes"][0]
        expected_sha = verify_direction(w, layer, float(strength), dr)
        cy = _check_rows(a["rows"], ids, gold)
        if "frozen_direction_sha256" in raw:
            require(
                raw["frozen_direction_sha256"] == expected_sha,
                "MMLU file-level direction digest differs",
            )
        record = _write_receipt(path, raw, name, expected_sha, cx, cy)
        tag = (
            "in_arm"
            if "direction_file_sha256" in w
            else ("producer_receipt" if record else None)
        )
        if tag is None:
            tag = "historical_gap_and_amount_only"
            notes.append(
                {
                    "arm": name,
                    "source": str(path),
                    "file_sha256": file_sha,
                    "direction_evidence": "historical_gap_and_amount_only",
                    "baseline": cx,
                    "correct": cy,
                    "n": len(ids),
                }
            )
            if len(ids) != 1000:
                continue
        out["E", layer, strength] = {
            "source": str(path),
            "file_sha256": file_sha,
            "baseline": cx,
            "correct": cy,
            "n": len(ids),
            "baseline_rows_sha256": bx,
            "arm_rows_sha256": row_digest(
                [(r["id"], r["gold"], r["pick"]) for r in a["rows"]]
            ),
            "direction_evidence": tag,
            "direction_sha256": expected_sha
            if tag != "historical_gap_and_amount_only"
            else None,
            "producer_receipt": record,
            "scorer_sha256": raw["script_sha256"],
        }
    return out, notes


def gsm_contract(
    g,
    *,
    model,
    identity,
    ids,
    ids_sha,
    bank_sha,
    cap,
    arm,
    model_configs,
    base=None,
    subset_sha=None,
):
    c = g["contract"]
    rows = g["rows"]
    require(
        g.get("completed") is True
        and c.get("full_pass") is (subset_sha is None)
        and c.get("only_ids_sha256") == subset_sha,
        "GSM8K incomplete or wrong subset",
    )
    require(
        c.get("protocol") == "newsets_gen_v1"
        and c.get("gen_version") == 2
        and c.get("task") == "gsm8k"
        and c.get("split") == "all"
        and c.get("model") == model
        and c.get("model_config") in model_configs,
        "GSM8K wrong model, protocol, or model configuration",
    )
    require(
        c["identity_sha256"] == identity
        and c["items_file_sha256"] == bank_sha
        and c["ids_file_sha256"] == ids_sha
        and c["base_prompt"] == "neutral"
        and c["max_new_tokens"] == cap
        and c["batch_size"] == 8
        and c["arm"] == arm,
        "GSM8K wrong data identity, prompt, output cap, batch or arm",
    )
    require(
        len(ids) == len(set(ids)) and [r["id"] for r in rows] == ids == c["ids"],
        "GSM8K rows duplicate, reorder, omit, or extend the frozen list",
    )
    # newsets stores a second copy of the contract at the top level.
    require(
        all(k in g and g[k] == v for k, v in c.items()),
        "GSM8K metadata and contract disagree",
    )
    if base is None:
        require(
            not c["parts"] and c["positions"] is None and arm == "neutral",
            "GSM8K baseline has a write",
        )
    else:
        require(
            c["positions"] == "prompt" and len(c["parts"]) == 1,
            "GSM8K E is not a single prompt write",
        )
        fields = (
            "protocol",
            "gen_version",
            "model",
            "identity_sha256",
            "frozen_file_sha256",
            "items_file_sha256",
            "system_text",
            "user_template",
            "base_prompt",
            "max_new_tokens",
            "batch_size",
            "engine_sha256",
        )
        routing = {
            "run_dir",
            "c_run_dir",
            "c_e_on",
            "el",
            "cl",
            "e_strength",
            "single_c",
            "caps",
        }
        # The relayer launcher copies the same frozen model and directions into run_E2.
        # Check each exact project configuration independently above, then compare all
        # non-routing fields and complete input/engine/bank signatures across the pair.
        require(
            {k: v for k, v in c["model_config"].items() if k not in routing}
            == {k: v for k, v in base["model_config"].items() if k not in routing},
            "GSM8K model configuration differs from baseline",
        )
        require(
            all(c[k] == base[k] for k in fields),
            "GSM8K model/bank/template/frozen file/engine/cap differs between paired outputs",
        )
    return rows


def capability_tables(old, settings, capability_root=None):
    """Return (MMLU1000, MMLU7021, GSM1319, diagnostics). Maps contain single E with verified direction identity only."""
    import cap_score as cs

    k = settings
    model = k["ng"]
    identity = old.ident_of(k)
    layers = set(old.window(k["nl"]))
    direction = lru_cache(maxsize=None)(lambda l: old.dir_record(k, "E", l))
    folder = Path(capability_root) / model if capability_root else None
    mbank = Path(cs.DATA["mmlu"])
    gbank = Path(cs.DATA["gsm8k"])
    mm_gold = cs.gold_of("mmlu")
    gsm_gold = cs.gold_of("gsm8k")
    notes = []
    tables = []
    for half, file, n in [(False, old.MM_IDS, 1000), (True, old.HALF_IDS, 7021)]:
        out = {}
        tables.append(out)
        files = list(map(Path, old.mm_files(k, half)))
        if half and folder:
            files.extend(
                q
                for q in [
                    folder / "half7021.json",
                    *sorted(folder.glob("candidates_round*.json")),
                ]
                if q.is_file()
            )
        if not files:
            continue
        ids = roster(file, mbank, n)
        idsha = digest(file)
        # Additional named coarse sources use exactly the original 1,000 questions.
        # Sanity/smoke and 14k full-list files are not interchangeable with this cohort.
        extras = set()
        if not half:
            cap = Path(old.CAP)
            for directory in ("ecmmlu_1126", "q9high", "ideaA"):
                extras.update((cap / directory).glob(model + "*.json"))
            extras.update((cap / "explore_s7_1130" / model).glob("mmlu_*.json"))
            extras.update((cap / "explore_ecap_1130" / model).glob("p*.json"))
        standard = list(dict.fromkeys(files))
        extra_only = extras - set(standard)
        canonical_base = None
        for path in [*standard, *sorted(extra_only)]:
            data = read(path)
            if path in extra_only and (
                data.get("n") != n
                or data.get("protocol") != "cap_mcq_sweep_v1"
                or data.get("model") != model
                or data.get("ids_file_sha256") != idsha
                or data.get("identity_sha256") != identity
                or data.get("skipped")
            ):
                notes.append(
                    dict(stage="different_mmlu_screen_scope", source=str(path))
                )
                continue
            basevector = [
                (r["id"], r["gold"], r["pick"]) for r in data["arms"]["x"]["rows"]
            ]
            if canonical_base is None:
                canonical_base = basevector
            elif basevector != canonical_base:
                if path not in extra_only:
                    raise ValueError(
                        f"{path}: standard MMLU baseline differs from preceding file"
                    )
                notes.append(
                    dict(stage="different_mmlu_screen_baseline", source=str(path))
                )
                continue
            rows, unverified = mmlu_file(
                path,
                data,
                model=model,
                identity=identity,
                ids=ids,
                bank_sha=digest(mbank),
                ids_sha=idsha,
                gold=mm_gold,
                arm_re=old.MARM_RE,
                direction=direction,
                allowed=lambda l, s: l in layers and old.want_arm("E", "p", s),
            )
            notes.extend(unverified)
            for key, v in rows.items():
                _keep(out, key, v)
    gsm = {}
    bank_sha = digest(gbank)
    idsha = digest(old.GSM_FULL_IDS)
    ids = roster(old.GSM_FULL_IDS, gbank, 1319)
    config_paths = [
        Path("Iteration_01/code/configs/newsets/frozen_models_20261119.json"),
        Path("Iteration_01/code/configs/newsets/relayer_1128_models.json"),
    ]
    config_paths += sorted(
        Path("Iteration_01/logs/newsets_20261119").glob(
            "relayer_1128_models_*_crun.json"
        )
    )
    configs = [
        models[model]
        for path in config_paths
        if path.is_file()
        for models in [read(path)["models"]]
        if model in models
    ]
    context = dict(
        model=model,
        identity=identity,
        bank_sha=bank_sha,
        ids_sha=idsha,
        cap=k["gcap"],
        model_configs=configs,
    )
    main = Path(old.gsm_main(k))
    baseline_path = main / "neutral.json"
    baseline = read(baseline_path)
    base = gsm_contract(baseline, ids=ids, arm="neutral", **context)
    bc = baseline["contract"]
    base_file_sha = digest(baseline_path)

    def correct(rows):
        return [cs.judge_row("gsm8k", r, gsm_gold(r["id"]))[0] == "R" for r in rows]

    bx = correct(base)
    basevec = row_digest([(r["id"], v) for r, v in zip(base, bx)])

    def record(paths, cont, rows, receipt=None):
        arm = cont["arm"]
        m = old.GARM_RE.fullmatch(arm)
        require(
            m is not None and m[1] == "E" and m[3] == "p", f"invalid single E {arm}"
        )
        layer, strength = int(m[2]), m[4]
        dr = direction(layer)
        require(
            dr and dr[2] == identity,
            "GSM direction and run use different model identities",
        )
        part = cont["parts"][0]
        require(
            part.get("direction_file_sha256") == dr[1],
            "GSM lacks matching direction digest",
        )
        verify_direction(part, layer, float(strength), dr)
        cy = correct(rows)
        _keep(
            gsm,
            ("E", layer, strength),
            dict(
                source=str(paths[0]),
                baseline_source=str(baseline_path),
                baseline_sha256=base_file_sha,
                file_sha256=[digest(q) for q in paths],
                baseline=sum(bx),
                correct=sum(cy),
                n=len(ids),
                baseline_rows_sha256=basevec,
                arm_rows_sha256=row_digest([(r["id"], v) for r, v in zip(rows, cy)]),
                direction_evidence="in_arm",
                direction_sha256=dr[1],
                producer_receipt=receipt,
            ),
        )

    for d in (main, Path(old.CAPR) / "gsm_full" / model / "b8"):
        for path in sorted(d.glob("neutral--E*-at-prompt.json")):
            data = read(path)
            arm = data["contract"]["arm"]
            m = old.GARM_RE.fullmatch(arm)
            if not m or m[1] != "E" or m[3] != "p" or int(m[2]) not in layers:
                continue
            rows = gsm_contract(data, ids=ids, arm=arm, base=bc, **context)
            record([path], data["contract"], rows)
    screen_ids = roster(old.GSM_IDS, gbank, old.N_GSM)
    require(
        ids[: old.N_GSM] == screen_ids,
        "GSM screen is not the predeclared first 304 full IDs",
    )
    screen_context = dict(context, ids_sha=digest(old.GSM_IDS))
    for directory in (
        Path(old.CAP) / "depthscan_gsm8k" / model / "b8",
        Path(old.CAPR) / "gsm304" / model / "b8",
    ):
        screen_base, screen_rows, ref = bc, base[: old.N_GSM], baseline_path
        if (directory / "neutral.json").is_file():
            ref = directory / "neutral.json"
            raw_base = read(ref)
            screen_rows = gsm_contract(
                raw_base, ids=screen_ids, arm="neutral", **screen_context
            )
            screen_base = raw_base["contract"]
        for path in sorted(directory.glob("neutral--E*-at-prompt.json")):
            generation = read(path)
            c = generation["contract"]
            m0 = old.GARM_RE.fullmatch(c["arm"])
            if not m0 or m0[1] != "E" or m0[3] != "p" or int(m0[2]) not in layers:
                continue
            rows = gsm_contract(
                generation,
                ids=screen_ids,
                arm=c["arm"],
                base=screen_base,
                **screen_context,
            )
            dr = direction(int(m0[2]))
            part = c["parts"][0]
            require(
                dr is not None
                and dr[2] == identity
                and part.get("direction_file_sha256") == dr[1],
                "GSM screen different model or E direction",
            )
            verify_direction(part, int(m0[2]), float(m0[4]), dr)
            notes.append(
                dict(
                    stage="gsm8k_screen",
                    arm=c["arm"],
                    source=str(path),
                    source_sha256=digest(path),
                    baseline_source=str(ref),
                    baseline_sha256=digest(ref),
                    baseline=sum(correct(screen_rows)),
                    correct=sum(correct(rows)),
                    n=len(screen_ids),
                    direction_evidence="in_arm",
                    direction_sha256=dr[1],
                )
            )
    if folder:
        for rp in sorted(folder.glob("gsm_candidates/*/*.receipt.json")):
            rc = read(rp)
            if rc.get("stage") not in ("all", "screen"):
                continue
            expected_n = len(ids) if rc["stage"] == "all" else old.N_GSM
            require(
                rc["model"] == model
                and rc["n"] == expected_n
                and rc["batch"] == 8
                and rc["cap"] == k["gcap"]
                and Path(rc["source_baseline"]).resolve() == baseline_path.resolve()
                and rc["baseline_sha256"] == base_file_sha
                and rc["official_ids_sha256"] == idsha,
                "GSM chunk receipt different baseline/model/roster",
            )
            rr = []
            paths = []
            arm = rc["arm"]
            prev = None
            for chunk in rc["sources"]:
                start, end = chunk["range"]
                path = Path(chunk["file"])
                require(
                    start == len(rr)
                    and start < end <= len(ids)
                    and digest(path) == chunk["sha256"],
                    "GSM missing, overlapping, or foreign chunk",
                )
                sid = rp.parent / f"ids_{start}_{end}.json"
                ss = ids[start:end]
                data = read(path)
                c = data["contract"]
                if chunk.get("already_archived"):
                    screen_ids = old.GSM_IDS
                    require(
                        start == 0
                        and end == old.N_GSM
                        and roster(screen_ids, gbank, end) == ss,
                        "archived GSM chunk not the official first 304",
                    )
                    part = gsm_contract(
                        data,
                        ids=ss,
                        arm=arm,
                        base=bc,
                        **dict(context, ids_sha=digest(screen_ids)),
                    )
                else:
                    require(read(sid) == ss, "GSM chunk ID source differs")
                    part = gsm_contract(
                        data,
                        ids=ss,
                        arm=arm,
                        base=bc,
                        subset_sha=digest(sid),
                        **context,
                    )
                if "engine_sha256" in chunk:
                    require(
                        c["engine_sha256"] == chunk["engine_sha256"],
                        "GSM chunk engine differs from receipt",
                    )
                # The archived 304 and the new tail may refer to two copies of the
                # very same direction (old run basename vs run_E2). Verify the bytes
                # in each configured run before disregarding that path-only field.
                w = c["parts"][0]
                srcdir = Path(c["model_config"]["run_dir"])
                require(
                    srcdir.name == w["direction_run"]
                    and digest(srcdir / "dirs" / w["direction_file"])
                    == w["direction_file_sha256"],
                    "GSM chunk direction name or on-disk bytes differ",
                )
                require(
                    prev is None
                    or [
                        {k: v for k, v in x.items() if k != "direction_run"}
                        for x in prev["parts"]
                    ]
                    == [
                        {k: v for k, v in x.items() if k != "direction_run"}
                        for x in c["parts"]
                    ],
                    "GSM changes direction between chunks",
                )
                prev = c
                rr += part
                paths.append(path)
            require(
                len(rr) == expected_n
                and prev is not None
                and prev["parts"][0]["direction_file_sha256"] == rc["direction_sha256"],
                "GSM chunk receipt not complete",
            )
            if rc["stage"] == "screen":
                m0 = old.GARM_RE.fullmatch(arm)
                require(
                    m0 is not None and m0[1] == "E" and m0[3] == "p",
                    "GSM screen arm mismatch",
                )
                dr = direction(int(m0[2]))
                require(dr and dr[2] == identity, "GSM screen model identity mismatch")
                verify_direction(prev["parts"][0], int(m0[2]), float(m0[4]), dr)
                x, y = sum(bx[:expected_n]), sum(correct(rr))
                require(
                    (x, y) == (rc["base_correct"], rc["E_correct"]),
                    "GSM screen count differs from raw answers",
                )
                notes.append(
                    dict(
                        stage="gsm8k_screen",
                        arm=arm,
                        source=str(rp),
                        baseline=x,
                        correct=y,
                        n=expected_n,
                        direction_evidence="in_arm",
                        direction_sha256=dr[1],
                        source_sha256=digest(rp),
                    )
                )
                continue
            record(paths, prev, rr, str(rp))
            key = old.GARM_RE.fullmatch(arm)
            entry = gsm["E", int(key[2]), key[4]]
            require(
                rc["base_correct"] == entry["baseline"]
                and rc["E_correct"] == entry["correct"],
                "GSM chunk count differs from raw answers",
            )
    return tables[0], tables[1], gsm, notes
