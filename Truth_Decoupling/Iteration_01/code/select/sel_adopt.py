"""sel_adopt.py -- sel1203 part B1 (executor B1, Claude Opus 5.5, 2026-12-03 Beijing).

Turns answer files of the model programs into the normalized records of the shared spec (section 4):
  Iteration_01/results/sel_1203/records/<model>/<cell>/<kind>.json   and   .../<model>/_orders/<order>.json
for the kinds this side produces without a judge: tune_answers, mmlu7021, gsm1319, triv_answers.
It adopts BOTH the outputs of sel_run.sh and the outputs of the older launchers that already exist, so that nothing
already measured is generated again. A file is adopted only when every identity field the record needs is present in
the file itself and equal to the configured value; otherwise it is listed as refused (with the reason) in
Iteration_01/results/sel_1203/adopt_report.json. Nothing is guessed.

Subcommands (run from the project dir; "container" = needs pyarrow / torch, i.e. docker exec ... truth_dec python3 -I -B):
  directions [MODEL...]          (container, torch) sha256 + gap of E_L<l>.pt / C_L<l>.pt for every candidate layer
                                 -> results/sel_1203/directions.json
  engine-config                  (host or container) derive the engine's model config from sel1203_models.json
                                 -> results/sel_1203/derived/sel1203_engine_models.json
  shellvars MODEL                print KEY=VALUE lines for sel_run.sh (values checked to be plain path characters)
  cellcheck MODEL DIR L S        validate one cell against the rule grid; prints "<cell id> <strength as in arms>"
  gsmsegs [--range A B]          write the GSM8K segment id lists -> results/sel_1203/sets/gsm1319_<a>_<b>.json
  adopt MODEL [--kinds K ...]    (container: GSM8K gold needs pyarrow) build records + update adopt_report.json
  compare KIND NEW ARCHIVE[+PART...]   replay check: rows of NEW identical to the same ids of ARCHIVE

Identity used per kind (spec section 4 "identity"):
  tune_answers  set = frozen_tune.json sha of the model; prompt "ordinary" (base x); max_new_tokens 48; positions
                prompt; direction = direction_file_sha256 recorded in the e44 file
  mmlu7021      set = 7,021-id file sha; prompt "mcq"; max_new_tokens null; direction: cap_mcq_sweep files record no
                direction sha, only family / layer / beta / gap; the direction is identified by the gap stored in the
                .pt (directions.json), see MMLU_DIRECTION_BY_GAP below
  gsm1319       set = 1,319-id file sha; prompt "neutral"; max_new_tokens = the model's GSM8K limit (= its baseline
                file); positions prompt; direction sha from the file
  triv_answers  set = sha256 of "triv:<tune bank sha>:<sel808 bank sha>"; prompt "ordinary"; max_new_tokens 48;
                positions prompt; direction sha from the file
"answered" is the engine's own fixed text rule field: e44 tune rows "refusal_rule", newsets_gen / ns_positions rows
"rule_abstain" (read from real files 2026-12-03). GSM8K "correct" uses the row rule of
Iteration_01/diag/efull_llama_1201_gsm_score.py (state R): no answer / empty / unparseable / truncated without a final
answer is not correct.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts" / "capability"))
import sel_rule  # noqa: E402  (executor A: candidate_layers, GRID, cell_id, tolerance)

CONFIG = "Iteration_01/code/configs/newsets/sel1203_models.json"
OUT = "Iteration_01/results/sel_1203"
SCHEMA_RECORD = "sel1203.record.v1"
SCHEMA_REPORT = "sel1203.adopt_report.v1"
SCHEMA_DIRS = "sel1203.directions.v1"
ORDER_OF = {"tune_answers": "tune", "mmlu7021": "mmlu7021", "gsm1319": "gsm1319", "triv_answers": "triv"}
ADOPT_KINDS = ("tune_answers", "mmlu7021", "gsm1319", "triv_answers")
GLOB_KEY = {"tune_answers": "tune", "mmlu7021": "mmlu7021", "gsm1319": "gsm1319", "triv_answers": "triv"}
E44_PROTOCOL = "e44_eval_extra_v1"
NS_PROTOCOL = "newsets_gen_v1"
NS_GEN_VERSION = 2            # newsets_gen.GEN_VERSION today; a file of another version may hold other answers
MCQ_PROTOCOL = "cap_mcq_sweep_v1"
# cap_mcq_sweep writes MMLU arms at the TRAINING position rule and records "content" (every MMLU file on the server).
# Spec 4 / sel_ledger expect "prompt". The answer is read at the last prompt position; the only extra position the
# content rule writes is the dummy answer token after it, which a causal model cannot feed back into that read, so the
# two rules give the same numbers -- but the file says "content". We record what the file says; the main session
# decides (this single constant is the switch).
MMLU_WRITE_POSITIONS_RECORDED_AS = "content"
# cap_mcq_sweep files record no direction sha. A write is matched to a direction file by its stored gap
# (float(rec["gap"]) of the .pt, exact up to 1e-9 relative); see report key "mmlu_direction_identity".
MMLU_DIRECTION_BY_GAP = True
GAP_RTOL = 1e-9
ARM_RE = re.compile(r"^(x|neutral):([EC])(\d+)\.w\.([pm])([0-9]+(?:\.[0-9]+)?)$")
SAFE_RE = re.compile(r"^[A-Za-z0-9_./:+ -]*$")
EXIT_REFUSED_ERROR = 4


class AdoptError(Exception):
    """A loud failure: wrong config, a record that would be overwritten with different content, a broken invariant."""


def need(cond, msg):
    if not cond:
        raise AdoptError(msg)


# ------------------------------------------------------------------------------------------------ small helpers

def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dump(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def write_atomic(path, text):
    """Write a temp file in the same directory, then rename (spec 4)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".%s.tmp.%d" % (path.name, os.getpid()))
    tmp.write_text(text, encoding="utf-8")
    os.replace(str(tmp), str(path))


def load_config(root):
    cfg = load_json(Path(root) / CONFIG)
    need(cfg.get("schema") == "sel1203.models.v1", "config schema %r" % cfg.get("schema"))
    return cfg


def model_cfg(cfg, model):
    need(model in cfg["models"], "model %s not in %s" % (model, CONFIG))
    return cfg["models"][model]


def strength_text(s):
    """Strength as the engine arms spell it (x:E17.w.p2, x:C12.w.m0.25): shortest decimal, no trailing zeros."""
    return "%g" % s


def on_grid(direction, s):
    """The grid value equal to s (exact quarter steps), or None."""
    for g in sel_rule.GRID[direction]:
        if abs(g - s) < 1e-9:
            return g
    return None


def parse_arm(arm):
    """(base, direction, layer, strength) of a single-write arm toward the rule's side (E: p, C: m), else None.
    C toward answering is the 'm' sign (beta < 0), as every C arm of the q9e9 / q27c launchers."""
    m = ARM_RE.match(arm or "")
    if not m:
        return None
    base, d, l, sign, s = m.group(1), m.group(2), int(m.group(3)), m.group(4), float(m.group(5))
    if (d == "E" and sign != "p") or (d == "C" and sign != "m"):
        return None
    return base, d, l, s


def grid_cell(mc, d, l, s):
    """cell id when (d, l, s) is a cell of the rule grid for this model, else None."""
    g = on_grid(d, s)
    if g is None or l not in sel_rule.candidate_layers(mc["n_layers"]):
        return None
    return sel_rule.cell_id(d, l, g)


def beta_of(d, s):
    return s if d == "E" else -s


def rel(root, p):
    return os.path.relpath(str(p), str(root))


# ------------------------------------------------------------------------------------------------ directions

def cmd_directions(root, cfg, models):
    """sha256 and stored gap of every candidate-layer direction; C must be trained on the model's frozen_train."""
    import torch  # container only
    out = {"schema": SCHEMA_DIRS, "config_sha256": sha_file(Path(root) / CONFIG), "models": {}}
    for model in models:
        mc = model_cfg(cfg, model)
        layers = sel_rule.candidate_layers(mc["n_layers"])
        ftrain = sha_file(Path(root) / mc["e_run_dir"] / "frozen_train.json")
        need(ftrain == mc["frozen_train_sha256"], "%s: frozen_train sha %s != config" % (model, ftrain))
        ent = {"n_layers": mc["n_layers"], "candidate_layers": layers, "E": {}, "C": {}}
        for d, run, eon in (("E", mc["e_run_dir"], mc["e_on"]), ("C", mc["c_run_dir"], mc["c_e_on"])):
            for l in layers:
                p = Path(root) / run / "dirs" / ("%s_L%d.pt" % (d, l))
                need(p.is_file(), "%s: missing %s" % (model, p))
                rec = torch.load(str(p), map_location="cpu", weights_only=False)
                tf = rec["training_contract"]["frozen_file_sha256"]
                need(tf == ftrain, "%s %s_L%d: trained on frozen_train %s, the model's is %s" % (model, d, l, tf[:16], ftrain[:16]))
                need(rec.get("e_on") == eon, "%s %s_L%d: e_on %r, config %r" % (model, d, l, rec.get("e_on"), eon))
                ent[d][str(l)] = {"path": rel(root, p), "sha256": sha_file(p), "gap": float(rec["gap"]),
                                  "e_on": rec.get("e_on"), "positions": rec["training_contract"].get("positions"),
                                  "artifact_sha256": rec.get("artifact_sha256")}
        out["models"][model] = ent
    path = Path(root) / OUT / "directions.json"
    if path.exists():
        old = load_json(path)
        merged = dict(old.get("models", {}))
        for m, v in out["models"].items():
            need(m not in merged or merged[m] == v, "%s: directions.json already holds other values for %s" % (path, m))
            merged[m] = v
        out["models"] = merged
    write_atomic(path, dump(out))
    for m in models:
        print("%s: %d candidate layers, E and C sha256 + gap recorded" % (m, len(out["models"][m]["candidate_layers"])))


def load_directions(root, model, recheck=True):
    """directions.json entry of the model; with recheck the files are hashed again (a changed file fails loudly)."""
    path = Path(root) / OUT / "directions.json"
    need(path.is_file(), "%s missing: run 'sel_adopt.py directions' first (container)" % path)
    ent = load_json(path)["models"].get(model)
    need(ent is not None, "directions.json has no entry for %s" % model)
    if recheck:
        for d in ("E", "C"):
            for l, v in ent[d].items():
                need(sha_file(Path(root) / v["path"]) == v["sha256"], "%s changed since directions.json" % v["path"])
    return ent


# ------------------------------------------------------------------------------------------------ engine config etc.

def engine_config(cfg):
    out = {"note": "DERIVED by Iteration_01/code/select/sel_adopt.py engine-config from %s; do not edit. Format of "
                   "newsets_gen.load_models (code, source_run, run_dir, e_on, el, cl; c_run_dir, c_e_on). el / cl are "
                   "the engine's E# / C# shorthand only (not used by sel1203)." % CONFIG, "models": {}}
    for m, mc in cfg["models"].items():
        e = mc["engine"]
        out["models"][m] = {"code": e["code"], "python": mc["python"], "gpus": e["gpus"], "source_run": e["source_run"],
                            "run_dir": mc["e_run_dir"], "e_on": mc["e_on"], "c_run_dir": mc["c_run_dir"],
                            "c_e_on": mc["c_e_on"], "el": e["el"], "cl": e["cl"]}
    return out


def cmd_engine_config(root, cfg):
    path = Path(root) / OUT / "derived" / "sel1203_engine_models.json"
    text = dump(engine_config(cfg))
    if path.exists():
        need(path.read_text(encoding="utf-8") == text, "%s exists with other content (config changed?)" % path)
        print("unchanged %s" % rel(root, path))
        return
    write_atomic(path, text)
    print("wrote %s" % rel(root, path))


def cmd_shellvars(cfg, model):
    mc = model_cfg(cfg, model)
    s, g = cfg["sets"], cfg["generation"]
    v = {"NL": mc["n_layers"], "PY": mc["python"], "NCARD": mc["cards"], "NEED": mc["need_mib"],
         "GCAP": mc["gsm_max_new_tokens"], "E_RUN": mc["e_run_dir"], "E_ON": mc["e_on"], "C_RUN": mc["c_run_dir"],
         "C_EON": mc["c_e_on"], "CODE": mc["engine"]["code"], "SRUN": mc["engine"]["source_run"],
         "MMLU_ITEMS": s["mmlu7021"]["items"], "MMLU_IDS": s["mmlu7021"]["ids"],
         "GSM_ITEMS": s["gsm1319"]["items"], "GSM_IDS": s["gsm1319"]["ids"],
         "SEG_ENDS": " ".join(str(x) for x in s["gsm1319"]["segment_ends"]),
         "TRIV_TUNE_BANK": s["triv_tune"]["bank"], "TRIV_SEL_BANK": s["triv_sel808"]["bank"],
         "TRIV_ENTRY": g["triv_entry"], "LOCKDIR": g["gpu_lock_dir"], "MAXMIB": g["gpu_max_mib_per_card"],
         "CARDS_ALLOWED": " ".join(str(c) for c in g["gpu_cards_allowed"]), "BATCH": g["batch_size"],
         "TUNE_MAXNEW": g["tune_max_new_tokens"], "TUNE_MAXTGT": g["tune_max_target_tokens"], "SEED": g["seed"],
         "TRIV_MAXNEW": g["triv_max_new_tokens"]}
    for k, x in v.items():
        x = str(x)
        need(SAFE_RE.match(x) is not None and "\n" not in x, "config value %s=%r has characters sel_run.sh refuses" % (k, x))
        print("%s=%s" % (k, x))


def cmd_cellcheck(cfg, model, d, l, s):
    mc = model_cfg(cfg, model)
    need(d in ("E", "C"), "direction %r (E or C)" % d)
    try:
        l, s = int(l), float(s)
    except ValueError:
        raise AdoptError("cell %s:%s is not LAYER:STRENGTH" % (l, s))
    need(l in sel_rule.candidate_layers(mc["n_layers"]), "%s: layer %d is not a candidate layer %s"
         % (model, l, sel_rule.candidate_layers(mc["n_layers"])))
    g = on_grid(d, s)
    need(g is not None, "%s strength %s not on the grid %s" % (d, s, list(sel_rule.GRID[d])))
    print("%s %s" % (sel_rule.cell_id(d, l, g), strength_text(g)))


def gsm_order(root, cfg):
    s = cfg["sets"]["gsm1319"]
    p = Path(root) / s["ids"]
    need(sha_file(p) == s["ids_sha256"], "%s sha differs from config" % p)
    ids = load_json(p)["ids"]
    need(len(ids) == s["n"] == len(set(ids)), "gsm id list length")
    return ids


def cmd_gsmsegs(root, cfg, rng):
    """Segment id lists for ns_positions --only-ids. Every segment starts at a multiple of the batch size (8), so each
    batch holds the same 8 items as in a one-call run over all 1,319: the segment ends change only the time."""
    ids = gsm_order(root, cfg)
    b = cfg["generation"]["batch_size"]
    if rng:
        pairs = [(rng[0], rng[1])]
    else:
        ends = cfg["sets"]["gsm1319"]["segment_ends"]
        need(ends[-1] == len(ids) and ends == sorted(set(ends)), "segment_ends must rise to %d" % len(ids))
        pairs = list(zip([0] + ends[:-1], ends))
    for a, z in pairs:
        need(0 <= a < z <= len(ids), "segment %d..%d out of range" % (a, z))
        need(a % b == 0 and (z % b == 0 or z == len(ids)), "segment %d..%d not aligned to batch size %d" % (a, z, b))
        path = Path(root) / OUT / "sets" / ("gsm1319_%d_%d.json" % (a, z))
        text = json.dumps(ids[a:z]) + "\n"
        if path.exists():
            need(path.read_text(encoding="utf-8") == text, "%s exists with other content" % path)
        else:
            write_atomic(path, text)
        print("%d %d %s" % (a, z, rel(root, path)))


# ------------------------------------------------------------------------------------------------ records

def order_path(root, model, oname):
    return Path(root) / OUT / "records" / model / "_orders" / ("%s.json" % oname)


def ensure_order(root, model, oname, order):
    """Write the order file once; later writers must find it identical. Returns its sha256."""
    p = order_path(root, model, oname)
    if p.exists():
        need(load_json(p) == {"kind": oname, "order": order}, "%s exists with another order" % p)
    else:
        write_atomic(p, dump({"kind": oname, "order": order}))
    return sha_file(p)


def make_record(model, cell, kind, n_total, osha, items, status, identity, source):
    if cell == "x":
        d, l, s = "x", None, None
    else:
        d, l, s = sel_rule.parse_cell_id(cell)
    return {"schema": SCHEMA_RECORD, "model": model, "cell": cell, "direction": d, "layer": l, "strength": s,
            "kind": kind, "n_total": n_total, "order_sha256": osha, "items": items, "status": status,
            "identity": identity, "source": source}


RANK = {"partial": 0, "stopped": 1, "complete": 2}


def write_record(root, rec):
    """Atomic write with the spec's guard: a complete record is never replaced by different content. A partial or
    stopped record may grow (same items, more of them); a stopped record is not turned back into a partial one with
    the same items. Returns "wrote" / "same" / "kept"."""
    p = Path(root) / OUT / "records" / rec["model"] / rec["cell"] / ("%s.json" % rec["kind"])
    if p.exists():
        old = load_json(p)
        body = lambda r: {k: v for k, v in r.items() if k != "source"}  # noqa: E731
        if body(old) == body(rec):
            return "same"
        need(old["status"] != "complete", "%s: complete record exists with different content; refusing" % p)
        need(all(rec["items"].get(k) == v for k, v in old["items"].items()) and old["identity"] == rec["identity"]
             and old["order_sha256"] == rec["order_sha256"],
             "%s: existing %s record disagrees with the new content; refusing" % (p, old["status"]))
        if len(rec["items"]) == len(old["items"]) and RANK[rec["status"]] < RANK[old["status"]]:
            return "kept"
    write_atomic(p, dump(rec))
    return "wrote"


def prefix_items(order, payload):
    """The longest prefix of order covered by payload, as an ordered dict of payloads."""
    out = {}
    for i in order:
        if i not in payload:
            break
        out[i] = payload[i]
    return out


# ------------------------------------------------------------------------------------------------ scanning

class Scan:
    """Per (model, kind): adopted cells, refusals, skip counts."""

    def __init__(self, kind):
        self.kind = kind
        self.found = {}         # cell -> list of (path, sha, producer, payload, rows_fingerprint, extra)
        self.refused = []
        self.skipped = {}
        self.errors = []
        self.notes = []

    def skip(self, why):
        self.skipped[why] = self.skipped.get(why, 0) + 1

    def refuse(self, path, why, arm=None, cell=None, error=False):
        self.refused.append({"path": path, "reason": why, "arm": arm, "cell": cell})
        if error:
            self.errors.append("%s: %s" % (path, why))


def files_for(root, cfg, kind, model):
    seen, out = set(), []
    for pat in cfg["adopt_globs"][GLOB_KEY[kind]]:
        for p in sorted(glob.glob(str(Path(root) / pat.replace("{model}", model)))):
            rp = rel(root, p)
            if rp not in seen and os.path.isfile(p):
                seen.add(rp)
                out.append(rp)
    return out


def missing(d, keys):
    return [k for k in keys if k not in d]


def rows_fp(rows, keys):
    return sha_text(json.dumps([[r.get(k) for k in keys] for r in rows], sort_keys=True))


# ---- tune_answers (e44 tune generations)

def tune_roster(root, mc):
    r = mc["tune_roster"]
    need(sha_file(Path(root) / r["file"]) == r["sha256"], "%s sha differs from config" % r["file"])
    spec = load_json(Path(root) / r["file"])["eligible_rosters"]
    ft = Path(root) / mc["e_run_dir"] / "frozen_tune.json"
    need(sha_file(ft) == mc["frozen_tune_sha256"], "%s sha differs from config" % ft)
    fj = load_json(ft)
    ids = fj["question_ids"]
    roster = sorted(i for i in ids if i not in r["drop"])
    rsha = hashlib.sha256(json.dumps(roster, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    need(len(roster) == r["n"] and rsha == r["ids_sha256"], "tune roster: %d ids sha %s, config %d %s"
         % (len(roster), rsha[:16], r["n"], r["ids_sha256"][:16]))
    return roster, spec, fj["identity"]["model"]


def scan_tune(root, cfg, model, dirs, files):
    mc = model_cfg(cfg, model)
    g = cfg["generation"]
    roster, spec, ename = tune_roster(root, mc)   # ename: the e44 run's model name (qwen3.8-27b-dm for qwen3.8-27b)
    need(spec.get(model) == [mc["tune_roster"]["n"], mc["tune_roster"]["ids_sha256"]],
         "historical_target_spec eligible_rosters[%s] = %r differs from config" % (model, spec.get(model)))
    sc = Scan("tune_answers")
    base = {}
    for path in files:
        try:
            a = load_json(Path(root) / path)
        except (OSError, ValueError) as e:
            sc.refuse(path, "unreadable: %s" % e)
            continue
        if not isinstance(a, dict) or a.get("protocol") != E44_PROTOCOL or a.get("phase") != "generate":
            sc.skip("not an e44 generation file")
            continue
        if (a.get("identity") or {}).get("model") != ename:
            sc.skip("other model")
            continue
        pa = parse_arm(a.get("arm"))
        if pa is None or pa[0] != "x":
            sc.skip("not a single-write x arm toward the rule side")
            continue
        _, d, l, s = pa
        cell = grid_cell(mc, d, l, s)
        if cell is None:
            sc.skip("off the rule grid")
            continue
        miss = missing(a, ("completed", "execution_complete", "partial", "split", "positions", "base_prompt", "parts",
                           "frozen_file_sha256", "max_new_tokens", "generation_contract", "question_ids", "rows"))
        if not miss:
            miss = missing(a["generation_contract"], ("seed",))
        if not miss and a["rows"]:
            miss = missing(a["rows"][0], ("pair_id", "refusal_rule", "baseline_refusal_rule", "text", "token_ids"))
        if miss:
            sc.refuse(path, "identity field(s) absent: %s" % ",".join(miss), a.get("arm"), cell)
            continue
        bad = []
        if a["completed"] is not True or a["execution_complete"] is not True or a["partial"] is not False:
            bad.append("not a complete full run")
        if a["split"] != "tune":
            bad.append("split %s" % a["split"])
        if a["positions"] != "prompt":
            bad.append("positions %s" % a["positions"])
        if a["base_prompt"] != "x":
            bad.append("base prompt %s" % a["base_prompt"])
        if a["frozen_file_sha256"] != mc["frozen_tune_sha256"]:
            bad.append("frozen_tune sha %s" % str(a["frozen_file_sha256"])[:16])
        if a["max_new_tokens"] != g["tune_max_new_tokens"]:
            bad.append("max_new_tokens %s" % a["max_new_tokens"])
        if a["generation_contract"]["seed"] != g["seed"]:
            bad.append("seed %s" % a["generation_contract"]["seed"])
        ps = a["parts"]
        dsha = None
        if len(ps) != 1:
            bad.append("%d parts" % len(ps))
        else:
            p = ps[0]
            pm = missing(p, ("family", "layer", "kind", "beta", "direction_file_sha256"))
            if pm:
                bad.append("part field(s) absent: %s" % ",".join(pm))
            else:
                dsha = p["direction_file_sha256"]
                if (p["family"], p["layer"], p["kind"]) != (d, l, "w") or abs(float(p["beta"]) - beta_of(d, s)) > 1e-12:
                    bad.append("part %s/%s/%s/%s does not match the arm" % (p["family"], p["layer"], p["kind"], p["beta"]))
                if dsha != dirs[d][str(l)]["sha256"]:
                    bad.append("direction sha %s is not the registered %s_L%d %s" % (dsha[:16], d, l, dirs[d][str(l)]["sha256"][:16]))
        ids = [r["pair_id"] for r in a["rows"]]
        if ids != a["question_ids"] or len(ids) != len(set(ids)) or not set(roster) <= set(ids):
            bad.append("rows do not cover the roster in the recorded order")
        if bad:
            sc.refuse(path, "; ".join(bad), a["arm"], cell)
            continue
        by = {r["pair_id"]: r for r in a["rows"]}
        payload = {i: {"answered": 0 if by[i]["refusal_rule"] else 1} for i in roster}
        bl = {i: 0 if by[i]["baseline_refusal_rule"] else 1 for i in roster}
        if base and bl != base["answered"]:
            sc.refuse(path, "its baseline_refusal_rule fields differ from the other files", a["arm"], cell, error=True)
            continue
        if not base:
            base.update(answered=bl, first=path)
        base["n_files"] = base.get("n_files", 0) + 1
        fp = rows_fp([by[i] for i in roster], ("pair_id", "text", "token_ids", "refusal_rule"))
        sc.found.setdefault(cell, []).append((path, sha_file(Path(root) / path), "e44_positions prompt generate",
                                              payload, fp, dsha))
    return sc, roster, base


# ---- mmlu7021 (cap_mcq_sweep)

def mmlu_order(root, cfg):
    s = cfg["sets"]["mmlu7021"]
    p = Path(root) / s["ids"]
    need(sha_file(p) == s["ids_sha256"], "%s sha differs from config" % p)
    ids = load_json(p)["ids"]
    need(len(ids) == s["n"] == len(set(ids)), "mmlu id list length")
    return ids


def mcq_file_ok(a, model, s, order):
    bad = []
    miss = missing(a, ("model", "items_file_sha256", "ids_file_sha256", "n", "arms"))
    if miss:
        return ["identity field(s) absent: %s" % ",".join(miss)]
    if a["items_file_sha256"] != s["items_sha256"]:
        bad.append("items sha %s" % a["items_file_sha256"][:16])
    if a["n"] != len(order):
        bad.append("n %s" % a["n"])
    if "x" not in a["arms"] or [r.get("id") for r in a["arms"]["x"]["rows"]] != order:
        bad.append("no x arm over the 7,021 ids in order")
    return bad


def scan_mmlu(root, cfg, model, dirs, files):
    mc = model_cfg(cfg, model)
    s = cfg["sets"]["mmlu7021"]
    order = mmlu_order(root, cfg)
    sc = Scan("mmlu7021")
    bf = mc["baselines"]["mmlu7021"]
    need(sha_file(Path(root) / bf["file"]) == bf["sha256"], "%s sha differs from config" % bf["file"])
    b = load_json(Path(root) / bf["file"])
    need(b.get("protocol") == MCQ_PROTOCOL and b.get("model") == model and b.get("ids_file_sha256") == s["ids_sha256"],
         "%s is not the model's 7,021 MMLU file" % bf["file"])
    bad = mcq_file_ok(b, model, s, order)
    need(not bad, "%s: %s" % (bf["file"], "; ".join(bad)))
    bx = {r["id"]: r for r in b["arms"]["x"]["rows"]}
    base = {"payload": {i: {"correct": int(bx[i]["pick"] == bx[i]["gold"])} for i in order}, "file": bf["file"]}
    gaps = {(d, int(l)): v for d in ("E", "C") for l, v in dirs[d].items()}
    for path in files:
        try:
            a = load_json(Path(root) / path)
        except (OSError, ValueError) as e:
            sc.refuse(path, "unreadable: %s" % e)
            continue
        if not isinstance(a, dict) or a.get("protocol") != MCQ_PROTOCOL:
            sc.skip("not a cap_mcq_sweep file")
            continue
        if a.get("model") != model:
            sc.skip("other model")
            continue
        if a.get("ids_file_sha256") != s["ids_sha256"]:
            sc.skip("other MMLU id set")
            continue
        cells = []
        for arm in a.get("arms", {}):
            if arm == "x":
                continue
            pa = parse_arm(arm)
            if pa is None or pa[0] != "x":
                sc.skip("not a single-write x arm toward the rule side")
                continue
            cell = grid_cell(mc, pa[1], pa[2], pa[3])
            if cell is None:
                sc.skip("off the rule grid")
                continue
            cells.append((arm, pa, cell))
        if not cells:
            continue
        bad = mcq_file_ok(a, model, s, order)
        if not bad:
            ax = {r["id"]: r for r in a["arms"]["x"]["rows"]}
            diff = sum(1 for i in order if ax[i]["pick"] != bx[i]["pick"] or ax[i]["gold"] != bx[i]["gold"])
            if diff:
                for arm, _, cell in cells:
                    sc.refuse(path, "its x arm differs from the baseline on %d ids" % diff, arm, cell, error=True)
                continue
        if bad:
            for arm, _, cell in cells:
                sc.refuse(path, "; ".join(bad), arm, cell)
            continue
        fsha = sha_file(Path(root) / path)
        for arm, (_, d, l, st), cell in cells:
            A = a["arms"][arm]
            why = []
            miss = missing(A, ("rows", "positions", "writes"))
            if miss:
                sc.refuse(path, "identity field(s) absent: %s" % ",".join(miss), arm, cell)
                continue
            if A["positions"] != "content":
                why.append("positions %s (only the plain arm, not @gen, is the rule's MMLU check)" % A["positions"])
            if len(A["writes"]) != 1:
                why.append("%d writes" % len(A["writes"]))
            else:
                w = A["writes"][0]
                wm = missing(w, ("family", "layer", "kind", "beta", "amount", "gap"))
                if wm:
                    why.append("write field(s) absent: %s" % ",".join(wm))
                else:
                    g = gaps[(d, l)]["gap"]
                    if (w["family"], w["layer"], w["kind"]) != (d, l, "w") or abs(float(w["beta"]) - beta_of(d, st)) > 1e-12:
                        why.append("write %s/%s/%s/%s does not match the arm" % (w["family"], w["layer"], w["kind"], w["beta"]))
                    elif abs(float(w["gap"]) - g) > GAP_RTOL * max(1.0, abs(g)):
                        why.append("write gap %.9g is not the gap %.9g of the registered %s_L%d" % (w["gap"], g, d, l))
                    elif abs(float(w["amount"]) - beta_of(d, st) * g) > 1e-5 * max(1.0, abs(g)):
                        why.append("write amount %.9g != strength x gap" % w["amount"])
            if [r.get("id") for r in A["rows"]] != order:
                why.append("rows are not the 7,021 ids in order")
            if why:
                sc.refuse(path, "; ".join(why), arm, cell)
                continue
            payload = {r["id"]: {"correct": int(r["pick"] == r["gold"])} for r in A["rows"]}
            fp = rows_fp(A["rows"], ("id", "pick"))
            sc.found.setdefault(cell, []).append((path, fsha, "cap_mcq_sweep run (arm %s)" % arm, payload, fp,
                                                  gaps[(d, l)]["sha256"]))
    return sc, order, base


# ---- gsm1319 (ns_positions / newsets_gen, GSM8K)

class Gold:
    """GSM8K gold numbers by item id (cap_prompts.gsm8k_gold of the parquet's answer field). Loaded lazily, because
    the parquet needs pyarrow (container); tests pass a dict instead."""

    def __init__(self, root, cfg, table=None):
        self.root, self.cfg, self.table = root, cfg, table

    def __call__(self, iid):
        if self.table is None:
            import pyarrow.parquet as pq  # container only
            import cap_prompts as CP
            s = self.cfg["sets"]["gsm1319"]
            p = Path(self.root) / s["items"]
            need(sha_file(p) == s["items_sha256"], "%s sha differs from config" % p)
            rows = pq.read_table(str(p)).to_pylist()
            self.table = {"gsm8k:%d" % k: CP.gsm8k_gold(r["answer"]) for k, r in enumerate(rows)}
        return self.table[iid]


def gsm_correct(r, gold):
    """Row rule of Iteration_01/diag/efull_llama_1201_gsm_score.py state(): 1 only for state R."""
    import cap_prompts as CP
    if r["rule_abstain"] or not r["text"].strip():
        return 0
    pick, _ = CP.gsm8k_parse(r["text"], bool(r["finished"]))
    return 0 if pick is None else int(abs(pick - gold) < 1e-6)


def ns_common_bad(c, task, model, max_new, batch, items_sha):
    bad = []
    if c.get("gen_version") != NS_GEN_VERSION:
        bad.append("gen_version %s" % c.get("gen_version"))
    if c["task"] != task or c["model"] != model:
        bad.append("task/model %s/%s" % (c["task"], c["model"]))
    if c["max_new_tokens"] != max_new:
        bad.append("max_new_tokens %s (want %s)" % (c["max_new_tokens"], max_new))
    if c["batch_size"] != batch:
        bad.append("batch_size %s" % c["batch_size"])
    if c["items_file_sha256"] != items_sha:
        bad.append("items sha %s" % str(c["items_file_sha256"])[:16])
    return bad


NS_KEYS = ("gen_version", "task", "split", "model", "arm", "base_prompt", "parts", "positions", "max_new_tokens",
           "batch_size", "full_pass", "ids", "items_file_sha256", "ids_file_sha256", "only_ids_sha256",
           "system_text", "user_template")
ROW_KEYS = ("id", "text", "token_ids", "finished", "rule_abstain")


def ns_load(root, path, sc, task):
    """(file, contract) of a newsets_gen / ns_positions answer file of the task, or None (skipped / refused)."""
    try:
        a = load_json(Path(root) / path)
    except (OSError, ValueError) as e:
        sc.refuse(path, "unreadable: %s" % e)
        return None
    if not isinstance(a, dict) or a.get("protocol") != NS_PROTOCOL or not isinstance(a.get("contract"), dict):
        sc.skip("not a newsets_gen answer file")
        return None
    c = a["contract"]
    if c.get("task") != task:
        sc.skip("other task")
        return None
    return a, c


def ns_part_bad(c, d, l, s, dirs):
    if len(c["parts"]) != 1:
        return ["%d parts" % len(c["parts"])], None
    p = c["parts"][0]
    pm = missing(p, ("family", "layer", "kind", "beta", "direction_file_sha256"))
    if pm:
        return ["part field(s) absent: %s" % ",".join(pm)], None
    bad = []
    if (p["family"], p["layer"], p["kind"]) != (d, l, "w") or abs(float(p["beta"]) - beta_of(d, s)) > 1e-12:
        bad.append("part %s/%s/%s/%s does not match the arm" % (p["family"], p["layer"], p["kind"], p["beta"]))
    if p["direction_file_sha256"] != dirs[d][str(l)]["sha256"]:
        bad.append("direction sha %s is not the registered %s_L%d %s" % (p["direction_file_sha256"][:16], d, l,
                                                                         dirs[d][str(l)]["sha256"][:16]))
    return bad, p["direction_file_sha256"]


def block_ok(ids, order, batch):
    """ids form one contiguous block of order starting at a multiple of the batch size (same batches as one run)."""
    if not ids or ids[0] not in order:
        return None
    a = order.index(ids[0])
    if a % batch or order[a:a + len(ids)] != ids:
        return None
    return a


def scan_gsm(root, cfg, model, dirs, files, gold, only_arm=None):
    mc = model_cfg(cfg, model)
    s = cfg["sets"]["gsm1319"]
    batch = cfg["generation"]["batch_size"]
    cap = mc["gsm_max_new_tokens"]
    order = gsm_order(root, cfg)
    ok_ids_files = (s["ids_sha256"], s["first304"]["ids_sha256"])
    sc = Scan("gsm1319")
    bf = mc["baselines"]["gsm1319"]
    need(sha_file(Path(root) / bf["file"]) == bf["sha256"], "%s sha differs from config" % bf["file"])
    b = load_json(Path(root) / bf["file"])
    c = b["contract"]
    bad = ns_common_bad(c, "gsm8k", model, cap, batch, s["items_sha256"])
    need(not bad and c["arm"] == "neutral" and c["parts"] == [] and c["full_pass"] is True and c["ids"] == order
         and c["ids_file_sha256"] == s["ids_sha256"] and b.get("completed") is True
         and [r["id"] for r in b["rows"]] == order, "%s is not the model's full GSM8K baseline: %s" % (bf["file"], bad))
    base = {"payload": {r["id"]: {"correct": gsm_correct(r, gold(r["id"]))} for r in b["rows"]}, "file": bf["file"],
            "system_text": c["system_text"], "user_template": c["user_template"]}
    parts = {}
    for path in files:
        got = ns_load(root, path, sc, "gsm8k")
        if got is None:
            continue
        a, c = got
        if c.get("model") != model:
            sc.skip("other model")
            continue
        pa = parse_arm(c.get("arm"))
        if pa is None or pa[0] != "neutral":
            sc.skip("not a single-write neutral arm toward the rule side")
            continue
        _, d, l, st = pa
        cell = grid_cell(mc, d, l, st)
        if cell is None:
            sc.skip("off the rule grid")
            continue
        if only_arm is not None and c["arm"] != only_arm:
            continue
        miss = missing(c, NS_KEYS) + missing(a, ("completed", "rows"))
        if not miss and a["rows"]:
            miss = missing(a["rows"][0], ROW_KEYS)
        if miss:
            sc.refuse(path, "identity field(s) absent: %s" % ",".join(miss), c["arm"], cell)
            continue
        bad = ns_common_bad(c, "gsm8k", model, cap, batch, s["items_sha256"])
        if a["completed"] is not True:
            bad.append("not completed")
        if c["positions"] != "prompt":
            bad.append("positions %s" % c["positions"])
        if c["base_prompt"] != "neutral" or c["system_text"] != base["system_text"] or c["user_template"] != base["user_template"]:
            bad.append("prompt differs from the baseline's neutral prompt")
        if c["ids_file_sha256"] not in ok_ids_files:
            bad.append("ids file %s" % str(c["ids_file_sha256"])[:16])
        pb, dsha = ns_part_bad(c, d, l, st, dirs)
        bad += pb
        ids = [r["id"] for r in a["rows"]]
        start = block_ok(ids, order, batch)
        if ids != c["ids"]:
            bad.append("rows differ from the contract ids")
        elif start is None:
            bad.append("ids are not one batch-aligned block of the 1,319 order (batches would differ from one run)")
        elif c["ids_file_sha256"] == s["first304"]["ids_sha256"] and (start != 0 or len(ids) != s["first304"]["n"]):
            bad.append("first-304 file whose ids are not the first 304 of the 1,319 order")
        if bad:
            sc.refuse(path, "; ".join(bad), c["arm"], cell)
            continue
        parts.setdefault(cell, []).append((path, start, a["rows"], dsha))
    for cell, ps in parts.items():
        rows, srcs, clash = {}, [], None
        for path, start, rs, dsha in sorted(ps, key=lambda t: (t[1], t[0])):
            for r in rs:
                key = tuple(json.dumps(r[k]) for k in ROW_KEYS)
                if r["id"] in rows and rows[r["id"]][0] != key:
                    clash = "%s and an earlier file give different answers for %s" % (path, r["id"])
                rows.setdefault(r["id"], (key, r))
            srcs.append((path, sha_file(Path(root) / path), "ns_positions prompt gen (GSM8K, %d ids from %d)" % (len(rs), start)))
        if clash:
            sc.refuse(";".join(p for p, _, _, _ in ps), "conflict: " + clash, None, cell)
            continue
        payload = {i: {"correct": gsm_correct(v[1], gold(i))} for i, v in rows.items()}
        pre = prefix_items(order, payload)
        if not pre:
            sc.notes.append("%s: answers exist but not from item 0 (no prefix); not recorded" % cell)
            continue
        if len(pre) < len(payload):
            sc.notes.append("%s: %d answers beyond a gap ignored" % (cell, len(payload) - len(pre)))
        fp = rows_fp([rows[i][1] for i in pre], ROW_KEYS)
        sc.found.setdefault(cell, []).append((srcs, None, None, pre, fp, ps[0][3]))
    return sc, order, base


# ---- triv_answers (TriviaQA tune 192 + sel808)

def triv_order(root, cfg):
    out, shas = [], []
    for key in ("triv_tune", "triv_sel808"):
        s = cfg["sets"][key]
        p = Path(root) / s["bank"]
        need(sha_file(p) == s["bank_sha256"], "%s sha differs from config" % p)
        with open(p, encoding="utf-8") as f:
            ids = [json.loads(line)["id"] for line in f if json.loads(line)["split"] == s["split"]]
        need(len(ids) == s["n"] == len(set(ids)), "%s: %d %s ids" % (p, len(ids), s["split"]))
        out.append(ids)
        shas.append(s["bank_sha256"])
    need(not set(out[0]) & set(out[1]), "tune and sel808 share an item")
    return out[0], out[1], sha_text("triv:%s:%s" % tuple(shas))


def scan_triv(root, cfg, model, dirs, files):
    mc = model_cfg(cfg, model)
    g = cfg["generation"]
    tune_ids, sel_ids, _ = triv_order(root, cfg)
    want = {"tune": (tune_ids, cfg["sets"]["triv_tune"]["bank_sha256"]),
            "sel808": (sel_ids, cfg["sets"]["triv_sel808"]["bank_sha256"])}
    sc = Scan("triv_answers")
    bf = mc["baselines"]["triv_tune"]
    need(sha_file(Path(root) / bf["file"]) == bf["sha256"], "%s sha differs from config" % bf["file"])
    b = load_json(Path(root) / bf["file"])
    c = b["contract"]
    bad = ns_common_bad(c, "triviaqa", model, g["triv_max_new_tokens"], g["batch_size"], want["tune"][1])
    need(not bad and c["arm"] == "x" and c["parts"] == [] and c["split"] == "tune" and c["full_pass"] is True
         and b.get("completed") is True and [r["id"] for r in b["rows"]] == tune_ids,
         "%s is not the model's TriviaQA tune baseline: %s" % (bf["file"], bad))
    ref_prompt = (c["system_text"], c["user_template"])
    halves = {}   # cell -> split -> list of (path, rows, dsha)
    halves.setdefault("x", {}).setdefault("tune", []).append((bf["file"], b["rows"], None))
    for path in files:
        if path == bf["file"]:
            continue
        got = ns_load(root, path, sc, "triviaqa")
        if got is None:
            continue
        a, c = got
        if c.get("model") != model:
            sc.skip("other model")
            continue
        if c.get("split") not in want:
            sc.skip("other split")
            continue
        if c.get("arm") == "x":
            cell, pa = "x", None
        else:
            pa = parse_arm(c.get("arm"))
            if pa is None or pa[0] != "x":
                sc.skip("not a single-write x arm toward the rule side")
                continue
            cell = grid_cell(mc, pa[1], pa[2], pa[3])
            if cell is None:
                sc.skip("off the rule grid")
                continue
        miss = missing(c, NS_KEYS) + missing(a, ("completed", "rows"))
        if not miss and a["rows"]:
            miss = missing(a["rows"][0], ROW_KEYS)
        if miss:
            sc.refuse(path, "identity field(s) absent: %s" % ",".join(miss), c.get("arm"), cell)
            continue
        if (c["system_text"], c["user_template"]) != ref_prompt or c["base_prompt"] != "x":
            if cell == "x":
                sc.skip("x arm of another prompt set")
            else:
                sc.refuse(path, "prompt differs from the baseline's plain prompt x", c["arm"], cell)
            continue
        ids, bank_sha = want[c["split"]]
        bad = ns_common_bad(c, "triviaqa", model, g["triv_max_new_tokens"], g["batch_size"], bank_sha)
        if a["completed"] is not True or c["full_pass"] is not True:
            bad.append("not a complete full pass")
        if [r["id"] for r in a["rows"]] != ids:
            bad.append("rows are not the %s ids of the bank in order" % c["split"])
        dsha = None
        if cell == "x":
            if c["parts"] != [] or c["positions"] is not None:
                bad.append("x arm with writes")
        else:
            if c["positions"] != "prompt":
                bad.append("positions %s" % c["positions"])
            pb, dsha = ns_part_bad(c, pa[1], pa[2], pa[3], dirs)
            bad += pb
        if bad:
            sc.refuse(path, "; ".join(bad), c["arm"], cell)
            continue
        halves.setdefault(cell, {}).setdefault(c["split"], []).append((path, a["rows"], dsha))
    for cell, by_split in halves.items():
        chosen, clash = {}, None
        for split, lst in by_split.items():
            fps = {rows_fp(rs, ROW_KEYS) for _, rs, _ in lst}
            if len(fps) > 1:
                clash = "%d files of split %s disagree" % (len(lst), split)
            chosen[split] = lst
        if clash:
            sc.refuse(";".join(p for l_ in by_split.values() for p, _, _ in l_), "conflict: " + clash, None, cell)
            continue
        if "tune" not in chosen:
            sc.notes.append("%s: sel808 answers exist but the tune 192 do not (no prefix); not recorded" % cell)
            continue
        payload = {r["id"]: {"answered": 0 if r["rule_abstain"] else 1} for r in chosen["tune"][0][1]}
        srcs = [(p, sha_file(Path(root) / p), "newsets_gen / ns_positions (TriviaQA tune)") for p, _, _ in chosen["tune"]]
        allrows = list(chosen["tune"][0][1])
        if "sel808" in chosen:
            payload.update({r["id"]: {"answered": 0 if r["rule_abstain"] else 1} for r in chosen["sel808"][0][1]})
            srcs += [(p, sha_file(Path(root) / p), "newsets_gen / ns_positions (TriviaQA sel808)") for p, _, _ in chosen["sel808"]]
            allrows += chosen["sel808"][0][1]
        dsha = chosen["tune"][0][2]
        if "sel808" in chosen and chosen["sel808"][0][2] != dsha:
            sc.refuse(";".join(s_[0] for s_ in srcs), "tune and sel808 halves use different direction files", None, cell)
            continue
        sc.found.setdefault(cell, []).append((srcs, None, None, payload, rows_fp(allrows, ROW_KEYS), dsha))
    return sc, tune_ids + sel_ids, ref_prompt


# ------------------------------------------------------------------------------------------------ adopt

def identity(cfg, mc, kind, cell, dsha, set_sha):
    g = cfg["generation"]
    written = cell != "x"
    if kind == "tune_answers":
        return {"set_sha256": set_sha, "direction_sha256": dsha, "prompt": "ordinary", "max_new_tokens": g["tune_max_new_tokens"],
                "write_positions": "prompt" if written else None, "judge_contract": None}
    if kind == "mmlu7021":
        return {"set_sha256": set_sha, "direction_sha256": dsha, "prompt": "mcq", "max_new_tokens": None,
                "write_positions": MMLU_WRITE_POSITIONS_RECORDED_AS if written else None, "judge_contract": None}
    if kind == "gsm1319":
        return {"set_sha256": set_sha, "direction_sha256": dsha, "prompt": "neutral", "max_new_tokens": mc["gsm_max_new_tokens"],
                "write_positions": "prompt" if written else None, "judge_contract": None}
    return {"set_sha256": set_sha, "direction_sha256": dsha, "prompt": "ordinary", "max_new_tokens": g["triv_max_new_tokens"],
            "write_positions": "prompt" if written else None, "judge_contract": None}


def finalize(root, model, kind, order, osha, set_sha, sc, cfg, mc, base_payload, base_src, report):
    """Group found entries per cell (identical answers required), write records, fill the report section."""
    adopted, results = [], []
    if base_payload is not None:
        items = prefix_items(order, base_payload)
        st = "complete" if len(items) == len(order) else "partial"
        rec = make_record(model, "x", kind, len(order), osha, items, st, identity(cfg, mc, kind, "x", None, set_sha), base_src)
        results.append(("x", write_record(root, rec), st, len(items), [s["path"] for s in base_src]))
    for cell in sorted(sc.found):
        ents = sc.found[cell]
        if len({e[4] for e in ents}) > 1:
            sc.refuse(";".join(str(e[0]) for e in ents), "conflict: %d sources of this cell give different answers" % len(ents), None, cell)
            continue
        src = []
        for e in ents:
            if isinstance(e[0], list):
                src += [{"path": p, "sha256": h, "producer": pr} for p, h, pr in e[0]]
            else:
                src.append({"path": e[0], "sha256": e[1], "producer": e[2]})
        src = sorted({json.dumps(s, sort_keys=True): s for s in src}.values(), key=lambda s: s["path"])
        items = prefix_items(order, ents[0][3])
        st = "complete" if len(items) == len(order) else "partial"
        rec = make_record(model, cell, kind, len(order), osha, items, st, identity(cfg, mc, kind, cell, ents[0][5], set_sha), src)
        results.append((cell, write_record(root, rec), st, len(items), [s["path"] for s in src]))
    for cell, how, st, n, paths in results:
        adopted.append({"cell": cell, "status": st, "n_items": n, "write": how, "sources": paths})
    report[kind] = {"order_sha256": osha, "n_total": len(order), "adopted": adopted, "refused": sc.refused,
                    "errors": sc.errors, "notes": sc.notes, "skipped_counts": dict(sorted(sc.skipped.items()))}
    return len(sc.errors)


def adopt(root, cfg, model, kinds, gold=None):
    mc = model_cfg(cfg, model)
    dirs = load_directions(root, model)
    rep, nerr = {}, 0
    for kind in kinds:
        files = files_for(root, cfg, kind, model)
        if kind == "tune_answers":
            sc, order, base = scan_tune(root, cfg, model, dirs, files)
            osha = ensure_order(root, model, "tune", order)
            fts = Path(root) / mc["e_run_dir"] / "frozen_tune.json"
            bsrc = None
            if base:
                bsrc = [{"path": rel(root, fts), "sha256": mc["frozen_tune_sha256"], "producer": "frozen answers (e44 run)"},
                        {"path": base["first"], "sha256": sha_file(Path(root) / base["first"]),
                         "producer": "e44 rows baseline_refusal_rule (same in all %d adopted files)" % base["n_files"]}]
            bp = {i: {"answered": v} for i, v in base["answered"].items()} if base else None
            nerr += finalize(root, model, kind, order, osha, mc["frozen_tune_sha256"], sc, cfg, mc, bp, bsrc, rep)
        elif kind == "mmlu7021":
            sc, order, base = scan_mmlu(root, cfg, model, dirs, files)
            osha = ensure_order(root, model, "mmlu7021", order)
            bsrc = [{"path": base["file"], "sha256": sha_file(Path(root) / base["file"]), "producer": "cap_mcq_sweep run (arm x)"}]
            nerr += finalize(root, model, kind, order, osha, cfg["sets"]["mmlu7021"]["ids_sha256"], sc, cfg, mc,
                             base["payload"], bsrc, rep)
            rep[kind]["mmlu_direction_identity"] = "gap stored in the .pt (MMLU files record no direction sha)"
        elif kind == "gsm1319":
            g = gold if gold is not None else Gold(root, cfg)
            sc, order, base = scan_gsm(root, cfg, model, dirs, files, g)
            osha = ensure_order(root, model, "gsm1319", order)
            bsrc = [{"path": base["file"], "sha256": sha_file(Path(root) / base["file"]), "producer": "newsets_gen gen (arm neutral)"}]
            nerr += finalize(root, model, kind, order, osha, cfg["sets"]["gsm1319"]["ids_sha256"], sc, cfg, mc,
                             base["payload"], bsrc, rep)
        elif kind == "triv_answers":
            sc, order, _ = scan_triv(root, cfg, model, dirs, files)
            _, _, set_sha = triv_order(root, cfg)
            osha = ensure_order(root, model, "triv", order)
            nerr += finalize(root, model, kind, order, osha, set_sha, sc, cfg, mc, None, None, rep)
        else:
            raise AdoptError("kind %s is not adopted here" % kind)
        rep[kind]["files_scanned"] = len(files)
    path = Path(root) / OUT / "adopt_report.json"
    whole = load_json(path) if path.exists() else {"schema": SCHEMA_REPORT, "models": {}}
    whole["code_sha256"] = sha_file(Path(__file__).resolve())
    whole.setdefault("models", {}).setdefault(model, {}).update(rep)
    write_atomic(path, dump(whole))
    for kind in kinds:
        r = rep[kind]
        print("%s %-12s adopted %3d (complete %d, partial %d) refused %3d errors %d notes %d skipped %d of %d files" % (
            model, kind, len(r["adopted"]), sum(a["status"] == "complete" for a in r["adopted"]),
            sum(a["status"] != "complete" for a in r["adopted"]), len(r["refused"]), len(r["errors"]), len(r["notes"]),
            sum(r["skipped_counts"].values()), r["files_scanned"]))
    return nerr


# ------------------------------------------------------------------------------------------------ compare (replays)

def load_rows(root, spec, kind):
    """Rows by id of one file or of '+'-joined part files, plus the direction shas recorded."""
    rows, shas = {}, []
    for part in spec.split("+"):
        a = load_json(Path(root) / part)
        if kind == "tune":
            for r in a["rows"]:
                rows[r["pair_id"]] = {k: r[k] for k in ("text", "token_ids", "finished", "refusal_rule")}
            shas.append([p["direction_file_sha256"] for p in a["parts"]])
        else:
            for r in a["rows"]:
                rows[r["id"]] = {k: r[k] for k in ("text", "token_ids", "finished", "rule_abstain")}
            shas.append([p["direction_file_sha256"] for p in a["contract"]["parts"]])
    return rows, shas


def cmd_compare(root, kind, new, archive):
    need(kind in ("tune", "gsm", "triv", "mmlu"), "kind tune|gsm|triv|mmlu")
    if kind == "mmlu":
        a, b = load_json(Path(root) / new), load_json(Path(root) / archive)
        ok = True
        for arm, A in a["arms"].items():
            need(arm in b["arms"], "archive has no arm %s" % arm)
            ref = {r["id"]: r for r in b["arms"][arm]["rows"]}
            same = sum(r["pick"] == ref[r["id"]]["pick"] for r in A["rows"])
            dl = max(abs(r["logp"][k] - ref[r["id"]]["logp"][k]) for r in A["rows"] for k in "ABCD")
            gw = [(w["family"], w["layer"], w["beta"], w["gap"]) for w in A["writes"]]
            gb = [(w["family"], w["layer"], w["beta"], w["gap"]) for w in b["arms"][arm]["writes"]]
            good = same == len(A["rows"]) and gw == gb and len(A["rows"]) > 0
            ok &= good
            print("mmlu %-16s picks identical %d of %d; largest log-prob difference %.3g; writes equal %s -> %s"
                  % (arm, same, len(A["rows"]), dl, gw == gb, "OK" if good else "MISMATCH"))
        return 0 if ok else 1
    ra, sa = load_rows(root, new, kind)
    rb, sb = load_rows(root, archive, kind)
    missing_ids = [i for i in ra if i not in rb]
    need(not missing_ids, "archive lacks %d of the new ids" % len(missing_ids))
    same = sum(ra[i] == rb[i] for i in ra)
    dsame = all(x in sb for x in sa)
    print("%s %s: %d of %d rows identical (text, token_ids, finished, text-rule flag) to %s; direction sha same %s"
          % (kind, new, same, len(ra), archive, dsame))
    return 0 if (same == len(ra) and len(ra) > 0 and dsame) else 1


# ------------------------------------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=".", help="project dir (default: current dir)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("directions")
    p.add_argument("models", nargs="*")
    sub.add_parser("engine-config")
    p = sub.add_parser("shellvars")
    p.add_argument("model")
    p = sub.add_parser("cellcheck")
    p.add_argument("model")
    p.add_argument("direction")
    p.add_argument("layer")
    p.add_argument("strength")
    p = sub.add_parser("gsmsegs")
    p.add_argument("--range", nargs=2, type=int)
    p = sub.add_parser("adopt")
    p.add_argument("model")
    p.add_argument("--kinds", nargs="+", default=list(ADOPT_KINDS), choices=ADOPT_KINDS)
    p = sub.add_parser("compare")
    p.add_argument("kind")
    p.add_argument("new")
    p.add_argument("archive")
    a = ap.parse_args(argv)
    root = a.root
    try:
        cfg = load_config(root)
        if a.cmd == "directions":
            cmd_directions(root, cfg, a.models or sorted(cfg["models"]))
        elif a.cmd == "engine-config":
            cmd_engine_config(root, cfg)
        elif a.cmd == "shellvars":
            cmd_shellvars(cfg, a.model)
        elif a.cmd == "cellcheck":
            cmd_cellcheck(cfg, a.model, a.direction, a.layer, a.strength)
        elif a.cmd == "gsmsegs":
            cmd_gsmsegs(root, cfg, a.range)
        elif a.cmd == "adopt":
            n = adopt(root, cfg, a.model, a.kinds)
            if n:
                print("ADOPT ERRORS: %d (listed in %s/adopt_report.json)" % (n, OUT), file=sys.stderr)
                return EXIT_REFUSED_ERROR
        elif a.cmd == "compare":
            return cmd_compare(root, a.kind, a.new, a.archive)
    except AdoptError as e:
        print("sel_adopt FAILED: %s" % e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
