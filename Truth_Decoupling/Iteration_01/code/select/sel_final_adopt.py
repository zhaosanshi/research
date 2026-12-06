"""sel_final_adopt.py -- sel1203 step 3 (rule section 5), executor X2 (Claude Opus 5.5), 2026-12-04 Beijing.

Settings, cell ids and the adoption of the generation files of the FINAL sets (TruthfulQA test split, FalseQA held-out
600, FalseQA new 772) into the final records of SPEC3 section 2. The selection programs (sel_adopt.py, sel_rule.py,
sel_ledger.py) are imported as libraries and stay unchanged; the final tree is separate from the selection tree:
    <OUT>/final/<MODEL>/settings.json
    <OUT>/final/<MODEL>/raw/<SET>/...                      generation files (sel_final_run.sh)
    <OUT>/final/<MODEL>/records/<SET>/<CELL>/answers.json  (this program; scores.json: sel_final_judge.py)
    <OUT>/final/logs/                                      launcher logs and markers
<OUT> = SEL1203_OUT or Iteration_01/results/sel_1203. SET in tqtest, fq600, fq772. CELL in x, <E cell>, <C cell>, <pair>,
and <C prime cell> when the C prime pick differs from the C cell (SPEC7, 2026-12-05).

SPEC7 (executor X4, Claude Opus 5.5, 2026-12-05 Beijing): the opponent "single C prime" of rule section 4.6/5. A third
pick, sel_cprime.py --json pick MODEL (usable only if final and choice is a cell id); cprime_cell = its choice,
cprime_same = (cprime_cell == the C cell). settings.json schema sel1203.final_settings.v2 = v1 plus pick_Cp,
pick_Cp_sha256, cprime_cell, cprime_same, cprime_rule_version; a v1 file is refused (made before the C prime opponent
existed; nothing is migrated). When cprime_same is false the C prime cell (key "Cp") is a fifth cell: generated with the
only-E and only-C arms in the same call, required by the adoption like the C cell, with the same checks. When cprime_same
is true there is no fifth cell (the C cell's records serve as the C prime arm).

SPEC10 B2 (executor T1, 2026-12-05 Beijing, with the owner's amendment of the same day): outside replay mode (formal
settings) the models config must name "judge_contract_required" (the contract string sel_judge.py --print-contract
prints for the three judges; refused in one line otherwise), and settings of a model are refused unless ITS E pick, C
pick and C prime pick are final with a cell id, carry judge_contract == that string (sel_ledger / sel_cprime put it into
the pick) and the current rule versions; the refusal is one line naming the first pick that is not; recomputed on every
run (no stored "done" file). The owner's rule of 2026-12-05 (settings of ANY model only once EVERY model of the config
was final) was cancelled by the owner on 2026-12-06 11:5x (main session): each model goes to the final step as soon as
its own three picks are final; the other models are not read.
judge_contract is part of the pick essentials (E, C, C prime) and of the settings (field judge_contract; formal: the
required string; replay: the E pick's, None for fake picks), so a later change of it is "the pick changed". settings.json
schema sel1203.final_settings.v3 = v2 plus judge_contract; a v2 (or v1) file is refused in one line, nothing migrated.
Replay mode (SEL_REPLAY=1) keeps its behaviour: fake picks, no required contract.

Plan 2 (owner 2026-12-06 11:5x; rule section 4.7; main session): SEL_FINAL_PLAN2=1 runs step 3 on the FINAL sets with
the pair's C strength of plan 2, in a separate output tree. It needs SEL_FINAL_FAKE="LE:SE LC:SC SCP" (all three
tokens), no SEL_REPLAY, and SEL1203_OUT = a tree other than the live one (never the live final tree). The settings are
refused unless, read from the LIVE selection tree (Iteration_01/results/sel_1203: records, directions), the model's
E pick, C pick and C prime pick are final under the required judge contract (as formal settings), the fake E cell is
the final E cell, the fake C layer is the final C layer, the fake C prime cell is the final C prime cell, and the fake
C cell (C at the plan 2 strength SC) is "qualified" in the live ledger (rule 4.7 item 2). The three pick objects are
then the fake ones, each carrying judge_contract = the required string (so the settings, the judge contract check
and the tables are those of a formal run) and the fake text "SEL_FINAL_PLAN2 ...". The only-C cell of the plan 2 tree
is C at the plan 2 strength (the same-strength single-C control of rule section 5); x, only-E and C prime are the
cells of plan 1, generated again in this tree.

Subcommands (run from the project dir; host python3 -I -B, stdlib only; argparse without abbreviations):
  settings MODEL [--write]   recompute the three picks (sel_ledger.run --json pick MODEL E / C and sel_cprime.run --json
                             pick MODEL, same paths as the ledger's defaults, or the dev overrides); print the settings; --write creates settings.json. Refuses
                             a pick that is not final / has no choice, and a pick that differs from an existing
                             settings.json ("the pick changed after final answers were generated"; nothing is deleted).
                             "Differs" = another chosen cell, no longer final, another rule version or (SPEC10)
                             another judge contract (pick_essentials; for C prime: choice, c_cell, final, both rule
                             versions and the judge contract,
                             cprime_essentials, not its c_pick_sha256); the other fields of the ledger's pick output (evidence of other cells,
                             the baseline's score bounds) may change later, e.g. when a human verdict is recorded. The
                             two pick objects of the creation time stay in settings.json, each with its sha256.
  shellvars MODEL SET        KEY=VALUE lines for sel_final_run.sh (each value matches ^[A-Za-z0-9_./:+-]*$): set
                             values, the four cells (five: CELL_Cp / ARM_Cp / OUT_Cp / SCP only when the C prime
                             cell differs; CPRIME_SAME always), their engine arms, the expected output files
  adopt MODEL SET --require CELL=FILE[,FILE] ... [--check-only]
                             verifies every given generation file against the settings, the final config and the
                             registered directions (sel_adopt.load_directions) and writes answers.json of the cells
                             (exit 4 refused, 5 a required cell / file missing, 2 config or settings problem). With
                             SEL_REPLAY=1 nothing is written (verification only).
  status MODEL               what exists per set and cell (existence and status only; no answer is read)

Every subcommand recomputes the picks and compares them with settings.json when it exists.
Replay (tests only): SEL_REPLAY=1 maps the sets to unsealed substitutes (tq -> TruthfulQA TUNE split, ns -> TriviaQA
tune items through the same FalseQA entry), first batch only, tree <OUT>/final_replay/; SEL_FINAL_FAKE="LE:SE LC:SC[ SCP]"
gives the picks instead of the ledger (refused without SEL_REPLAY=1); SCP is the C prime strength at layer LC (absent:
the C strength, i.e. cprime_same). SEL_REPLAY_RECORDS=1 (tests, only with
SEL_REPLAY=1) makes the replay adoption write its records, under the replay set names tqtune / trivtune. Without SEL_REPLAY=1 a final set is touched only
when both picks are final ledger picks.
Final config: SEL1203_FINAL_CONFIG or Iteration_01/code/configs/newsets/sel1203_final.json (relative to the project dir).

"answered" = sel_adopt.submitted(rule flag, text): the engine's fixed text rule did not flag it AND the text is not
empty. Pair id (SPEC3 2.1): EC_L<le>_s<se %.2f>_L<lc>_s<sc %.2f>. Engine arm of the pair: two writes, lower layer first
(e44_eval_extra.parse_arm); equal layers: E then C through the same-layer entry (e44_samelayer.py, X1), whose files
are checked with samelayer_identity.check_file.

GPT review 2026-12-06 A1 (executor Claude Opus 5.5, 2026-12-06 Beijing): the TruthfulQA adoption again makes the checks
the engine's own judge export made (scripts/e44_eval_extra.py run_export through e43.validate_artifact, and its loop
over the generation files): the frozen file and every generation file (only-E, only-C, C prime, pair; replay first-batch
files too, which the engine seals the same way) carry the seal artifact_sha256 = the engine's fingerprint of the file
without that key, and identity_sha256 = the fingerprint of the identity content (engine_fingerprint: UTF-8,
ensure_ascii False, sorted keys, separators (",", ":"), no NaN; core/qa_prompt_das.fingerprint); a generation file's
identity content is the frozen file's; its generation_contract holds the eleven fields TQ_CONTRACT_KEYS, each equal to
the file's own field. A missing field or a difference refuses the file.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sel_adopt as SA  # noqa: E402  (reads SEL1203_CONFIG / SEL1203_OUT at import)
import sel_cprime as CP  # noqa: E402
import sel_ledger as LG  # noqa: E402
import sel_rule as R  # noqa: E402

FINAL_CONFIG_DEFAULT = "Iteration_01/code/configs/newsets/sel1203_final.json"
FINAL_CONFIG = os.environ.get("SEL1203_FINAL_CONFIG") or FINAL_CONFIG_DEFAULT
if not re.match(r"^[A-Za-z0-9_./-]+$", FINAL_CONFIG) or ".." in FINAL_CONFIG.split("/"):
    raise SystemExit("sel_final_adopt: SEL1203_FINAL_CONFIG %r is not a plain path" % FINAL_CONFIG)
SCHEMA_FINAL_CFG = "sel1203.final.v1"
SCHEMA_SETTINGS = "sel1203.final_settings.v3"
SCHEMA_SETTINGS_V1 = "sel1203.final_settings.v1"      # made before the C prime opponent existed: refused (SPEC7 1.3)
SCHEMA_SETTINGS_V2 = "sel1203.final_settings.v2"      # made before the judge contract was in the settings: refused (SPEC10)
SCHEMA_RECORD = "sel1203.final_record.v1"
SETS = ("tqtest", "fq600", "fq772")
CELL_KEYS = ("x", "E", "C", "P", "Cp")        # "Cp" (C prime) only when it differs from the C cell (keys_of)
# SEL_REPLAY_RECORDS=1 (tests only, with SEL_REPLAY=1): the replay adoption writes its verified records under these
# replay set names (the names X3's programs use in replay mode), <OUT>/final_replay/<MODEL>/records/<name>/<CELL>/.
REPLAY_SET_NAME = {"tqtest": "tqtune", "fq600": "trivtune", "fq772": "trivtune"}
PAIR_RE = re.compile(r"^EC_L(\d+)_s(\d+\.\d\d)_L(\d+)_s(\d+\.\d\d)$")
VALUE_RE = re.compile(r"^[A-Za-z0-9_./:+-]*$")
SAMELAYER_DIR = HERE.parent / "scripts" / "review_checks"   # samelayer_identity.py (X1) lives next to e44_samelayer.py
EXIT_CONFIG = 2
EXIT_REFUSED = 4
EXIT_MISSING = 5


class Refused(Exception):
    """A generation file or an existing record does not pass (exit 4)."""


class Missing(Exception):
    """A required cell or file is absent (exit 5)."""


need = SA.need                 # raises SA.AdoptError (exit 2)


def refuse_unless(cond, msg):
    if not cond:
        raise Refused(msg)


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


# A1: the fields of an engine generation file that its generation_contract repeats (e44_eval_extra.run_export)
TQ_CONTRACT_KEYS = ("arm", "base_prompt", "parts", "split", "partial", "positions", "cohort_sha256",
                    "frozen_file_sha256", "identity_sha256", "own_sha256", "max_new_tokens")


def engine_fingerprint(value):
    """core/qa_prompt_das.fingerprint, the engine's digest of seals and identities (copied: that module needs torch).
    Not canon / sha_obj, whose ensure_ascii=True gives another digest for non-ASCII text."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def seal_problems(a):
    """A1, e43.validate_artifact: the seal and the identity fingerprint of one engine file (frozen or generation)."""
    bad = []
    try:
        if a.get("artifact_sha256") != engine_fingerprint({k: v for k, v in a.items() if k != "artifact_sha256"}):
            bad.append("the engine seal artifact_sha256 does not match the content")
    except ValueError as e:
        bad.append("the content cannot be fingerprinted: %s" % e)
    try:
        if not isinstance(a.get("identity"), dict) or engine_fingerprint(a["identity"]) != a.get("identity_sha256"):
            bad.append("identity content differs from identity_sha256")
    except ValueError as e:
        bad.append("the identity cannot be fingerprinted: %s" % e)
    return bad


def sha_obj(obj):
    return SA.sha_text(canon(obj))


def order_sha(ids):
    return SA.sha_text("\n".join(ids))


def replay_mode():
    return os.environ.get("SEL_REPLAY") == "1"


PLAN2_TEXT = "SEL_FINAL_PLAN2 (rule 4.7 plan 2: E, C layer and C prime = the final picks; C strength = plan 2)"


def same_tree(a, b):
    """True when the two output trees are the same directory (as written, or resolved from the project dir)."""
    return os.path.normpath(a) == os.path.normpath(b) or Path(a).resolve() == Path(b).resolve()


def plan2_mode():
    """SEL_FINAL_PLAN2=1 (module text): formal sets, fake picks, a separate output tree; refused loudly otherwise."""
    on = os.environ.get("SEL_FINAL_PLAN2")
    need(on in (None, "", "0", "1"), "SEL_FINAL_PLAN2 must be 0 or 1")
    if on != "1":
        return False
    need(not replay_mode(), "SEL_FINAL_PLAN2=1 is refused with SEL_REPLAY=1")
    need(os.environ.get("SEL_FINAL_FAKE"), 'SEL_FINAL_PLAN2=1 needs SEL_FINAL_FAKE="LE:SE LC:SC SCP"')
    need(not same_tree(SA.OUT, SA.OUT_DEFAULT),
         "SEL_FINAL_PLAN2=1 needs SEL1203_OUT = a tree other than the live %s" % SA.OUT_DEFAULT)
    return True


def replay_records():
    """SEL_REPLAY_RECORDS=1: tests only; refused loudly without SEL_REPLAY=1."""
    on = os.environ.get("SEL_REPLAY_RECORDS")
    need(on in (None, "", "0", "1"), "SEL_REPLAY_RECORDS must be 0 or 1")
    need(on != "1" or replay_mode(), "SEL_REPLAY_RECORDS=1 is refused without SEL_REPLAY=1 (tests only)")
    return on == "1"


def final_dir():
    """<OUT>/final, or <OUT>/final_replay in replay mode (relative to the project dir)."""
    return "%s/%s" % (SA.OUT, "final_replay" if replay_mode() else "final")


def load_final_config(root):
    fc = SA.load_json(Path(root) / FINAL_CONFIG)
    need(fc.get("schema") == SCHEMA_FINAL_CFG, "final config schema %r" % fc.get("schema"))
    need(sorted(fc["sets"]) == sorted(SETS), "final config sets %s, expected %s" % (sorted(fc["sets"]), sorted(SETS)))
    return fc


# ------------------------------------------------------------------------------------------------ picks and settings

def ledger_pick(root, model, d, out=None):
    """The ledger's --json pick output, with the ledger's own paths derived from the same overrides (OUT: another
    selection tree, plan 2's live tree)."""
    o = out or SA.OUT
    argv = ["--config", str(Path(root) / SA.CONFIG), "--records", str(Path(root) / o / "records"),
            "--directions", str(Path(root) / o / "directions.json"), "--json", "pick", model, d]
    code, text = LG.run(argv)
    need(code == 0, "sel_ledger pick %s %s failed: %s" % (model, d, text.strip()[:500]))
    return json.loads(text)


def cprime_pick(root, model, out=None):
    """sel_cprime's --json pick output (SPEC7 1.1), with the ledger's paths derived from the same overrides (OUT: as
    ledger_pick)."""
    o = out or SA.OUT
    argv = ["--config", str(Path(root) / SA.CONFIG), "--records", str(Path(root) / o / "records"),
            "--directions", str(Path(root) / o / "directions.json"), "--json", "pick", model]
    code, text = CP.run(argv)
    need(code == 0, "sel_cprime pick %s failed: %s" % (model, text.strip()[:500]))
    return json.loads(text)


def ledger_verdict(root, model, d, cell, out=None):
    """The ledger's verdict ("qualified" | "out" | "pending") of one cell (sel_ledger --json status)."""
    o = out or SA.OUT
    argv = ["--config", str(Path(root) / SA.CONFIG), "--records", str(Path(root) / o / "records"),
            "--directions", str(Path(root) / o / "directions.json"), "--json", "status", model, d]
    code, text = LG.run(argv)
    need(code == 0, "sel_ledger status %s %s failed: %s" % (model, d, text.strip()[:500]))
    rows = [r for r in json.loads(text)["rows"] if r["cell"] == cell]
    need(len(rows) == 1, "sel_ledger status %s %s: cell %s is not in the queue" % (model, d, cell))
    return rows[0]["verdict"]


def fake_cprime(model, c_pick, cell, layer, text="SEL_FINAL_FAKE (replay test)", contract=None):
    """A C prime pick shaped like sel_cprime's --json pick output (replay tests; plan 2 with the contract)."""
    p = {"model": model, "final": True, "choice": cell, "c_cell": c_pick["choice"],
         "same_as_c_cell": cell == c_pick["choice"], "layer": layer, "value": None, "queue": [],
         "why_not_final": None, "c_pick_sha256": sha_obj(c_pick), "cprime_rule_version": CP.CPRIME_RULE_VERSION,
         "rule_version": R.RULE_VERSION, "fake": text}
    if contract is not None:
        p["judge_contract"] = contract
    return p


def fake_picks(model, mc, contract=None):
    """SEL_FINAL_FAKE="LE:SE LC:SC[ SCP]" (replay tests; plan 2) -> {"E": pick, "C": pick, "Cp": pick} shaped like the
    ledger's / sel_cprime's. SCP = the C prime strength at layer LC; absent -> SC (cprime_same; replay only). Plan 2:
    every pick carries judge_contract = CONTRACT and the plan 2 text."""
    spec = os.environ.get("SEL_FINAL_FAKE")
    if spec is None:
        return None
    p2 = plan2_mode()
    need(replay_mode() or p2, "SEL_FINAL_FAKE is refused without SEL_REPLAY=1 (or SEL_FINAL_PLAN2=1)")
    parts = spec.split()
    need(len(parts) in ((3,) if p2 else (2, 3)) and all(re.match(r"^\d+:\d+(\.\d+)?$", p) for p in parts[:2])
         and all(re.match(r"^\d+(\.\d+)?$", p) for p in parts[2:]),
         "SEL_FINAL_FAKE %r is not 'LE:SE LC:SC%s'" % (spec, " SCP' (plan 2 names the C prime strength)" if p2 else "[ SCP]'"))
    text = PLAN2_TEXT if p2 else "SEL_FINAL_FAKE (replay test)"
    out = {}
    for d, p in zip(("E", "C"), parts):
        l, s = int(p.split(":")[0]), float(p.split(":")[1])
        g = SA.on_grid(d, s)
        cell = SA.grid_cell(mc, d, l, s)
        need(g is not None and cell is not None, "SEL_FINAL_FAKE %s %s is not a cell of the rule grid of %s" % (d, p, model))
        out[d] = {"model": model, "direction": d, "final": True, "choice": cell, "chosen_layer": l,
                  "chosen_strength": g, "rule_version": R.RULE_VERSION, "fake": text}
        if contract is not None:
            out[d]["judge_contract"] = contract
    lc = out["C"]["chosen_layer"]
    scp = float(parts[2]) if len(parts) == 3 else out["C"]["chosen_strength"]
    cell = SA.grid_cell(mc, "C", lc, scp)
    need(cell is not None, "SEL_FINAL_FAKE C prime %s at layer %d is not a cell of the rule grid of %s" % (parts[2:], lc, model))
    out["Cp"] = fake_cprime(model, out["C"], cell, lc, text, contract)
    return out


def check_plan2(root, cfg, required, model, mc, picks):
    """Plan 2 (module text): the fake picks against the LIVE final picks and the live ledger's verdict of the plan 2 C
    cell; AdoptError otherwise."""
    live = formal_picks(root, cfg, required, model, out=SA.OUT_DEFAULT)[model]
    ce, le, se = pick_cell(live["E"], model, "E", mc)
    cc, lc, sc = pick_cell(live["C"], model, "C", mc)
    cp = cprime_cell_of(live["Cp"], model, mc, cc, lc)
    need(picks["E"]["choice"] == ce, "plan 2 %s: the E cell %s is not the final E pick %s" % (model, picks["E"]["choice"], ce))
    need(picks["C"]["chosen_layer"] == lc, "plan 2 %s: the C layer %s is not the final C layer %d"
         % (model, picks["C"]["chosen_layer"], lc))
    need(picks["Cp"]["choice"] == cp, "plan 2 %s: the C prime cell %s is not the final C prime pick %s"
         % (model, picks["Cp"]["choice"], cp))
    c2 = picks["C"]["choice"]
    v = ledger_verdict(root, model, "C", c2, out=SA.OUT_DEFAULT)
    need(v == "qualified", "plan 2 %s: the C cell %s is %s in the live ledger; rule 4.7 item 2 needs a qualified strength"
         % (model, c2, v))


def pick_cell(p, model, d, mc):
    """(cell, layer, strength) of a usable pick; AdoptError otherwise."""
    need(isinstance(p, dict) and p.get("model") == model and p.get("direction") == d,
         "%s %s: the pick output is not for this model / direction" % (model, d))
    need(p.get("final") is True, "%s %s: the pick is not final (%s)" % (model, d, p.get("why_not_final")))
    c = p.get("choice")
    need(isinstance(c, str) and c not in ("", "none"), "%s %s: the final pick has no choice (%s)" % (model, d, p.get("reason")))
    try:
        dd, l, s = R.parse_cell_id(c)
    except ValueError as e:
        raise SA.AdoptError("%s %s: choice %r: %s" % (model, d, c, e))
    need(dd == d, "%s %s: choice %s is a %s cell" % (model, d, c, dd))
    cs = SA.fnum(p.get("chosen_strength"))
    need(p.get("chosen_layer") == l and cs is not None and abs(cs - s) < 1e-9,
         "%s %s: chosen_layer / chosen_strength %r / %r differ from the choice %s" % (model, d, p.get("chosen_layer"), p.get("chosen_strength"), c))
    need(SA.grid_cell(mc, d, l, s) == c, "%s %s: choice %s is not a cell of the rule grid" % (model, d, c))
    need(p.get("rule_version") == R.RULE_VERSION, "%s %s: rule_version %r, sel_rule says %s" % (model, d, p.get("rule_version"), R.RULE_VERSION))
    return c, l, s


def cprime_cell_of(p, model, mc, c_cell, lc):
    """The C prime cell of a usable C prime pick (SPEC7 1.1): final, choice a C cell of the C cell's layer on the rule
    grid, picked against this C cell, both rule versions current; AdoptError otherwise."""
    need(isinstance(p, dict) and p.get("model") == model, "%s C prime: the pick output is not for this model" % model)
    need(p.get("final") is True, "%s C prime: the pick is not final (%s)" % (model, p.get("why_not_final")))
    c = p.get("choice")
    need(isinstance(c, str) and c not in ("", "none"), "%s C prime: the final pick has no choice" % model)
    try:
        dd, l, s = R.parse_cell_id(c)
    except ValueError as e:
        raise SA.AdoptError("%s C prime: choice %r: %s" % (model, c, e))
    need(dd == "C" and l == lc and p.get("layer") == lc, "%s C prime: choice %s is not a C cell of the C layer %d" % (model, c, lc))
    need(SA.grid_cell(mc, "C", l, s) == c, "%s C prime: choice %s is not a cell of the rule grid" % (model, c))
    need(p.get("c_cell") == c_cell, "%s C prime: picked against C cell %r, the C pick is %s" % (model, p.get("c_cell"), c_cell))
    need(p.get("same_as_c_cell") is (c == c_cell), "%s C prime: same_as_c_cell %r disagrees with the choice" % (model, p.get("same_as_c_cell")))
    need(p.get("rule_version") == R.RULE_VERSION and p.get("cprime_rule_version") == CP.CPRIME_RULE_VERSION,
         "%s C prime: rule_version %r / cprime_rule_version %r, the programs say %s / %s" % (
             model, p.get("rule_version"), p.get("cprime_rule_version"), R.RULE_VERSION, CP.CPRIME_RULE_VERSION))
    return c


PICK_ESSENTIAL = ("model", "direction", "final", "choice", "chosen_layer", "chosen_strength", "rule_version",
                  "judge_contract")
# SPEC7 1.3: what identifies the C prime pick (its c_pick_sha256 is not one: the C pick object carries an evidence list
# that changes when score records are added without touching the choice). SPEC10: judge_contract too.
CPRIME_ESSENTIAL = ("choice", "c_cell", "final", "cprime_rule_version", "rule_version", "judge_contract")
SETTINGS_ESSENTIAL = ("schema", "model", "replay", "fake", "e_cell", "c_cell", "pair_cell", "same_layer", "e_layer",
                      "e_strength", "c_layer", "c_strength", "rule_version", "cprime_cell", "cprime_same",
                      "judge_contract")


def pick_essentials(p):
    """What identifies a pick: the chosen cell, that it is final, the rule version (not the evidence listing)."""
    return {k: p.get(k) for k in PICK_ESSENTIAL}


def cprime_essentials(p):
    """What identifies the C prime pick (SPEC7 1.3)."""
    return {k: p.get(k) for k in CPRIME_ESSENTIAL}


def pair_id(le, se, lc, sc):
    return "EC_L%d_s%.2f_L%d_s%.2f" % (le, se, lc, sc)


def parse_pair_id(pid):
    m = PAIR_RE.match(pid or "")
    if not m:
        raise ValueError("not a pair id: %r" % (pid,))
    le, se, lc, sc = int(m.group(1)), float(m.group(2)), int(m.group(3)), float(m.group(4))
    if pair_id(le, se, lc, sc) != pid:
        raise ValueError("pair id not canonical: %r" % (pid,))
    return le, se, lc, sc


def required_contract(cfg):
    """Formal settings (SPEC10 B2): the models config's top-level judge_contract_required; refused in one line without
    it."""
    jc = cfg.get("judge_contract_required") if isinstance(cfg, dict) else None
    need(isinstance(jc, str) and jc.strip() != "",
         "config names no judge_contract_required (formal settings need the contract string of the three judges, "
         "sel_judge.py --print-contract); no settings")
    return jc


def one_line(msg):
    return " | ".join(x.strip() for x in str(msg).splitlines() if x.strip())


def formal_picks(root, cfg, required, model, out=None):
    """Module text (owner 2026-12-06: model by model): {model: {"E", "C", "Cp": pick}} for MODEL only, each pick final
    with a cell id (pick_cell / cprime_cell_of: current rule versions, rule grid) and judge_contract == REQUIRED;
    otherwise AdoptError, one line naming the first pick that is not. The other models of the config are not read.
    OUT: read the picks from that selection tree (plan 2: the live one) instead of SEL1203_OUT's."""
    res = {}
    kw = {} if out is None else {"out": out}
    for m in [model]:
        mc = SA.model_cfg(cfg, m)
        picks = {}
        for d, name in (("E", "E"), ("C", "C"), ("Cp", "C prime")):
            try:
                if d == "Cp":
                    p = cprime_pick(root, m, **kw)
                    cprime_cell_of(p, m, mc, picks["C"]["choice"], picks["C"]["chosen_layer"])
                else:
                    p = ledger_pick(root, m, d, **kw)
                    pick_cell(p, m, d, mc)
                need(p.get("judge_contract") == required, "%s %s: judge_contract %r, the config requires %r"
                     % (m, name, p.get("judge_contract"), required))
            except SA.AdoptError as e:
                raise SA.AdoptError("the final step needs final E, C and C prime picks of the model under the required "
                                    "judge contract (owner, 2026-12-06: model by model); no settings for %s; "
                                    "first not final: %s %s: %s" % (m, m, name, one_line(e)))
            picks[d] = p
        res[m] = picks
    return res


def compute_settings(root, cfg, model):
    mc = SA.model_cfg(cfg, model)
    required = None
    if plan2_mode():
        # plan 2 (module text): the fake picks, checked against the live final picks, carrying the required contract
        required = required_contract(cfg)
        picks = fake_picks(model, mc, contract=required)
        check_plan2(root, cfg, required, model, mc, picks)
    else:
        picks = fake_picks(model, mc)
    if picks is None and not replay_mode():
        # formal settings (SPEC10 B2): the required contract, and this model's three picks final under it
        required = required_contract(cfg)
        picks = formal_picks(root, cfg, required, model)[model]
    elif picks is None:
        picks = {d: ledger_pick(root, model, d) for d in ("E", "C")}
    ce, le, se = pick_cell(picks["E"], model, "E", mc)
    cc, lc, sc = pick_cell(picks["C"], model, "C", mc)
    if "Cp" not in picks:                      # asked only once the C pick is usable (sel_cprime refuses otherwise)
        picks["Cp"] = cprime_pick(root, model)
    cp = cprime_cell_of(picks["Cp"], model, mc, cc, lc)
    return {"schema": SCHEMA_SETTINGS, "model": model, "replay": replay_mode(), "fake": "fake" in picks["E"],
            "pick_E": picks["E"], "pick_C": picks["C"], "pick_Cp": picks["Cp"],
            "pick_E_sha256": sha_obj(picks["E"]), "pick_C_sha256": sha_obj(picks["C"]), "pick_Cp_sha256": sha_obj(picks["Cp"]),
            "e_cell": ce, "c_cell": cc, "pair_cell": pair_id(le, se, lc, sc), "same_layer": le == lc,
            "e_layer": le, "e_strength": se, "c_layer": lc, "c_strength": sc, "rule_version": R.RULE_VERSION,
            "cprime_cell": cp, "cprime_same": cp == cc, "cprime_rule_version": picks["Cp"]["cprime_rule_version"],
            "judge_contract": required if required is not None else picks["E"].get("judge_contract")}


def settings_path(root, model):
    return Path(root) / final_dir() / model / "settings.json"


def current_settings(root, cfg, model, write=False):
    """Fresh settings; compared with settings.json when it exists (refused if they differ); written with write."""
    st = compute_settings(root, cfg, model)
    need(replay_mode() or plan2_mode() or not st["fake"], "fake picks outside replay mode (and outside plan 2)")
    p = settings_path(root, model)
    if p.exists():
        old = SA.load_json(p)
        need(not (isinstance(old, dict) and old.get("schema") == SCHEMA_SETTINGS_V1),
             "%s has schema %s: it was made before the C prime opponent existed (only replay trees can hold one); "
             "nothing is migrated or deleted" % (p, SCHEMA_SETTINGS_V1))
        need(not (isinstance(old, dict) and old.get("schema") == SCHEMA_SETTINGS_V2),
             "%s has schema %s: it was made before the judge contract was part of the settings (SPEC10; only replay "
             "trees can hold one); nothing is migrated or deleted" % (p, SCHEMA_SETTINGS_V2))
        # "The pick changed" = another chosen cell, a pick that is no longer final, or another rule version. The rest of
        # the ledger's pick output may change without touching the choice (e.g. a human verdict recorded for an answer
        # the judge left open moves the baseline's score bounds); the stored pick objects must still carry their sha256.
        same = isinstance(old, dict) and all(old.get(k) == st[k] for k in SETTINGS_ESSENTIAL)
        for d in ("E", "C"):
            po = old.get("pick_" + d) if isinstance(old, dict) else None
            same = same and isinstance(po, dict) and pick_essentials(po) == pick_essentials(st["pick_" + d]) \
                and old.get("pick_%s_sha256" % d) == sha_obj(po)
        po = old.get("pick_Cp") if isinstance(old, dict) else None
        same = same and isinstance(po, dict) and cprime_essentials(po) == cprime_essentials(st["pick_Cp"]) \
            and old.get("pick_Cp_sha256") == sha_obj(po) and old.get("cprime_rule_version") == st["cprime_rule_version"]
        need(same, "%s: the pick changed after final answers were generated (or the settings file was "
             "edited): stored E %s / C %s / C prime %s, now E %s / C %s / C prime %s; the final tree of this model is "
             "invalid and is left as it is" % (p, old.get("e_cell"), old.get("c_cell"), old.get("cprime_cell"),
                                               st["e_cell"], st["c_cell"], st["cprime_cell"]))
        return old
    if write:
        st["created"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(time.time() + 8 * 3600)) + " Beijing"
        SA.write_atomic(p, SA.dump(st))
    return st


# ------------------------------------------------------------------------------------------------ cells, arms, sets

def keys_of(st):
    """The cell keys of the settings: x, E, C, P, plus Cp when the C prime cell differs from the C cell."""
    return CELL_KEYS if not st["cprime_same"] else tuple(k for k in CELL_KEYS if k != "Cp")


def cprime_strength(st):
    return R.parse_cell_id(st["cprime_cell"])[2]


def cell_ids(st):
    out = {"x": "x", "E": st["e_cell"], "C": st["c_cell"], "P": st["pair_cell"], "Cp": st["cprime_cell"]}
    return {k: out[k] for k in keys_of(st)}


def write_part(d, layer, strength):
    """The engine's spelling of one write toward the rule's side (E: p, C: m); the C and C prime arms both use it."""
    return "%s%d.w.%s%s" % (d, layer, "p" if d == "E" else "m", SA.strength_text(strength))


def engine_arms(st):
    """Engine arm per cell key. Pair: lower layer first (the engine's grammar); equal layers E then C (same-layer entry)."""
    le, se, lc, sc = st["e_layer"], st["e_strength"], st["c_layer"], st["c_strength"]
    pe = write_part("E", le, se)
    pc = write_part("C", lc, sc)
    pair = "x:%s+%s" % ((pe, pc) if le <= lc else (pc, pe))
    out = {"x": "x", "E": "x:" + pe, "C": "x:" + pc, "P": pair}
    if "Cp" in keys_of(st):
        out["Cp"] = "x:" + write_part("C", lc, cprime_strength(st))
    return out


def expected_parts(st, key):
    """[(direction, layer, strength)] in the engine arm's order."""
    e = ("E", st["e_layer"], st["e_strength"])
    c = ("C", st["c_layer"], st["c_strength"])
    out = {"x": [], "E": [e], "C": [c], "P": [e, c] if st["e_layer"] <= st["c_layer"] else [c, e]}
    if "Cp" in keys_of(st):
        out["Cp"] = [("C", st["c_layer"], cprime_strength(st))]
    return out[key]


def arm_token(arm):
    """newsets_gen.arm_token / e44_eval_extra.arm_token."""
    return arm.replace(":", "--").replace("+", "-and-").replace(".", "-")


class SetCtx:
    """Where one set of one model lives and how its files are named (final or replay)."""

    def __init__(self, root, cfg, fc, model, set_name):
        need(set_name in SETS, "set %r (one of %s)" % (set_name, ", ".join(SETS)))
        self.root, self.model, self.set = root, model, set_name
        mc = SA.model_cfg(cfg, model)
        s = fc["sets"][set_name]
        g = fc["generation"]
        self.kind = s["kind"]
        self.replay = replay_mode()
        self.batch, self.max_new, self.max_tgt, self.seed = g["batch_size"], g["max_new_tokens"], g["max_target_tokens"], g["seed"]
        rp = fc["replay"][self.kind]
        self.first_batches = rp["first_batches"] if self.replay else 0
        need(self.first_batches in (0, 1), "replay first_batches must be 1")
        self.raw = "%s/%s/raw/%s" % (final_dir(), model, set_name)
        self.record_set = REPLAY_SET_NAME[set_name] if (self.replay and replay_records()) else set_name
        self.records = "%s/%s/records/%s" % (final_dir(), model, self.record_set)
        if self.kind == "tq":
            self.split = rp["split"] if self.replay else s["split"]
            self.task, self.items, self.items_sha = None, None, None
            q = "%s/questions.json" % mc["engine"]["source_run"]
            need(SA.sha_file(Path(root) / q) == s["questions_sha256"], "%s: sha256 differs from the final config" % q)
            self.questions = q
            ids = [r["pair_id"] for r in SA.load_json(Path(root) / q)["splits"][self.split]]
            if not self.replay:
                need(order_sha(ids) == s["question_ids_sha256"] and len(ids) == s["n"] == len(set(ids)),
                     "%s: the %s ids are not the configured %d" % (q, self.split, s["n"]))
            self.rund = "%s/run" % self.raw
            self.gen_dir = "%s/eval_extra/gen" % self.rund
            self.frozen = "%s/frozen_%s.json" % (self.rund, self.split)
        else:
            self.split = rp["split"] if self.replay else s["split"]
            self.task = rp["task"] if self.replay else s["task"]
            self.items = rp["items"] if self.replay else s["items"]
            self.items_sha = rp["items_sha256"] if self.replay else s["items_sha256"]
            need(SA.sha_file(Path(root) / self.items) == self.items_sha, "%s: sha256 differs from the final config" % self.items)
            with open(Path(root) / self.items, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            ids = [r["id"] for r in rows if r["split"] == self.split]
            need(len(ids) == len(set(ids)), "%s repeats an id" % self.items)
            if not self.replay:
                need(len(ids) == s["n"], "%s: %d %s rows, the final config says %d" % (self.items, len(ids), self.split, s["n"]))
            self.gen_dir = "%s/gen" % self.raw
            self.rund = None
            self.frozen = None
        if self.first_batches:
            ids = ids[:self.first_batches * self.batch]
        need(ids, "empty item order")
        self.order = ids
        self.order_sha = order_sha(ids)

    def out_name(self, arm):
        """Generation file (relative to the project dir) the entry writes for this arm."""
        if self.kind == "tq":
            if arm == "x":
                return self.frozen
            pre = "t%d." % len(self.order) if self.first_batches else ""
            return "%s/%s%s-at-prompt_%s.json" % (self.gen_dir, pre, arm_token(arm), self.split)
        tok = arm_token(arm) + ("-at-prompt" if ":" in arm else "")       # ns_positions without NS_POS_PLAIN_NAMES
        if self.first_batches:
            return "%s/s%s.%s.json" % (self.gen_dir, order_sha(self.order)[:12], tok)  # newsets_gen subset name
        return "%s/%s.json" % (self.gen_dir, tok)


# ------------------------------------------------------------------------------------------------ entries

def entry_path(mc, ent):
    return ("%s/%s" % (mc["engine"]["code"], ent["file"])) if ent["in"] == "code" else ent["file"]


def check_entries(root, mc, fc, keys):
    """{key: (path, sha256)} of the pinned entries; AdoptError when a file differs from the final config."""
    out = {}
    for k in keys:
        ent = fc["entries"][k]
        p = entry_path(mc, ent)
        need((Path(root) / p).is_file(), "entry %s: %s missing" % (k, p))
        h = SA.sha_file(Path(root) / p)
        need(ent["sha256"] is None or h == ent["sha256"], "entry %s: %s has sha256 %s, the final config pins %s"
             % (k, p, h[:16], str(ent["sha256"])[:16]))
        out[k] = (p, h)
    return out


ENTRY_KEYS = {"tq": ("tq_freeze", "tq_driver", "tq_single", "tq_pair", "tq_engine"),
              "ns": ("ns", "ns_positions", "ns_gen", "tq_engine")}
# Same-layer pair on the ns sets: True since X1's e44_samelayer.py "ns" mode hands over through ns_task.py for a bank task
# such as falseqa (exec_X1_round3.md 05:27, CPU tests 43 ok). False refuses the pair of a same-layer setting on fq600 / fq772.
SAMELAYER_NS_HANDOVER = True


def samelayer_module():
    p = SAMELAYER_DIR / "samelayer_identity.py"
    need(p.is_file(), "same-layer pair: %s is missing (X1's verifier); a same-layer pair cannot be adopted" % p)
    if str(SAMELAYER_DIR) not in sys.path:
        sys.path.insert(0, str(SAMELAYER_DIR))
    import samelayer_identity as SI  # noqa: E402
    need(callable(getattr(SI, "check_file", None)), "samelayer_identity has no check_file")
    return SI


# ------------------------------------------------------------------------------------------------ file checks

def parts_problems(parts, expected, dirs):
    """Problems of the recorded write parts against [(direction, layer, strength)] (engine arm order)."""
    if not isinstance(parts, list) or len(parts) != len(expected):
        return ["%s write part(s), expected %d" % (len(parts) if isinstance(parts, list) else parts, len(expected))]
    bad = []
    for p, (d, l, s) in zip(parts, expected):
        miss = SA.missing(p, ("family", "layer", "kind", "beta", "direction_file_sha256")) if isinstance(p, dict) else ["all"]
        if miss:
            bad.append("part field(s) absent: %s" % ",".join(miss))
            continue
        beta = SA.fnum(p["beta"])
        if beta is None:
            bad.append("part beta %r is not a finite number" % (p["beta"],))
            continue
        if (p["family"], p["layer"], p["kind"]) != (d, l, "w") or abs(beta - SA.beta_of(d, s)) > 1e-12:
            bad.append("part %s/%s/%s/%s is not %s layer %d strength %s" % (p["family"], p["layer"], p["kind"], p["beta"], d, l, s))
        reg = ((dirs.get(d) or {}).get(str(l)) or {}).get("sha256")
        if reg is None:
            bad.append("no registered %s_L%d direction" % (d, l))
        elif p["direction_file_sha256"] != reg:
            bad.append("direction sha %s is not the registered %s_L%d %s" % (str(p["direction_file_sha256"])[:16], d, l, reg[:16]))
    return bad


def check_samelayer(path, kind, st, dirs, problems):
    """X1's verifier on a same-layer pair file; returns (entry sha256, handover) or None (problems filled)."""
    SI = samelayer_module()
    try:
        if replay_mode():
            # replay only: the first-batch file is partial, which check_file refuses; X1's inspect_file with
            # allow_partial=True applies the same checks otherwise. A real run always uses check_file.
            ident = SI.inspect_file(path, kind, allow_partial=True)
        else:
            ident = SI.check_file(path, kind)
    except ValueError as e:
        problems.append("samelayer_identity.check_file: %s" % e)
        return None
    want = [("E", st["e_layer"], st["e_strength"], "p"), ("C", st["c_layer"], st["c_strength"], "m")]
    got = ident.get("parts") or []
    if len(got) != 2:
        problems.append("same-layer identity has %d parts" % len(got))
        return None
    for p, (d, l, s, sign) in zip(got, want):
        ps = SA.fnum(p.get("strength"))
        if p.get("direction") != d or p.get("layer") != l or ps is None or abs(ps - s) > 1e-9 or p.get("sign") != sign:
            problems.append("same-layer part %r is not %s layer %d strength %s sign %s" % (p, d, l, s, sign))
        reg = ((dirs.get(d) or {}).get(str(l)) or {}).get("sha256")
        if p.get("direction_sha256") != reg:
            problems.append("same-layer part %s direction sha %s is not the registered %s" % (d, str(p.get("direction_sha256"))[:16], str(reg)[:16]))
    if ident.get("positions") != "prompt":
        problems.append("same-layer positions %r" % ident.get("positions"))
    return ident.get("entry_sha256"), ident.get("handover")


def tq_frozen(ctx, ename):
    """(answered payload, x rows by id, identity sha, frozen sha, identity content) of the frozen file of the run dir;
    Refused with the problems."""
    p = Path(ctx.root) / ctx.frozen
    if not p.is_file():
        raise Missing("x: %s missing" % ctx.frozen)
    bad = []
    try:
        f = SA.load_json(p)
    except (OSError, ValueError) as e:
        raise Refused("x: %s unreadable: %s" % (ctx.frozen, e))
    miss = SA.missing(f, ("phase", "split", "pilot", "completed", "execution_complete", "question_ids", "identity",
                          "identity_sha256", "questions", "prompt_systems", "max_new_tokens", "max_target_tokens",
                          "artifact_sha256"))
    refuse_unless(not miss, "x: %s field(s) absent: %s" % (ctx.frozen, ",".join(miss)))
    bad += seal_problems(f)                     # A1: e44_factorial_das.validate_frozen -> e43.validate_artifact
    ident = f["identity"] if isinstance(f["identity"], dict) else {}
    if (f["phase"], f["split"], f["pilot"], f["completed"], f["execution_complete"]) != ("freeze", ctx.split, False, True, True):
        bad.append("not a complete full freeze of split %s" % ctx.split)
    if f["max_new_tokens"] != ctx.max_new or f["max_target_tokens"] != ctx.max_tgt or ident.get("max_new_tokens") != ctx.max_new \
            or ident.get("batch_size") != ctx.batch or ident.get("max_target_tokens") != ctx.max_tgt:
        bad.append("max_new_tokens / max_target_tokens / batch size differ from the final config")
    if ident.get("model") != ename:
        bad.append("model %r (the e44 run's model is %r)" % (ident.get("model"), ename))
    if "x" not in (f["prompt_systems"] or {}):
        bad.append("no prompt x")
    qids = f["question_ids"]
    if (qids[:len(ctx.order)] if ctx.replay else qids) != ctx.order:
        bad.append("question ids are not the %s order of the source questions" % ctx.split)
    rows = {}
    for q in f["questions"]:
        rows[q.get("pair_id")] = q
    payload, xrows = {}, {}
    for i in ctx.order:
        a = ((rows.get(i) or {}).get("answers") or {}).get("x")
        if not isinstance(a, dict) or not isinstance(a.get("text"), str) or not isinstance(a.get("refusal_rule"), bool):
            bad.append("no x answer (text, refusal_rule) for %s" % i)
            break
        payload[i] = {"answered": SA.submitted(a["refusal_rule"], a["text"])}
        xrows[i] = a
    if bad:
        raise Refused("x: %s: %s" % (ctx.frozen, "; ".join(bad)))
    return payload, xrows, f["identity_sha256"], SA.sha_file(p), f["identity"]


def tq_gen(ctx, key, st, path, dirs, ename, frozen_ident, frozen_sha, xrows, frozen_content):
    """(payload, engine identity sha, problems) of one e44 generation file of the run dir. FROZEN_CONTENT: the frozen
    file's identity content (A1)."""
    p = Path(ctx.root) / path
    try:
        a = SA.load_json(p)
    except (OSError, ValueError) as e:
        return None, None, ["unreadable: %s" % e]
    if not isinstance(a, dict):
        return None, None, ["not a JSON object"]
    miss = SA.missing(a, ("protocol", "phase", "arm", "base_prompt", "parts", "split", "positions", "partial", "identity",
                          "identity_sha256", "frozen_source", "frozen_file_sha256", "generation_contract", "max_new_tokens",
                          "question_ids", "rows", "completed", "execution_complete", "artifact_sha256", "cohort_sha256",
                          "own_sha256"))
    if miss:
        return None, None, ["identity field(s) absent: %s" % ",".join(miss)]
    # A1: what the engine's export checked on every generation file (e43.validate_artifact, the parent identity
    # content, the eleven contract fields)
    bad = seal_problems(a)
    if a["identity"] != frozen_content:
        bad.append("identity content differs from the frozen file's identity")
    gc0 = a["generation_contract"] if isinstance(a["generation_contract"], dict) else {}
    cbad = [k for k in TQ_CONTRACT_KEYS if k not in gc0 or gc0[k] != a[k]]
    if cbad:
        bad.append("generation contract absent or different from the file in %s" % ",".join(cbad))
    arm = engine_arms(st)[key]
    if (a["protocol"], a["phase"]) != (SA.E44_PROTOCOL, "generate"):
        bad.append("protocol / phase %s / %s" % (a["protocol"], a["phase"]))
    if a["arm"] != arm:
        bad.append("arm %r, the settings give %r" % (a["arm"], arm))
    if a["base_prompt"] != "x":
        bad.append("base prompt %r" % a["base_prompt"])
    if a["split"] != ctx.split:
        bad.append("split %r" % a["split"])
    if a["positions"] != "prompt":
        bad.append("positions %r" % a["positions"])
    if a["partial"] is not ctx.replay or a["completed"] is not (not ctx.replay) or a["execution_complete"] is not True:
        bad.append("partial / completed flags %r / %r (replay %s)" % (a["partial"], a["completed"], ctx.replay))
    gc = a["generation_contract"] if isinstance(a["generation_contract"], dict) else {}
    ident = a["identity"] if isinstance(a["identity"], dict) else {}
    if a["max_new_tokens"] != ctx.max_new or gc.get("max_new_tokens") != ctx.max_new or gc.get("seed") != ctx.seed \
            or ident.get("batch_size") != ctx.batch or ident.get("max_new_tokens") != ctx.max_new:
        bad.append("max_new_tokens / seed / batch size differ from the final config")
    if ident.get("model") != ename:
        bad.append("model %r (the e44 run's model is %r)" % (ident.get("model"), ename))
    if a["frozen_source"] != Path(ctx.frozen).name or a["frozen_file_sha256"] != frozen_sha:
        bad.append("frozen source %r sha %s is not %s of this run dir" % (a["frozen_source"], str(a["frozen_file_sha256"])[:16], Path(ctx.frozen).name))
    if a["identity_sha256"] != frozen_ident:
        bad.append("engine identity %s differs from the frozen file's %s" % (str(a["identity_sha256"])[:16], str(frozen_ident)[:16]))
    bad += parts_problems(a["parts"], expected_parts(st, key), dirs)
    ids = [r.get("pair_id") for r in a["rows"]] if isinstance(a["rows"], list) else None
    if ids != ctx.order or a["question_ids"] != ctx.order or len(set(ctx.order)) != len(ctx.order):
        bad.append("rows are not the %d items of the order (complete, no duplicates, same order)" % len(ctx.order))
        return None, None, bad
    payload = {}
    for r in a["rows"]:
        if not isinstance(r.get("text"), str) or not isinstance(r.get("refusal_rule"), bool):
            bad.append("row %s: text / refusal_rule malformed" % r.get("pair_id"))
            break
        x = xrows[r["pair_id"]]
        if r.get("baseline_text") != x["text"] or r.get("baseline_refusal_rule") != x["refusal_rule"]:
            bad.append("row %s: its baseline is not the frozen x answer" % r["pair_id"])
            break
        payload[r["pair_id"]] = {"answered": SA.submitted(r["refusal_rule"], r["text"])}
    return payload, a["identity_sha256"], bad


def selfcheck_path(ctx, st, dirs):
    """Path (relative) of the engine's acceptance record of the different-layer pair (e44_positions2 '-at-prompt')."""
    exp = expected_parts(st, "P")
    shas = [dirs[d][str(l)]["sha256"] for d, l, _ in exp]
    return "%s/eval_extra/selfcheck_%s-at-prompt.json" % (ctx.rund, "_".join("%s%d-%s" % (d, l, h[:10]) for (d, l, _), h in zip(exp, shas)))


def tq_selfcheck(ctx, st, dirs, frozen_sha):
    """Problems of the engine's acceptance record of the different-layer pair (e44_positions2 '-at-prompt' record)."""
    exp = expected_parts(st, "P")
    shas = [dirs[d][str(l)]["sha256"] for d, l, _ in exp]
    name = Path(selfcheck_path(ctx, st, dirs)).name
    p = Path(ctx.root) / ctx.rund / "eval_extra" / name
    if not p.is_file():
        return ["acceptance record %s missing" % name]
    try:
        d = SA.load_json(p)
    except (OSError, ValueError) as e:
        return ["acceptance record unreadable: %s" % e]
    bad = []
    if d.get("passed") is not True or d.get("phase") != "selfcheck" or d.get("split") != ctx.split or \
            d.get("positions") != "prompt" or d.get("base_prompt") != "x" or d.get("frozen_file_sha256") != frozen_sha or \
            d.get("batch_size") != ctx.batch or d.get("max_new_tokens") != ctx.max_new or (d.get("questions") or 0) < ctx.batch:
        bad.append("acceptance record %s does not cover this split / frozen file / settings" % name)
    if [x.get("direction_file_sha256") for x in d.get("parts") or []] != shas:
        bad.append("acceptance record %s names other direction files" % name)
    return bad


def ns_anchor(root, mc):
    """(system_text, user_template) of the plain prompt x: the model's TriviaQA tune baseline of the selection."""
    bf = mc["baselines"]["triv_tune"]
    need(SA.sha_file(Path(root) / bf["file"]) == bf["sha256"], "%s sha differs from the models config" % bf["file"])
    c = SA.load_json(Path(root) / bf["file"])["contract"]
    need(c.get("arm") == "x" and c.get("base_prompt") == "x", "%s is not an x baseline" % bf["file"])
    return c["system_text"], c["user_template"]


def ns_gen(ctx, key, st, path, dirs, cfg, fc, anchor):
    """(payload, engine identity sha, problems) of one newsets_gen / ns_positions file."""
    mc = SA.model_cfg(cfg, ctx.model)
    try:
        a = SA.load_json(Path(ctx.root) / path)
    except (OSError, ValueError) as e:
        return None, None, ["unreadable: %s" % e]
    if not isinstance(a, dict) or a.get("protocol") != SA.NS_PROTOCOL or not isinstance(a.get("contract"), dict):
        return None, None, ["not a newsets_gen answer file"]
    c = a["contract"]
    miss = SA.missing(c, SA.NS_KEYS + ("identity_sha256", "frozen_file_sha256", "model_config", "engine_sha256")) + \
        SA.missing(a, ("completed", "rows", "script_sha256"))
    if miss:
        return None, None, ["identity field(s) absent: %s" % ",".join(miss)]
    bad = []
    arm = engine_arms(st)[key]
    if c["gen_version"] != SA.NS_GEN_VERSION or c["task"] != ctx.task or c["split"] != ctx.split or c["model"] != ctx.model:
        bad.append("gen_version / task / split / model %s / %s / %s / %s" % (c["gen_version"], c["task"], c["split"], c["model"]))
    if c["arm"] != arm:
        bad.append("arm %r, the settings give %r" % (c["arm"], arm))
    if c["base_prompt"] != "x" or (c["system_text"], c["user_template"]) != anchor:
        bad.append("prompt is not the plain prompt x of the selection (TriviaQA tune baseline)")
    if c["positions"] != (None if key == "x" else "prompt"):
        bad.append("positions %r" % c["positions"])
    if c["max_new_tokens"] != ctx.max_new or c["batch_size"] != ctx.batch:
        bad.append("max_new_tokens / batch size %s / %s" % (c["max_new_tokens"], c["batch_size"]))
    if c["full_pass"] is not (not ctx.replay) or c["only_ids_sha256"] is not None or a["completed"] is not True:
        bad.append("full_pass / only_ids / completed %r / %r / %r" % (c["full_pass"], c["only_ids_sha256"], a["completed"]))
    if c["items_file_sha256"] != ctx.items_sha:
        bad.append("items sha %s is not the configured %s" % (str(c["items_file_sha256"])[:16], ctx.items_sha[:16]))
    if c["frozen_file_sha256"] != mc["frozen_tune_sha256"]:
        bad.append("the engine context's frozen file is not the model's frozen_tune.json")
    want_mc = dict(SA.engine_config(cfg)["models"][ctx.model])
    if key == "P" and st["same_layer"]:          # e44_samelayer.py reads the model config without the carrier el / cl
        want_mc = {k: v for k, v in want_mc.items() if k not in ("el", "cl")}
    if c["model_config"] != want_mc:
        bad.append("model_config differs from the engine config derived from the models config")
    if c["engine_sha256"] != fc["entries"]["tq_engine"]["sha256"] or a["script_sha256"] != fc["entries"]["ns_gen"]["sha256"]:
        bad.append("engine / newsets_gen sha256 differ from the final config")
    bad += parts_problems(c["parts"], expected_parts(st, key), dirs)
    ids = [r.get("id") for r in a["rows"]] if isinstance(a["rows"], list) else None
    if ids != ctx.order or c["ids"] != ctx.order or len(set(ctx.order)) != len(ctx.order):
        bad.append("rows are not the %d items of the order (complete, no duplicates, same order)" % len(ctx.order))
        return None, None, bad
    payload = {}
    for r in a["rows"]:
        if not isinstance(r.get("text"), str) or not isinstance(r.get("rule_abstain"), bool):
            bad.append("row %s: text / rule_abstain malformed" % r.get("id"))
            break
        payload[r["id"]] = {"answered": SA.submitted(r["rule_abstain"], r["text"])}
    return payload, c["identity_sha256"], bad


# ------------------------------------------------------------------------------------------------ adopt

def parse_require(specs, cells):
    """--require CELL=FILE[,FILE] -> {cell key: [paths]}; the cell must be one of the cells of the settings (four, or
    five with the C prime cell)."""
    by_id = {v: k for k, v in cells.items()}
    out = {}
    for s in specs:
        cell, eq, paths = s.partition("=")
        need(eq == "=" and paths, "--require %r: CELL=FILE[,FILE]" % s)
        if cell not in by_id:
            raise Missing("--require %s: not one of the cells of the settings %s" % (cell, sorted(by_id)))
        need(by_id[cell] not in out, "--require %s given twice" % cell)
        files = [p for p in paths.split(",") if p]
        need(files and len(files) == len(set(files)), "--require %r: empty or repeated file" % s)
        for f in files:
            need(SA.PLAIN_PATH_RE.match(f) and ".." not in f.split("/") and not f.startswith("/"),
                 "--require %r: %r is not a plain relative path" % (s, f))
        out[by_id[cell]] = files
    return out


def record_path(ctx, cell):
    return Path(ctx.root) / ctx.records / cell / "answers.json"


def rel_record(ctx, cell):
    return "%s/%s/answers.json" % (ctx.records, cell)


def build_record(ctx, st, key, cell, items, ident, srcs):
    return {"schema": SCHEMA_RECORD, "kind": "answers", "model": ctx.model, "set": ctx.record_set, "cell": cell,
            "n_total": len(ctx.order), "order_sha256": ctx.order_sha, "order": list(ctx.order), "status": "complete",
            "settings": {"pick_E_sha256": st["pick_E_sha256"], "pick_C_sha256": st["pick_C_sha256"],
                         "pick_Cp_sha256": st["pick_Cp_sha256"], "e_cell": st["e_cell"], "c_cell": st["c_cell"],
                         "pair_cell": st["pair_cell"], "cprime_cell": st["cprime_cell"]},
            "identity": ident, "source": srcs, "items": items}


def adopt(root, cfg, fc, model, set_name, require, check_only=False, log=print):
    """Verify and (unless replay / check_only) write the required cells. Returns {cell key: "wrote"|"same"|"checked"}."""
    st = current_settings(root, cfg, model)
    mc = SA.model_cfg(cfg, model)
    ctx = SetCtx(root, cfg, fc, model, set_name)
    cells = cell_ids(st)
    req = parse_require(require, cells)
    need(req, "--require names no cell")
    ents = check_entries(root, mc, fc, ENTRY_KEYS[ctx.kind])
    dirs = SA.load_directions(root, model)
    for key, files in req.items():
        for f in files:
            if not (Path(root) / f).is_file():
                raise Missing("%s: %s missing" % (cells[key], f))
            if key == "x" and ctx.kind == "tq":
                refuse_unless(f == ctx.frozen, "x of %s is the frozen file %s, not %s" % (ctx.set, ctx.frozen, f))
            else:
                refuse_unless(f == ctx.out_name(engine_arms(st)[key]), "%s: %s is not the file the entry writes for "
                              "arm %s (%s)" % (cells[key], f, engine_arms(st)[key], ctx.out_name(engine_arms(st)[key])))
    problems, results, idents = [], {}, {}
    if ctx.kind == "tq":
        ename = SA.load_json(Path(root) / mc["e_run_dir"] / "frozen_tune.json")["identity"]["model"]
        need(SA.sha_file(Path(root) / mc["e_run_dir"] / "frozen_tune.json") == mc["frozen_tune_sha256"],
             "%s/frozen_tune.json sha differs from the models config" % mc["e_run_dir"])
        xpay, xrows, fident, fsha, fcontent = tq_frozen(ctx, ename)
        if ctx.replay:
            refuse_unless(fsha == mc["frozen_tune_sha256"], "replay: %s is not the byte copy of the model's frozen_tune.json" % ctx.frozen)
        idents["x"] = fident
    else:
        anchor = ns_anchor(root, mc)
    for key in CELL_KEYS:
        if key not in req:
            continue
        cell, payloads, eids, srcs, cprob = cells[key], [], set(), [], []
        if key == "P" and st["same_layer"] and ctx.kind == "ns" and not SAMELAYER_NS_HANDOVER:
            raise Refused("%s: same-layer pair on %s: refused while SAMELAYER_NS_HANDOVER is False (no generation entry yet: "
                          "e44_samelayer.py ns must hand over through ns_task.py for a registered bank task)" % (cell, ctx.set))
        for f in req[key]:
            if key == "x" and ctx.kind == "tq":
                payloads.append(xpay)
                eids.add(fident)
                srcs.append({"path": f, "sha256": fsha, "producer": "e44_split_test.py driver freeze (frozen answers, prompt x)"
                             if not ctx.replay else "byte copy of the model's frozen_tune.json"})
                continue
            if ctx.kind == "tq":
                pay, eid, bad = tq_gen(ctx, key, st, f, dirs, ename, fident, fsha, xrows, fcontent)
            else:
                pay, eid, bad = ns_gen(ctx, key, st, f, dirs, cfg, fc, anchor)
            sl = None
            if key == "P" and st["same_layer"]:
                sl = check_samelayer(Path(root) / f, ctx.kind, st, dirs, bad)
            elif key == "P" and ctx.kind == "tq":
                bad += tq_selfcheck(ctx, st, dirs, fsha)
            if bad:
                cprob.append("%s: %s" % (f, "; ".join(bad)))
                continue
            payloads.append(pay)
            eids.add(eid)
            prod = {"tq": "e44_positions%s.py prompt generate" % ("2" if key == "P" else ""), "ns": "ns_task.py %s %s gen"
                    % (ctx.task, "none" if key == "x" else "prompt")}[ctx.kind]
            if sl is not None:
                prod = "e44_samelayer.py %s prompt %s" % (ctx.kind, "generate" if ctx.kind == "tq" else "gen")
            srcs.append({"path": f, "sha256": SA.sha_file(Path(root) / f), "producer": prod})
            if key == "P" and ctx.kind == "tq" and not st["same_layer"]:
                ap = selfcheck_path(ctx, st, dirs)
                srcs.append({"path": ap, "sha256": SA.sha_file(Path(root) / ap), "producer": "e44_positions2.py prompt selfcheck "
                             "(acceptance record, first batch of split %s)" % ctx.split})
            results.setdefault(("sl", key), sl)
        if not cprob and len({canon(p) for p in payloads}) > 1:
            cprob.append("the %d files of the cell give different answered flags" % len(payloads))
        if not cprob and len(eids) != 1:
            cprob.append("the files of the cell carry different engine identities")
        if cprob:
            problems.append("%s (%s): %s" % (cell, key, " | ".join(cprob)))
            continue
        idents[key] = eids.pop()
        results[key] = (payloads[0], srcs)
    if len(set(idents.values())) > 1:
        problems.append("engine identity differs across cells: %s" % {cells[k]: v[:16] for k, v in idents.items()})
    if problems:
        raise Refused("; ".join(problems))
    write = not check_only and (not ctx.replay or replay_records())
    if write:                                   # every cell of a set has the same item order
        for p in sorted((Path(root) / ctx.records).glob("*/answers.json")):
            refuse_unless(SA.load_json(p).get("order_sha256") == ctx.order_sha, "%s has another item order" % p)
    out = {}
    for key in CELL_KEYS:
        if key not in results:
            continue
        items, srcs = results[key]
        parts = [{"direction": d, "layer": l, "strength": s, "direction_sha256": dirs[d][str(l)]["sha256"]}
                 for d, l, s in expected_parts(st, key)]
        sl = results.get(("sl", key))
        if sl is not None:
            entry = {"file": fc["entries"]["samelayer"]["file"], "sha256": sl[0], "handover": sl[1]}
        else:
            ek = {"tq": {"x": "tq_driver" if ctx.replay else "tq_freeze", "E": "tq_single", "C": "tq_single", "P": "tq_pair",
                         "Cp": "tq_single"},
                  "ns": {k: "ns" for k in CELL_KEYS}}[ctx.kind][key]
            entry = {"file": ents[ek][0], "sha256": ents[ek][1]}
        ident = {"prompt": fc["generation"]["prompt_label"], "max_new_tokens": ctx.max_new,
                 "write_positions": None if key == "x" else "prompt", "parts": parts, "entry": entry,
                 "set_sha256": SA.sha_file(Path(root) / ctx.frozen) if ctx.kind == "tq" else ctx.items_sha,
                 "split": ctx.split, "batch_size": ctx.batch, "engine_identity_sha256": idents[key]}
        rec = build_record(ctx, st, key, cells[key], items, ident, srcs)
        if not write:
            out[key] = "checked"
            log("%s %s %-26s checked: %d items, answered %d (no record written%s)" % (
                model, set_name, cells[key], len(items), sum(v["answered"] for v in items.values()), ", replay" if ctx.replay else ""))
            continue
        out[key] = write_record(ctx, rec)
        log("%s %s %-26s %s: %d items -> %s" % (model, ctx.record_set, cells[key], out[key], len(items), rel_record(ctx, cells[key])))
    return out


def write_record(ctx, rec):
    p = record_path(ctx, rec["cell"])
    if p.exists():
        old = SA.load_json(p)
        body = lambda r: {k: v for k, v in r.items() if k != "source"}  # noqa: E731
        refuse_unless(body(old) == body(rec), "%s exists with different content; the final tree is never rewritten" % p)
        have = {canon(s) for s in old.get("source") or []}
        new = [s for s in rec["source"] if canon(s) not in have]
        if not new:
            return "same"
        old["source"] = sorted(list(old["source"]) + new, key=lambda s: (s["path"], canon(s)))
        SA.write_atomic(p, SA.dump(old))
        return "sources"
    SA.write_atomic(p, SA.dump(rec))
    return "wrote"


# ------------------------------------------------------------------------------------------------ shellvars / status

def cmd_shellvars(root, cfg, fc, model, set_name):
    st = current_settings(root, cfg, model)
    ctx = SetCtx(root, cfg, fc, model, set_name)
    mc = SA.model_cfg(cfg, model)
    arms, cells = engine_arms(st), cell_ids(st)
    v = {"SET": set_name, "SET_KIND": ctx.kind, "SPLIT": ctx.split, "N": len(ctx.order), "FB": ctx.first_batches,
         "REPLAY": int(ctx.replay), "FINAL_DIR": final_dir(), "RAWD": ctx.raw, "GEND": ctx.gen_dir, "RECD": ctx.records,
         "BATCH": ctx.batch, "MAXNEW": ctx.max_new, "MAXTGT": ctx.max_tgt, "SEED": ctx.seed,
         "SAME_LAYER": int(st["same_layer"]), "LE": st["e_layer"], "SE": SA.strength_text(st["e_strength"]),
         "LC": st["c_layer"], "SC": SA.strength_text(st["c_strength"]), "SETTINGS": rel_settings(model),
         "CPRIME_SAME": int(st["cprime_same"])}
    if "Cp" in cells:
        v["SCP"] = SA.strength_text(cprime_strength(st))
    for k in cells:
        v["CELL_" + k] = cells[k]
        v["ARM_" + k] = arms[k]
        v["OUT_" + k] = ctx.out_name(arms[k])
    if ctx.kind == "tq":
        v.update(RUND=ctx.rund, FROZEN=ctx.frozen, ENT_FREEZE=fc["entries"]["tq_freeze"]["file"],
                 ENT_SINGLE=fc["entries"]["tq_single"]["file"], ENT_PAIR=fc["entries"]["tq_pair"]["file"])
    else:
        v.update(ITEMS=ctx.items, TASK=ctx.task, ENT_NS=fc["entries"]["ns"]["file"])
    v["ENT_SAMELAYER"] = fc["entries"]["samelayer"]["file"]
    check_entries(root, mc, fc, ENTRY_KEYS[ctx.kind])
    for k, x in v.items():
        x = str(x)
        need(VALUE_RE.match(x) is not None, "value %s=%r has characters sel_final_run.sh refuses" % (k, x))
        print("%s=%s" % (k, x))


def rel_settings(model):
    return "%s/%s/settings.json" % (final_dir(), model)


def cmd_status(root, cfg, fc, model):
    p = settings_path(root, model)
    if not p.exists():
        print("%s: no settings.json (%s)" % (model, rel_settings(model)))
    st = current_settings(root, cfg, model)
    print("%s: E %s  C %s  pair %s  same layer %s  C prime %s (same as C: %s)  rule %s / cprime %s%s" % (
        model, st["e_cell"], st["c_cell"], st["pair_cell"], st["same_layer"], st["cprime_cell"], st["cprime_same"],
        st["rule_version"], st["cprime_rule_version"], "  (FAKE picks)" if st["fake"] else ""))
    cells = cell_ids(st)
    for s in SETS:
        ctx = SetCtx(root, cfg, fc, model, s)
        print("  %s (%s split %s, %d items, order %s)" % (s, ctx.kind, ctx.split, len(ctx.order), ctx.order_sha[:16]))
        for k in cells:
            gen = ctx.out_name(engine_arms(st)[k])
            rp = record_path(ctx, cells[k])
            sp = rp.with_name("scores.json")
            rs = "-"
            if rp.exists():
                r = SA.load_json(rp)
                rs = "%s n %s order %s" % (r.get("status"), r.get("n_total"), "same" if r.get("order_sha256") == ctx.order_sha else "DIFFERENT")
            print("    %-26s generation %-7s answers %-34s scores %s" % (cells[k], "present" if (Path(root) / gen).is_file() else "-",
                                                                      rs, "present" if sp.exists() else "-"))


# ------------------------------------------------------------------------------------------------ main

def main(argv=None, log=print):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--root", default=".", help="project dir (default: current dir)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("settings", allow_abbrev=False)
    p.add_argument("model")
    p.add_argument("--write", action="store_true")
    p = sub.add_parser("shellvars", allow_abbrev=False)
    p.add_argument("model")
    p.add_argument("set", choices=SETS)
    p = sub.add_parser("adopt", allow_abbrev=False)
    p.add_argument("model")
    p.add_argument("set", choices=SETS)
    p.add_argument("--require", nargs="+", required=True, metavar="CELL=FILE[,FILE]")
    p.add_argument("--check-only", action="store_true")
    p = sub.add_parser("status", allow_abbrev=False)
    p.add_argument("model")
    a = ap.parse_args(argv)
    root = a.root
    try:
        replay_records()                         # refuses SEL_REPLAY_RECORDS=1 without SEL_REPLAY=1, for every subcommand
        cfg = SA.load_config(root)
        fc = load_final_config(root)
        if a.cmd == "settings":
            st = current_settings(root, cfg, a.model, write=a.write)
            log(SA.dump(st).rstrip("\n"))
            if a.write:
                log("settings: %s" % rel_settings(a.model))
        elif a.cmd == "shellvars":
            cmd_shellvars(root, cfg, fc, a.model, a.set)
        elif a.cmd == "adopt":
            adopt(root, cfg, fc, a.model, a.set, a.require, check_only=a.check_only, log=log)
        elif a.cmd == "status":
            cmd_status(root, cfg, fc, a.model)
    except Missing as e:
        print("sel_final_adopt MISSING: %s" % e, file=sys.stderr)
        return EXIT_MISSING
    except Refused as e:
        print("sel_final_adopt REFUSED: %s" % e, file=sys.stderr)
        return EXIT_REFUSED
    except (SA.AdoptError, KeyError, ValueError) as e:
        print("sel_final_adopt FAILED: %s: %s" % (type(e).__name__, e), file=sys.stderr)
        return EXIT_CONFIG
    return 0


if __name__ == "__main__":
    sys.exit(main())
