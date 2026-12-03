# -*- coding: utf-8 -*-
"""Same-layer entry (executor, Claude Opus 5.5, 2026-12-02; revised 2026-12-04 by executor X1 for GPT's four findings
of 2026-12-02, discussion/work_queue/2026-12-02_samelayer_split_gpt_review.md): two writes at ONE layer, E then C, for
the fourth row of the four-row method. Kept apart from every different-layer and single-write run: those go through the
usual entries (e44_positions.py / e44_positions2.py / ns_positions.py, unchanged) and never load this file.
NOT REVIEWED YET.

The engine scripts/e44_eval_extra.py is loaded UNCHANGED (its sha256 must be ENGINE_SHA256, else this entry stops) and
gets these in-memory changes in this process only (install()):
  1. parse_arm: the layer rule is replaced (source replacement, exactly one match) so that it accepts ONLY
     <base>:E<L>.<kind>.<p|m><s>+C<L>.<kind>.<p|m><s> - two writes, one layer, E first, no rand part - and refuses every
     other arm (single writes, two different layers, C then E, E+E, C+C, any rand part).
  2. generate_two: the guard is replaced (exactly one match) so that it takes ONLY two writes at one layer. Its body is
     the engine's: two independent fd.ShiftHook objects on that layer, registered E first, so E fires first and C is
     added to the state E already moved (one extra rounding of the residual dtype between the two additions).
  3. Context.own_sha gets "samelayer_entry" (sha256 of this file) and "samelayer" (protocol, this entry's verifier
     samelayer_identity.py, the hand-over entry and the files it imports, each as {file, path, sha256}, path relative
     to the project root, and the write position rule POS). own_sha enters every generation contract and every
     acceptance record, so a file made with another entry, verifier, hand-over entry or position rule is never taken
     as current (finding 3). still_current re-hashes every recorded file before a result is saved.
  4. Context.selfcheck_path gets the suffix "-samelayer": the acceptance record of a same-layer pair is its own file.
  5. condition_of (used only by the engine's export) refuses: the export phase is not part of this entry (finding 3;
     the unified programs adopt answers from the generation files, sel_final_adopt.py with samelayer_identity.py).
  6. tq only: the engine's argparse is replaced by a strict parser (no abbreviations, no "--opt=value", no repeated
     option, no unknown option); the PARSED values are checked (phase selfcheck | generate, every arm same-layer
     E-then-C, no --bases, --split as the hand-over entry decided) before Context is built, i.e. before any model
     is loaded (finding 4). Context.__init__ repeats that check on its args before the engine loads anything.
Then it hands over, unchanged, to
  tq  scripts/review_checks/e44_positions2.py of the code copy (TruthfulQA; selfcheck | generate; test split through
      e44_split_test.py as e44_positions2.py does). Export is refused.
  ns  Iteration_01/code/scripts/newsets/ns_positions.py (default), or ns_task.py TASK / ns_h22.py TASK (bank tasks that
      newsets_gen.py does not know, e.g. falseqa) which hand over to ns_positions.py; gen only; NS_POS_TWO_WRITE=1 is
      set here. A --task that is not one of triviaqa / popqa / mmlu / gsm8k goes through ns_task.py by itself (as the
      usual runs do); "ns_task:" with one of those four is refused (they take the plain path). In-memory changes of newsets_gen.py (findings 1 and 2):
        a. load_models: the model config is read WITHOUT el / cl (the carrier config's layers are dropped, never
           compared, never written): the layers of the run are those of the arm, recorded in "parts";
        b. run_gen: the generation contract gets the key "samelayer" = the identity of the same-layer protocol (this
           entry, samelayer_identity.py, the hand-over chain, newsets_gen.py, the engine, POS, and the two parts as
           written: direction, layer, strength, sign, kind, amount, direction file sha256). newsets_gen resumes only
           when the whole contract is equal, so a file of another identity is refused, never skipped;
        c. condition_name: two-write conditions are named from the PLAIN arm token (no "-at-<POS>"), so the stable
           condition name never depends on the file-name suffix and newsets_gen's own checks recompute it;
        d. the strict parser of 6 on newsets_gen's argparse (phase gen, every arm same-layer E-then-C).
samelayer_identity.check_file(path, "tq" | "ns") verifies a generation file made here against the CURRENT files.

usage
  TruthfulQA (host; from the code copy's root, the model's own interpreter, as sel_run.sh run_code does; W =
  /workspace/Truth_Decoupling, CODE = the model's code copy, e.g. code_ff_explore_20261113b, PYM its python):
    docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models \
      -e TD_DATA_DIR=$W/code/data/processed -e CUDA_VISIBLE_DEVICES=$CARD -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
      -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=$W/$CODE -w $W/$CODE truth_dec $PYM \
      $W/Iteration_01/code/scripts/review_checks/e44_samelayer.py tq prompt selfcheck <engine arguments> \
      --first-batches 1 --arms x:E9.w.p2.5+C9.w.m1
    ... e44_samelayer.py tq prompt generate <engine arguments> --arms x:E9.w.p2.5+C9.w.m1 [more same-layer arms]
    (<engine arguments> = --source-run ... --run-dir ... --e-on E2 --c-run-dir ... --c-e-on E2 --split tune|test
     --batch-size 8 --max-new-tokens 48 --max-target-tokens 24 --seed 42; every option spelled in full, once)
  other sets (host; from the project root with -I, as sel_run.sh run_root does):
    docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1 \
      -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=$CARD -w $W truth_dec $PYM -I \
      Iteration_01/code/scripts/review_checks/e44_samelayer.py ns prompt [ns_task:TASK | ns_h22:TASK] gen \
      --models CFG --model NAME --task TASK --items BANK --split SPLIT --max-new-tokens 48 --batch-size 8 --out OUTDIR \
      --arms x:E9.w.p2.5+C9.w.m1
"""
import argparse
import hashlib
import inspect
import json
import os
import re
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENTRY = Path(__file__).resolve()
ROOT = HERE.parents[3]                       # .../Truth_Decoupling (Iteration_01/code/scripts/review_checks -> root)
IDENTITY_FILE = HERE / "samelayer_identity.py"
NEWSETS = HERE.parent / "newsets"
ENGINE_SHA256 = "4438a282d3e0c12c396e688e65daa2172297fc9a43fd407dd4b3e340869cab18"
SAMELAYER_PROTOCOL = "samelayer_v2"
PART_PATTERN = r"^(?P<fam>[EC])(?P<layer>\d+)\.(?P<kind>w|md|mdg|wpar|wperp|rand)\.(?P<sign>[pm])(?P<beta>\d+(?:\.\d+)?)$"
PART_RE = re.compile(PART_PATTERN)
TQ_HANDOVER = "e44_positions2.py"
TQ_IMPORTS = ("e44_positions.py", "e44_split_test.py")
NS_VIA = ("ns_positions", "ns_task", "ns_h22")
NS_KNOWN_TASKS = ("triviaqa", "popqa", "mmlu", "gsm8k")      # the tasks newsets_gen.py knows itself (ns_task.KNOWN)
VIA_RE = re.compile(r"^(?P<via>ns_task|ns_h22):(?P<task>[a-z]+)$")
NUM_RE = re.compile(r"^-\d+(\.\d+)?$")

PARSE_OLD = ('    if len(parts) == 2 and not parts[0]["layer"] < parts[1]["layer"]:\n'
             '        raise SystemExit("arm %r: two writes need two different layers, lower layer first" % arm)\n')
PARSE_MSG = ("arm %r: the same-layer entry takes only two writes at one layer, E then C, no rand part "
             "(every other arm goes through the usual entries)")
PARSE_NEW = ('    if not (len(parts) == 2 and parts[0]["layer"] == parts[1]["layer"] and (parts[0]["family"], parts[1]["family"]) == ("E", "C") and "rand" not in (parts[0]["kind"], parts[1]["kind"])):\n'
             '        raise SystemExit(%r %% arm)\n' % PARSE_MSG)
TWO_OLD = ('    if len(parts) != 2 or parts[0][0] == parts[1][0]:\n'
           '        raise ValueError("generate_two needs two writes at two different layers")\n')
TWO_MSG = "the same-layer entry: generate_two takes two writes at one layer (different layers: the usual entries)"
TWO_NEW = ('    if len(parts) != 2 or parts[0][0] != parts[1][0]:\n'
           '        raise ValueError(%r)\n' % TWO_MSG)
OWN_KEY = "samelayer_entry"
ID_KEY = "samelayer"
EXPORT_MSG = ("the same-layer entry refuses the export phase: its generation files are adopted by the unified programs "
              "(sel_final_adopt.py, which verifies them with samelayer_identity.check_file); the engine's export does not "
              "check the same-layer identity")
NS_TOKEN_OLD = '    return "X_" + arm_token(arm)\n'
NS_TOKEN_NEW = '    return "X_" + _samelayer_plain_token(arm)\n'
NS_GEN_OLD = '"engine_sha256": sha_file(X.__file__)}))'
NS_GEN_NEW = '"engine_sha256": sha_file(X.__file__), "samelayer": _samelayer_ns_identity(X, ctx, arm, descs, positions)}))'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path):
    """path relative to the project root (posix); refuses a file outside it."""
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        raise SystemExit("%s lies outside the project root %s" % (p, ROOT))


def file_rec(path):
    return {"file": Path(path).name, "path": rel(path), "sha256": sha(path)}


def file_recs(value):
    """every {file, path, sha256} dict inside VALUE (dicts and lists, any depth)"""
    if isinstance(value, dict):
        if set(value) == {"file", "path", "sha256"}:
            return [value]
        return [r for v in value.values() for r in file_recs(v)]
    if isinstance(value, list):
        return [r for v in value for r in file_recs(v)]
    return []


def same_layer_form(arm):
    """True for <base>:E<L>.<kind>.<p|m><s>+C<L>.<kind>.<p|m><s> with one layer and no rand part (grammar of the engine)."""
    if not isinstance(arm, str) or arm.count(":") != 1:
        return False
    ms = [PART_RE.match(t) for t in arm.split(":")[1].split("+")]
    if len(ms) != 2 or not all(ms):
        return False
    a, b = ms
    if float(a["beta"]) == 0 or float(b["beta"]) == 0:
        return False
    return int(a["layer"]) == int(b["layer"]) and (a["fam"], b["fam"]) == ("E", "C") and "rand" not in (a["kind"], b["kind"])


def parts_summary(descs):
    """the two written parts as the identity records them (from the engine's write descriptions, never from a config)"""
    out = []
    for d in descs:
        beta = float(d["beta"])
        out.append({"direction": d["family"], "layer": int(d["layer"]), "strength": abs(beta), "sign": "p" if beta > 0 else "m",
                    "kind": d["kind"], "amount": float(d["amount"]), "direction_sha256": d["direction_file_sha256"]})
    if len(out) != 2 or [p["direction"] for p in out] != ["E", "C"] or out[0]["layer"] != out[1]["layer"]:
        raise SystemExit("the same-layer entry wrote %r: not two writes E then C at one layer" % ([(p["direction"], p["layer"]) for p in out],))
    return out


def recompile(module, func_name, old, new, marker=None, name=None):
    """One function of a module with OLD replaced by NEW (exactly one occurrence, same line count), compiled in the
    module's namespace; the fresh function must carry MARKER among its constants or NAME among its names."""
    fn = getattr(module, func_name)
    lines, first = inspect.getsourcelines(fn)
    src = "".join(lines)
    if src.count(old) != 1:
        raise SystemExit("%s.%s: expected exactly one occurrence of the replaced lines, found %d" % (module.__name__, func_name, src.count(old)))
    if old.count("\n") != new.count("\n"):
        raise SystemExit("replacement changes the line count")
    exec(compile("\n" * (first - 1) + src.replace(old, new), module.__file__, "exec"), module.__dict__)
    fresh = getattr(module, func_name)
    code = inspect.unwrap(fresh).__code__                       # generate_two is wrapped by torch.no_grad
    if fresh is fn or (marker is not None and marker not in code.co_consts) or (name is not None and name not in code.co_names):
        raise SystemExit("recompiling %s.%s did not install the same-layer rule" % (module.__name__, func_name))
    if (inspect.unwrap(fn) is fn) != (inspect.unwrap(fresh) is fresh):
        raise SystemExit("recompiling %s.%s lost or added a decorator" % (module.__name__, func_name))
    print("[samelayer] recompiled %s.%s (source sha256 %s -> %s)" % (
        module.__name__, func_name, hashlib.sha256(src.encode()).hexdigest()[:12],
        hashlib.sha256(src.replace(old, new).encode()).hexdigest()[:12]), flush=True)


def install(Y, own_extra=None, entry_sha=None, check_args=None):
    """Apply changes 1-5 to the engine module object Y (in memory only). own_extra: the keys added to Context.own_sha
    (default: only "samelayer_entry"); check_args(args): called on Context's args before the engine loads anything.
    Refuses an engine file whose sha256 is not ENGINE_SHA256. Idempotent for the same entry sha and own_extra."""
    entry_sha = entry_sha or sha(ENTRY)
    own_extra = dict(own_extra or {OWN_KEY: entry_sha})
    if own_extra.get(OWN_KEY) != entry_sha:
        raise SystemExit("own_extra must name this entry's sha256 under %s" % OWN_KEY)
    tag = json.dumps(own_extra, sort_keys=True)
    done = getattr(Y, "_samelayer_entry", None)
    if done is not None:
        if done != tag:
            raise SystemExit("engine module already patched by another version or identity of the same-layer entry")
        return Y
    got = sha(Y.__file__)
    if got != ENGINE_SHA256:
        raise SystemExit("engine %s has sha256 %s, not the original %s: refusing (the same-layer entry patches only the "
                         "unchanged engine)" % (Y.__file__, got, ENGINE_SHA256))
    if Y.PART_RE.pattern != PART_PATTERN:
        raise SystemExit("engine arm grammar differs from this entry's copy")
    recompile(Y, "parse_arm", PARSE_OLD, PARSE_NEW, marker=PARSE_MSG)
    recompile(Y, "generate_two", TWO_OLD, TWO_NEW, marker=TWO_MSG)
    C = Y.Context
    orig_init, orig_still, orig_path = C.__init__, C.still_current, C.selfcheck_path

    def __init__(self, args):
        if check_args is not None:
            check_args(args)                       # before the engine reads or loads anything
        orig_init(self, args)
        self.own_sha = dict(self.own_sha, **json.loads(tag))

    def still_current(self):
        if self.own_sha.get(OWN_KEY) != entry_sha or sha(ENTRY) != entry_sha:
            raise RuntimeError("the same-layer entry changed during execution")
        for r in file_recs(self.own_sha.get(ID_KEY)):
            if sha(ROOT / r["path"]) != r["sha256"]:
                raise RuntimeError("%s changed during execution" % r["path"])
        kept = self.own_sha
        self.own_sha = {k: v for k, v in kept.items() if k not in own_extra}
        try:
            orig_still(self)
        finally:
            self.own_sha = kept

    def selfcheck_path(self, descs):
        path = orig_path(self, descs)
        return path.with_name("%s-samelayer%s" % (path.stem, path.suffix))

    def condition_of(d):
        raise SystemExit(EXPORT_MSG)

    C.__init__, C.still_current, C.selfcheck_path = __init__, still_current, selfcheck_path
    Y.condition_of = condition_of
    # post-install sanity on the grammar
    for arm, ok in (("x:E1.w.p1+C1.w.m1", True), ("x:E1.w.p1+C2.w.m1", False), ("x:E1.w.p1", False), ("x:C1.w.m1+E1.w.p1", False)):
        try:
            Y.parse_arm(arm, {"x": ""})
            good = ok
        except SystemExit:
            good = not ok
        if not good:
            raise SystemExit("installed parse_arm does not behave as the same-layer rule on %s" % arm)
    Y._samelayer_entry = tag
    return Y


# ----------------------------------------------------------------------------- command line (finding 4)
def check_option_tokens(tokens, known):
    """Every option token must be spelled in full, exactly once, without "=": what the parser sees is then what is
    checked. known: the parser's option strings."""
    seen = set()
    for t in tokens:
        if not t.startswith("-") or NUM_RE.match(t):
            continue
        if "=" in t:
            raise SystemExit("the same-layer entry takes 'OPTION VALUE', not %r" % t)
        if t not in known:
            raise SystemExit("unknown option %r (the same-layer entry refuses abbreviations and unknown options)" % t)
        if t in seen:
            raise SystemExit("option %s given twice" % t)
        seen.add(t)


def strict_argparse(validate):
    """a stand-in for the argparse module whose ArgumentParser refuses abbreviations, "=" forms, repeated and unknown
    options, and runs VALIDATE on the parsed namespace before returning it"""
    class StrictParser(argparse.ArgumentParser):
        def __init__(self, *a, **kw):
            kw["allow_abbrev"] = False
            super().__init__(*a, **kw)

        def parse_args(self, args=None, namespace=None):
            tokens = list(sys.argv[1:] if args is None else args)
            check_option_tokens(tokens, set(self._option_string_actions))
            parsed = super().parse_args(tokens, namespace)
            validate(parsed)
            return parsed

    proxy = types.ModuleType("argparse_samelayer")
    proxy.__dict__.update(argparse.__dict__)
    proxy.ArgumentParser = StrictParser
    proxy.__samelayer__ = True
    return proxy


def check_parsed_arms(arms):
    bad = [a for a in (arms or []) if not same_layer_form(a)]
    if not arms or bad:
        raise SystemExit("the same-layer entry takes only same-layer E-then-C arms without rand (refused: %s); every "
                         "other arm goes through the usual entries" % (bad or "no --arms"))


def tq_validator(split):
    def validate(a):
        if getattr(a, "phase", None) == "export":
            raise SystemExit(EXPORT_MSG)
        if getattr(a, "phase", None) not in ("selfcheck", "generate"):
            raise SystemExit("tq phase must be selfcheck or generate (parsed: %r)" % getattr(a, "phase", None))
        check_parsed_arms(getattr(a, "arms", None))
        if getattr(a, "bases", None):
            raise SystemExit("--bases (no-write prompt controls) goes through the usual entries, not the same-layer entry")
        if getattr(a, "split", None) != split:
            raise SystemExit("parsed split %r differs from the split the hand-over entry prepared (%r)" % (getattr(a, "split", None), split))
        if getattr(a, "phase") == "selfcheck" and len(a.arms) != 1:
            raise SystemExit("selfcheck takes exactly one arm")
    return validate


def ns_validator(a):
    if getattr(a, "phase", None) != "gen":
        raise SystemExit("ns phase must be gen (parsed: %r)" % getattr(a, "phase", None))
    check_parsed_arms(getattr(a, "arms", None))


def opt_values(rest, name):
    """Values after option NAME (until the next --option); None when the option is absent."""
    out, on, seen = [], False, False
    for a in rest:
        if a == name:
            on, seen = True, True
        elif a.startswith("--"):
            on = False
        elif on:
            out.append(a)
    return out if seen else None


def check_arms(rest, phase):
    """Early check of the raw arguments (the parsed values are checked again by the strict parser)."""
    if phase == "export":
        raise SystemExit(EXPORT_MSG)
    for t in rest:
        if t.startswith("--") and "=" in t:
            raise SystemExit("the same-layer entry takes 'OPTION VALUE', not %r" % t)
    if opt_values(rest, "--bases") is not None:
        raise SystemExit("--bases (no-write prompt controls) goes through the usual entries, not the same-layer entry")
    check_parsed_arms(opt_values(rest, "--arms"))


# ----------------------------------------------------------------------------- tq
def main_tq(pos, rest):
    code = Path.cwd().resolve()
    scripts, checks = code / "scripts", code / "scripts" / "review_checks"
    for f in (scripts / "e44_eval_extra.py", checks / TQ_HANDOVER) + tuple(checks / n for n in TQ_IMPORTS):
        if not f.is_file():
            raise SystemExit("tq runs from a code copy's root (missing %s)" % f)
    if not rest or rest[0] not in ("selfcheck", "generate", "export"):
        raise SystemExit("tq phase must be selfcheck or generate")
    check_arms(rest, rest[0])
    # this file may sit in another copy than the model's code copy: only the code copy's folders may resolve imports
    foreign = {str(HERE), str(HERE.parent)} - {str(scripts), str(checks)}
    sys.path[:] = [p for p in sys.path if str(Path(p or ".").resolve()) not in foreign]
    for p in (scripts, checks):
        sys.path.insert(0, str(p))
    import e44_eval_extra as Y
    import e44_split_test as S
    import e44_positions2 as P2
    for mod, want in ((Y, scripts), (S, checks), (P2, checks), (P2.P, checks), (Y.E, scripts)):
        if Path(mod.__file__).resolve().parent != want:
            raise SystemExit("imported %s from %s, expected %s" % (mod.__name__, mod.__file__, want))
    for mod in (Y.fd, Y.pd):
        if code not in Path(mod.__file__).resolve().parents:
            raise SystemExit("imported %s from %s, outside the code copy %s (PYTHONPATH must be the code copy)" % (mod.__name__, mod.__file__, code))
    if not IDENTITY_FILE.is_file():
        raise SystemExit("missing %s (the verifier is part of the same-layer identity)" % IDENTITY_FILE)
    split = P2.P.split_of(rest)
    entry_sha = sha(ENTRY)
    own_extra = {OWN_KEY: entry_sha,
                 ID_KEY: {"protocol": SAMELAYER_PROTOCOL, "identity_module": file_rec(IDENTITY_FILE),
                          "handover": file_rec(P2.__file__),
                          "handover_imports": [file_rec(P2.P.__file__), file_rec(S.__file__)],
                          "positions": pos, "positions_from": "the POS argument of %s (Context.writes returns POS; "
                                                              "generate_two uses one rule for both hooks)" % TQ_HANDOVER}}
    validate = tq_validator(split)

    def check_args(a):
        validate(a)

    install(Y, own_extra, entry_sha, check_args)
    Y.argparse = strict_argparse(validate)
    print("[samelayer] same-layer E+C entry (%s); engine %s sha256 %s (unchanged file, verified); hands over to %s sha256 %s "
          "(imports e44_positions.py sha256 %s; e44_split_test.py sha256 %s); verifier %s sha256 %s; this entry %s sha256 %s; "
          "positions %s; split %s; export refused" % (
              SAMELAYER_PROTOCOL, Y.__file__, sha(Y.__file__), P2.__file__, sha(P2.__file__), sha(P2.P.__file__),
              sha(S.__file__), IDENTITY_FILE, sha(IDENTITY_FILE), ENTRY, entry_sha, pos, split), flush=True)
    sys.argv = [P2.__file__, pos] + rest
    P2.main()


# ----------------------------------------------------------------------------- ns
def load_models_no_layers(path, name):
    """newsets_gen.load_models without el / cl: a same-layer run needs no layer in the model config, and a carrier
    config's layers are dropped (the run's layers are the arm's, recorded in parts)."""
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    if name not in cfg.get("models", {}):
        raise SystemExit("model %s not in %s" % (name, path))
    m = dict(cfg["models"][name])
    for k in ("code", "source_run", "run_dir", "e_on"):
        if k not in m:
            raise SystemExit("model %s: missing %s" % (name, k))
    dropped = [k for k in ("el", "cl") if k in m]
    for k in dropped:
        del m[k]
    print("[samelayer] model config %s of %s read without %s (the layers of this run are the arm's)" % (
        name, path, "/".join(dropped) or "el/cl (absent)"), flush=True)
    return m


def main_ns(pos, rest):
    via, task = "ns_positions", None
    if rest and VIA_RE.match(rest[0]):
        m = VIA_RE.match(rest[0])
        via, task, rest = m["via"], m["task"], rest[1:]
    if not rest or rest[0] != "gen":
        raise SystemExit("ns: e44_samelayer.py ns POS [ns_task:TASK | ns_h22:TASK] gen <newsets_gen gen arguments>")
    check_arms(rest, "gen")
    named = opt_values(rest, "--task") or []
    if len(named) != 1:
        raise SystemExit("ns: give --task TASK exactly once (got %r)" % named)
    if via == "ns_positions" and named[0] not in NS_KNOWN_TASKS:
        via, task = "ns_task", named[0]          # a bank task newsets_gen.py does not know: registered by ns_task.py
        if not VIA_RE.match("ns_task:" + task):
            raise SystemExit("task name %r is not a plain lower-case name" % task)
    if via == "ns_task" and task in NS_KNOWN_TASKS:
        raise SystemExit("task %s is one newsets_gen.py knows: it takes the plain path (no ns_task:)" % task)
    if task is not None and named != [task]:
        raise SystemExit("--task %r differs from the hand-over task %r" % (named[0], task))
    if not IDENTITY_FILE.is_file():
        raise SystemExit("missing %s (the verifier is part of the same-layer identity)" % IDENTITY_FILE)
    sys.path.insert(0, str(NEWSETS))
    import newsets_gen as G
    import ns_positions as NP
    chain = [NP]
    target = NP
    if via in ("ns_task", "ns_h22"):
        import ns_task as NT
        if NT.G is not G or NT.NP is not NP:
            raise SystemExit("ns_task imported other newsets_gen / ns_positions modules")
        chain.insert(0, NT)
        target = NT
        if via == "ns_h22":
            import ns_h22 as NH
            if NH.G is not G or NH.NT is not NT:
                raise SystemExit("ns_h22 imported other newsets_gen / ns_task modules")
            chain.insert(0, NH)
            target = NH
    for mod in chain + [G]:
        if Path(mod.__file__).resolve().parent != NEWSETS.resolve():
            raise SystemExit("imported %s from %s, expected %s" % (mod.__name__, mod.__file__, NEWSETS))
    if NP.G is not G:
        raise SystemExit("ns_positions imported another newsets_gen module")
    plain_token = G.arm_token
    if plain_token("x:E1.w.p1+C1.w.m1") != "x--E1-w-p1-and-C1-w-m1":
        raise SystemExit("newsets_gen.arm_token is not the plain token (patched before this entry ran)")
    entry_sha = sha(ENTRY)
    base_id = {"protocol": SAMELAYER_PROTOCOL, "identity_module": file_rec(IDENTITY_FILE),
               "handover": file_rec(target.__file__), "chain": [file_rec(m.__file__) for m in chain[1:]],
               "generator": file_rec(G.__file__)}
    own_extra = {OWN_KEY: entry_sha, ID_KEY: base_id}

    def ns_identity(X, ctx, arm, descs, positions):
        if sha(ENTRY) != entry_sha:
            raise RuntimeError("the same-layer entry changed during execution")
        if positions != pos:
            raise SystemExit("planned positions %r differ from POS %r" % (positions, pos))
        if not same_layer_form(arm):
            raise SystemExit("arm %r is not a same-layer E-then-C arm" % arm)
        out = dict(base_id, entry={"file": ENTRY.name, "path": rel(ENTRY), "sha256": entry_sha},
                   engine=file_rec(X.__file__), positions=positions, pos_argument=pos, via=via, task=task,
                   prompts_extra_sha256=ctx.own_sha.get("prompts_extra"), parts=parts_summary(descs))
        for r in file_recs(out):
            if sha(ROOT / r["path"]) != r["sha256"]:
                raise RuntimeError("%s changed during execution" % r["path"])
        return out

    G._samelayer_plain_token = plain_token
    G._samelayer_ns_identity = ns_identity
    recompile(G, "condition_name", NS_TOKEN_OLD, NS_TOKEN_NEW, name="_samelayer_plain_token")
    recompile(G, "run_gen", NS_GEN_OLD, NS_GEN_NEW, name="_samelayer_ns_identity")
    G.load_models = load_models_no_layers
    G.argparse = strict_argparse(ns_validator)
    real_engine = G.engine

    def engine(m):
        X = real_engine(m)
        install(X, own_extra, entry_sha)
        print("[samelayer] same-layer E+C entry (%s); engine %s sha256 %s (unchanged file, verified); hands over to %s "
              "sha256 %s (chain %s; newsets_gen.py sha256 %s); verifier sha256 %s; this entry %s sha256 %s; positions %s" % (
                  SAMELAYER_PROTOCOL, X.__file__, sha(X.__file__), target.__file__, sha(target.__file__),
                  ", ".join("%s %s" % (r["file"], r["sha256"][:16]) for r in base_id["chain"]) or "-", sha(G.__file__),
                  sha(IDENTITY_FILE), ENTRY, entry_sha, pos), flush=True)
        return X

    G.engine = engine
    os.environ["NS_POS_TWO_WRITE"] = "1"
    print("[samelayer] NS_POS_TWO_WRITE=1 set for ns_positions.py (every arm of this entry has two writes); via %s%s" % (
        via, "" if task is None else " task " + task), flush=True)
    if via == "ns_positions":
        sys.argv = [NP.__file__, pos] + rest
    else:
        sys.argv = [target.__file__, task, pos] + rest
    target.main()


def main():
    if len(sys.argv) < 4 or sys.argv[1] not in ("tq", "ns") or sys.argv[2] not in ("gen", "prompt"):
        raise SystemExit(__doc__)
    which, pos, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    (main_tq if which == "tq" else main_ns)(pos, rest)


if __name__ == "__main__":
    main()
