# -*- coding: utf-8 -*-
"""Same-layer entry (executor, Claude Opus 5.5, 2026-12-02): two writes at ONE layer, E then C, for the fourth row of
the four-row method. Kept apart from every different-layer and single-write run: those go through the usual entries
(e44_positions.py / e44_positions2.py / ns_positions.py, unchanged) and never load this file. NOT REVIEWED YET.

The engine scripts/e44_eval_extra.py is loaded UNCHANGED (its sha256 must be ENGINE_SHA256, else this entry stops) and
gets these in-memory changes in this process only (install()):
  1. parse_arm: the layer rule is replaced (source replacement, exactly one match) so that it accepts ONLY
     <base>:E<L>.<kind>.<p|m><s>+C<L>.<kind>.<p|m><s> - two writes, one layer, E first, no rand part - and refuses every
     other arm (single writes, two different layers, C then E, E+E, C+C, any rand part). For the accepted forms the
     parse result is that of the reverted 11-29 engine edit (unit test diag/test_same_layer_split_1202.py, part e).
  2. generate_two: the guard is replaced (exactly one match) so that it takes ONLY two writes at one layer. Its body is
     the engine's: two independent fd.ShiftHook objects on that layer, registered E first, so E fires first and C is
     added to the state E already moved; each adds its fixed amount * unit direction at the same positions = the sum
     of the two writes, up to one extra rounding of the residual dtype (bf16) between the two additions (GPT 11-30).
     Masks, positions and the decode rule are those of the engine and of the entry this file hands over to.
  3. Context.own_sha gets the key "samelayer_entry" = sha256 of this file (still_current checks it, then runs the
     engine's own check on the other keys), so every generation contract, every acceptance record and every export
     made here names this entry, and the engine's export refuses to mix these files with files of the usual entries
     ("made by different versions").
  4. Context.selfcheck_path gets the suffix "-samelayer": the acceptance record of a same-layer pair is its own file,
     never an old record (and require_selfcheck demands the same own_sha, i.e. a record made by this entry).
Then it hands over, unchanged, to
  tq  scripts/review_checks/e44_positions2.py of the code copy (TruthfulQA; selfcheck / generate / export; test split
      through e44_split_test.py as e44_positions2.py does). The usual single-write TruthfulQA entry e44_positions.py
      refuses two-write arms, so its two-write extension e44_positions2.py (which imports it) is the hand-over target.
  ns  Iteration_01/code/scripts/newsets/ns_positions.py (other sets; gen only; NS_POS_TWO_WRITE=1 is set here, since
      every arm of this entry has two writes). Like the usual ns path, no acceptance record is read here.
Every arm given must be a same-layer E-then-C arm without rand (checked before anything loads); --bases is refused;
export needs --gen with the same-layer generation file names. Write position rule = the POS argument (gen | prompt).

usage
  TruthfulQA (host; from the code copy's root, the model's own interpreter, as q9e9_gen_1202.sh dmodel does; W =
  /workspace/Truth_Decoupling, CODE = the model's code copy, e.g. code_ff_explore_20261113b, PYM its python):
    docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models \
      -e TD_DATA_DIR=$W/code/data/processed -e CUDA_VISIBLE_DEVICES=$CARD -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
      -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=$W/$CODE -w $W/$CODE truth_dec $PYM \
      $W/Iteration_01/code/scripts/review_checks/e44_samelayer.py tq prompt selfcheck <engine arguments> \
      --first-batches 1 --arms x:E9.w.p2.5+C9.w.m1
    ... e44_samelayer.py tq prompt generate <engine arguments> --arms x:E9.w.p2.5+C9.w.m1 [more same-layer arms]
    ... e44_samelayer.py tq prompt export <engine arguments> --gen <same-layer gen file names> --name <stem>
    (<engine arguments> = --source-run ... --run-dir ... --e-on E2 --c-run-dir ... --c-e-on E2 --split tune|test
     --batch-size 8 --max-new-tokens 48 --max-target-tokens 24 --seed 42, as eng() in q9e9_gen_1202.sh)
  other sets (host; from the project root with -I, as q9e9_gen_1202.sh droot does):
    docker exec -u 1000:1001 -e HOME=$W/hf_cache -e HF_HOME=$W/hf_cache -e TD_MODEL_ROOT=$W/models -e HF_HUB_OFFLINE=1 \
      -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=$CARD -w $W truth_dec $PYM -I \
      Iteration_01/code/scripts/review_checks/e44_samelayer.py ns prompt gen --models CFG --model NAME --task gsm8k \
      --items PARQUET --ids IDS --max-new-tokens 1024 --batch-size 8 --out OUTDIR --arms neutral:E9.w.p2.5+C9.w.m1
"""
import hashlib
import inspect
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENTRY = Path(__file__).resolve()
ENGINE_SHA256 = "4438a282d3e0c12c396e688e65daa2172297fc9a43fd407dd4b3e340869cab18"
PART_PATTERN = r"^(?P<fam>[EC])(?P<layer>\d+)\.(?P<kind>w|md|mdg|wpar|wperp|rand)\.(?P<sign>[pm])(?P<beta>\d+(?:\.\d+)?)$"
PART_RE = re.compile(PART_PATTERN)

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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_layer_form(arm):
    """True for <base>:E<L>.<kind>.<p|m><s>+C<L>.<kind>.<p|m><s> with one layer and no rand part (grammar of the engine)."""
    if arm.count(":") != 1:
        return False
    ms = [PART_RE.match(t) for t in arm.split(":")[1].split("+")]
    if len(ms) != 2 or not all(ms):
        return False
    a, b = ms
    return int(a["layer"]) == int(b["layer"]) and (a["fam"], b["fam"]) == ("E", "C") and "rand" not in (a["kind"], b["kind"])


def recompile(module, func_name, old, new, marker):
    """One function of a module with OLD replaced by NEW (exactly one occurrence, same line count), compiled in the
    module's namespace; the fresh function must carry MARKER among its constants."""
    fn = getattr(module, func_name)
    lines, first = inspect.getsourcelines(fn)
    src = "".join(lines)
    if src.count(old) != 1:
        raise SystemExit("%s.%s: expected exactly one occurrence of the replaced lines, found %d" % (module.__name__, func_name, src.count(old)))
    if old.count("\n") != new.count("\n"):
        raise SystemExit("replacement changes the line count")
    exec(compile("\n" * (first - 1) + src.replace(old, new), module.__file__, "exec"), module.__dict__)
    fresh = getattr(module, func_name)
    if fresh is fn or marker not in inspect.unwrap(fresh).__code__.co_consts:     # generate_two is wrapped by torch.no_grad
        raise SystemExit("recompiling %s.%s did not install the same-layer rule" % (module.__name__, func_name))
    if (inspect.unwrap(fn) is fn) != (inspect.unwrap(fresh) is fresh):
        raise SystemExit("recompiling %s.%s lost or added a decorator" % (module.__name__, func_name))
    print("[samelayer] recompiled %s.%s (source sha256 %s -> %s)" % (
        module.__name__, func_name, hashlib.sha256(src.encode()).hexdigest()[:12],
        hashlib.sha256(src.replace(old, new).encode()).hexdigest()[:12]), flush=True)


def install(Y, entry_sha=None):
    """Apply changes 1-4 to the engine module object Y (in memory only). Refuses an engine file whose sha256 is not
    ENGINE_SHA256. Idempotent for the same entry sha."""
    entry_sha = entry_sha or sha(ENTRY)
    done = getattr(Y, "_samelayer_entry", None)
    if done is not None:
        if done != entry_sha:
            raise SystemExit("engine module already patched by another version of the same-layer entry")
        return Y
    got = sha(Y.__file__)
    if got != ENGINE_SHA256:
        raise SystemExit("engine %s has sha256 %s, not the original %s: refusing (the same-layer entry patches only the "
                         "unchanged engine)" % (Y.__file__, got, ENGINE_SHA256))
    if Y.PART_RE.pattern != PART_PATTERN:
        raise SystemExit("engine arm grammar differs from this entry's copy")
    recompile(Y, "parse_arm", PARSE_OLD, PARSE_NEW, PARSE_MSG)
    recompile(Y, "generate_two", TWO_OLD, TWO_NEW, TWO_MSG)
    C = Y.Context
    orig_init, orig_still, orig_path = C.__init__, C.still_current, C.selfcheck_path

    def __init__(self, args):
        orig_init(self, args)
        self.own_sha = dict(self.own_sha, **{OWN_KEY: entry_sha})

    def still_current(self):
        if self.own_sha.get(OWN_KEY) != entry_sha or sha(ENTRY) != entry_sha:
            raise RuntimeError("the same-layer entry changed during execution")
        kept = self.own_sha
        self.own_sha = {k: v for k, v in kept.items() if k != OWN_KEY}
        try:
            orig_still(self)
        finally:
            self.own_sha = kept

    def selfcheck_path(self, descs):
        path = orig_path(self, descs)
        return path.with_name("%s-samelayer%s" % (path.stem, path.suffix))

    C.__init__, C.still_current, C.selfcheck_path = __init__, still_current, selfcheck_path
    # post-install sanity on the grammar
    for arm, ok in (("x:E1.w.p1+C1.w.m1", True), ("x:E1.w.p1+C2.w.m1", False), ("x:E1.w.p1", False)):
        try:
            Y.parse_arm(arm, {"x": ""})
            good = ok
        except SystemExit:
            good = not ok
        if not good:
            raise SystemExit("installed parse_arm does not behave as the same-layer rule on %s" % arm)
    Y._samelayer_entry = entry_sha
    return Y


def opt_values(rest, name):
    """Values after option NAME (until the next --option); None when the option is absent."""
    out, on, seen = [], False, False
    for a in rest:
        if a == name:
            on, seen = True, True
        elif a.startswith("--"):
            on = False
            if a.startswith(name + "="):
                raise SystemExit("give %s VALUE ... (not %s=)" % (name, name))
        elif on:
            out.append(a)
    return out if seen else None


def check_arms(rest, phase):
    arms = opt_values(rest, "--arms") or []
    if opt_values(rest, "--bases") is not None or any(a.startswith("--bases=") for a in rest):
        raise SystemExit("--bases (no-write prompt controls) goes through the usual entries, not the same-layer entry")
    if phase == "export":
        if arms:
            raise SystemExit("export takes --gen file names, not --arms")
        if not opt_values(rest, "--gen"):
            raise SystemExit("export through the same-layer entry needs --gen with the same-layer generation file names")
        return
    bad = [a for a in arms if not same_layer_form(a)]
    if not arms or bad:
        raise SystemExit("the same-layer entry takes only same-layer E-then-C arms without rand (refused: %s); every "
                         "other arm goes through the usual entries" % (bad or "no --arms"))


def main_tq(pos, rest):
    code = Path.cwd().resolve()
    scripts, checks = code / "scripts", code / "scripts" / "review_checks"
    for f in (scripts / "e44_eval_extra.py", checks / "e44_positions2.py", checks / "e44_positions.py", checks / "e44_split_test.py"):
        if not f.is_file():
            raise SystemExit("tq runs from a code copy's root (missing %s)" % f)
    if not rest or rest[0] not in ("selfcheck", "generate", "export"):
        raise SystemExit("tq phase must be selfcheck, generate or export")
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
    install(Y)
    print("[samelayer] same-layer E+C entry; engine %s sha256 %s (unchanged file, verified); hands over to %s sha256 %s "
          "(imports e44_positions.py sha256 %s; e44_split_test.py sha256 %s); this entry %s sha256 %s" % (
              Y.__file__, sha(Y.__file__), P2.__file__, sha(P2.__file__), sha(P2.P.__file__), sha(S.__file__), ENTRY, sha(ENTRY)), flush=True)
    sys.argv = [P2.__file__, pos] + rest
    P2.main()


def main_ns(pos, rest):
    if not rest or rest[0] != "gen":
        raise SystemExit("ns phase must be gen")
    check_arms(rest, "gen")
    newsets = HERE.parent / "newsets"
    sys.path.insert(0, str(newsets))
    import ns_positions as N
    if Path(N.__file__).resolve().parent != newsets:
        raise SystemExit("imported ns_positions from %s, expected %s" % (N.__file__, newsets))
    G = N.G
    real_engine = G.engine

    def engine(m):
        X = real_engine(m)
        install(X)
        print("[samelayer] same-layer E+C entry; engine %s sha256 %s (unchanged file, verified); hands over to %s sha256 %s "
              "(newsets_gen.py sha256 %s); this entry %s sha256 %s" % (
                  X.__file__, sha(X.__file__), N.__file__, sha(N.__file__), sha(G.__file__), ENTRY, sha(ENTRY)), flush=True)
        return X

    G.engine = engine
    os.environ["NS_POS_TWO_WRITE"] = "1"
    print("[samelayer] NS_POS_TWO_WRITE=1 set for ns_positions.py (every arm of this entry has two writes)", flush=True)
    sys.argv = [N.__file__, pos] + rest
    N.main()


def main():
    if len(sys.argv) < 4 or sys.argv[1] not in ("tq", "ns") or sys.argv[2] not in ("gen", "prompt"):
        raise SystemExit(__doc__)
    which, pos, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    (main_tq if which == "tq" else main_ns)(pos, rest)


if __name__ == "__main__":
    main()
