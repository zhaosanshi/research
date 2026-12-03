"""trivsel_nsgen_1203 -- executor (Claude Opus 5.5), 2026-12-03 Beijing. Entry for TriviaQA generation on the new
split "sel808" (bank Iteration_01/newsets/bank/triviaqa_bank_sel808_20261203.jsonl).

newsets_gen.py main() accepts --split tune|test|test2 only. This entry recompiles main() IN MEMORY with "sel808" added
to those three places (the same technique as ns_positions.recompile; the file newsets_gen.py is unchanged and its
sha256 is what the output contract records as script_sha256). Nothing else changes.
  trivsel_nsgen_1203.py plain <newsets_gen.py gen arguments>          no-write arms (x), as newsets_gen.py gen
  trivsel_nsgen_1203.py prompt <newsets_gen.py gen arguments>         write arms at the "prompt" rule, as
                                                                      ns_positions.py prompt gen (its patches unchanged)
Run with the model's own interpreter and -I from the project root, like newsets_gen.py / ns_positions.py.
"""
import hashlib
import inspect
import sys
from pathlib import Path

ROOT = Path("/workspace/Truth_Decoupling")
NS = ROOT / "Iteration_01/code/scripts/newsets"
sys.path.insert(0, str(NS))
import newsets_gen as G  # noqa: E402

OLD_SPLITS = '"test2"'
NEW_SPLITS = '"test2", "sel808"'
EXPECTED = 3      # --split choices, the export check, the gen check


def patch_main():
    fn = G.main
    lines, first = inspect.getsourcelines(fn)
    src = "".join(lines)
    if src.count(OLD_SPLITS) != EXPECTED:
        raise SystemExit("newsets_gen.main: expected %d occurrences of %s, found %d" % (EXPECTED, OLD_SPLITS, src.count(OLD_SPLITS)))
    exec(compile("\n" * (first - 1) + src.replace(OLD_SPLITS, NEW_SPLITS), G.__file__, "exec"), G.__dict__)
    if G.main is fn:
        raise SystemExit("recompiling newsets_gen.main changed nothing")


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("plain", "prompt") or sys.argv[2] != "gen":
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    patch_main()
    print("[trivsel] newsets_gen.py sha256 %s (unchanged file, main recompiled with split sel808); entry sha256 %s" % (
        hashlib.sha256(Path(G.__file__).read_bytes()).hexdigest()[:16], hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]), flush=True)
    if mode == "plain":
        arms = [a for a in sys.argv[3:]]
        if any(":" in a for a in arms if not a.startswith("--")):
            raise SystemExit("plain mode is for no-write arms only")
        sys.argv = [G.__file__] + sys.argv[2:]
        G.main()
    else:
        import ns_positions as NP      # its own patches; it calls G.main(), looked up at call time (the recompiled one)
        if NP.G is not G:
            raise SystemExit("ns_positions imported another newsets_gen module")
        sys.argv = [NP.__file__, "prompt"] + sys.argv[2:]
        NP.main()


if __name__ == "__main__":
    main()
