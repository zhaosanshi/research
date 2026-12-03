"""trivsel_replay_cmp_1203 -- executor (Claude Opus 5.5), 2026-12-03. Compare a first-batch replay (TriviaQA tune,
8 rows) of each arm with the archived 192-tune file of the same model and arm: every row must be byte-identical
(json.dumps of the whole row, sort_keys) and the write parts (family, layer, kind, beta, direction sha) equal.
usage (host or container, project root): python3 trivsel_replay_cmp_1203.py MODEL REPLAY_DIR ARM...
"""
import json
import sys
from pathlib import Path

ARCH_DIRS = ["Iteration_01/newsets/gen/triviaqa/{m}/tune", "Iteration_01/newsets/efull_1201/triviaqa/{m}/tune",
             "Iteration_01/newsets/efull_1201/triviaqa_q9e9c/{m}/tune", "Iteration_01/newsets/efull_1201/triviaqa_q27c/{m}/tune"]


def tok(arm):
    return arm.replace(":", "--").replace("+", "-and-").replace(".", "-")


def parts(c):
    return [{k: p.get(k) for k in ("family", "layer", "kind", "beta", "direction_file_sha256")} for p in c["parts"]]


def main():
    m, rd, arms = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    bad = 0
    for arm in arms:
        name = tok(arm) + ("-at-prompt" if ":" in arm else "") + ".json"
        arch = [Path(d.format(m=m)) / name for d in ARCH_DIRS if (Path(d.format(m=m)) / name).is_file()]
        reps = [p for p in rd.glob("s*.%s" % name) if json.loads(p.read_bytes())["contract"]["arm"] == arm]
        if len(arch) != 1 or len(reps) != 1:
            print("REPLAY %s: archive files %s, replay files %s -> FAIL" % (arm, arch, reps)); bad += 1; continue
        a = json.loads(arch[0].read_bytes()); r = json.loads(reps[0].read_bytes())
        ra, rr = a["rows"][:len(r["rows"])], r["rows"]
        same = sum(json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True) for x, y in zip(ra, rr))
        pe = parts(a["contract"]) == parts(r["contract"])
        ok = same == len(rr) == 8 and pe and [x["id"] for x in ra] == [y["id"] for y in rr]
        print("REPLAY %s: %d / %d rows identical, parts equal %s, archive %s (script %s), replay script %s, dir sha %s -> %s" % (
            arm, same, len(rr), pe, arch[0], a.get("script_sha256", "")[:12], r.get("script_sha256", "")[:12],
            [p["direction_file_sha256"][:16] for p in r["contract"]["parts"]], "OK" if ok else "FAIL"))
        bad += not ok
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
