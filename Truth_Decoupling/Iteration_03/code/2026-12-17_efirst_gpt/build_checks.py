import json
from pathlib import Path

base = Path(__file__).resolve().parent


def read(p):
    return json.loads(Path(p).read_text())


data = read(base / "dev.json")["models"]
out = {}
for m, b in data.items():
    live = read(base / (m + "_live.json"))["cohorts"]
    p4 = read(base / (m + "_probe4.json"))
    weak = read(base / (m + "_weak.json"))
    out[m] = {}
    for t, bank in zip(["triv", "tq", "valid", "false"], b["banks"]):
        wk = {q: bool(v) for q, v, x, y in weak[t] if (x > y) == v}
        assert len(wk) == len(weak[t]) == sum(z["choice"] == "extra" for z in live[t])
        export = []
        assert len(p4[t]) == len(live[t]) == 60
        for xy, x4, y in zip(b["banks"][bank]["rows"], p4[t], live[t]):
            assert (
                xy[:2] == x4[1:3]
                and y["id"] == x4[0]
                and (y["id"] in wk) == (y["choice"] == "extra")
            )
            export.append([x4[3], x4[4], wk.get(y["id"])])
        out[m][bank] = export
(base / "checks.json").write_text(json.dumps(out, separators=(",", ":")))
