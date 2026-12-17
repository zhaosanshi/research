"""Factorial controls on the cached runtime. The live groups stay fixed within each branch."""

from dev_io import Dev, parser, rd, save
from stream import cached


def main():
    a = parser().parse_args()
    d = Dev(a)
    cal = d.standard()
    primary = rd(a.out / (a.model + "_stream.json"))
    orig = rd(a.out / (a.model + "_probe.json"))
    result = {"sets": {}}
    ef, cf = d.ef, d.cf
    with d.g.torch.no_grad():
        for tag, rows in d.rows.items():
            qs = [z["question"] for z in rows]
            dest = result["sets"][tag] = {"ids": [z["id"] for z in rows], "arms": {}}
            for key, fe, fc in [
                ("kv_e", ef, 0.0),
                ("kv_c", 0.0, cf),
                ("kv_zero", 0.0, 0.0),
            ]:
                d.ef = fe
                d.cf = fc
                z = cached(d, qs, cal, False)
                dest["arms"][key] = z
                if a.smoke:
                    print(key, [(r["action"], r["text"][:47]) for r in z])
            if not a.smoke:
                assert (
                    orig["sets"][tag]["ids"]
                    == primary["sets"][tag]["ids"]
                    == dest["ids"]
                )
                joint = primary["sets"][tag]["arms"]["compact"]
                for key, z in dest["arms"].items():
                    expected = joint if key == "kv_e" else dest["arms"]["kv_zero"]
                    assert [r["action"] == "e" for r in z] == [
                        r["action"] == "e" for r in expected
                    ]
                    assert all(
                        r["ids"] == base["ids"]
                        for r, base in zip(z, expected, strict=True)
                        if r["action"] == "e"
                    )
                save(a.out / (a.model + "_factor.json"), result)
                print(a.model, tag, len(qs))
    result["complete"] = True
    if not a.smoke:
        save(a.out / (a.model + "_factor.json"), result)


if __name__ == "__main__":
    main()
