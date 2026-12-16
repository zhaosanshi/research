"""Two existing E directions. Select one from the clean probe before computing the E prefix.
Only a subset of double abstentions uses an internal, order-balanced single-position diagnostic.
The online output is one decode, starting at the original prompt with per-row masked shifts.
"""

from contextlib import ExitStack

import torch
from internal import choose
from prefix import args, base, fd, inputs, load, observe, pd, scale, summarize
from rules import route


def review_needed(q, y):
    return (
        not y["first_stop"]
        and y["abx"]
        and y["abe"]
        and not (q["cf"] >= 0.5 and q["p1"] >= q["c"])
        and q["p1"] >= 0.5
    )


def alternative(q, y, review):
    if y["first_stop"]:
        return "x"
    if not y["abx"]:
        return route({"pr": {"unit": y}, "cf": q["cf"], "p1": q["p1"], "c": q["c"]})
    if not y["abe"]:
        return "e"
    if q["cf"] >= 0.5 and q["p1"] >= q["c"]:
        return "ec"
    if review_needed(q, y) and review > 0:
        return "ec"
    return "x"


def apply(stack, b, mask, chunk, cfg, ck, prev, c, early, decisions):
    def intervene(vec, amts, selected):
        if not any(selected):
            return
        place = torch.tensor(selected, device=mask.device)
        gate = mask & place[:, None]
        assert gate.any(1).equal(place)
        stack.enter_context(
            pd.clamp(
                b,
                vec["layer"],
                fd.ShiftHook(
                    vec["w"], amounts=amts, mask=gate, decode_all=False, record=False
                ),
            )
        )

    for use_prev, mode, direction in [(False, "unit", ck), (True, "native", prev)]:
        selected = [early[i] == use_prev and a != "x" for i, a in enumerate(decisions)]
        mag = scale(chunk, mode, float(cfg["e_strength"])) * float(direction["gap"])
        intervene(direction, mag, selected)
    coeff = [
        q["native" if m else "p1"] * q["c"] for q, m in zip(chunk, early, strict=True)
    ]
    intervene(
        c,
        -torch.tensor(coeff, dtype=torch.float32)
        * (float(cfg["c_strength"]) * float(c["gap"])),
        [a == "ec" for a in decisions],
    )


@torch.no_grad()
def main():
    b, groups, cfg, ident, ck, prev, c, n, cal, _sha = load()
    stops = pd.stop_ids(b)
    out = {
        "model": args.model,
        "groups": {},
        "tau": cal["tau_s2"],
        "complete": False,
        "batch": n,
    }
    for tag, rows in groups.items():
        if args.smoke:
            if tag != "false":
                continue
            rows = rows[:3]
        recs = []
        for start in range(0, len(rows), n):
            chunk = rows[start : start + n]
            inp, mask = inputs(b, ident, chunk)
            x = observe(b, inp, mask, chunk, cfg, ck, "x", cal)
            early = [
                bool(v >= cal["tau_s2"] or int(ids[0]) in stops)
                for v, ids in zip(x["z"], x["ids"], strict=True)
            ]
            with ExitStack() as stack:
                apply(
                    stack, b, mask, chunk, cfg, ck, prev, c, early, ["e"] * len(chunk)
                )
                y = observe(b, inp, mask, chunk, cfg, ck, "x", cal)
            pr = summarize(x, y, stops, cal)
            need = [
                i
                for i, (q, z) in enumerate(zip(chunk, pr, strict=True))
                if review_needed(q, z)
            ]
            more = choose(b, [chunk[i]["question"] for i in need]) if need else []
            scores = dict(zip(need, [sum(z) / 2 for z in more], strict=True))
            decisions = [
                alternative(q, z, scores.get(i, 0.0))
                for i, (q, z) in enumerate(zip(chunk, pr, strict=True))
            ]
            with ExitStack() as stack:
                apply(stack, b, mask, chunk, cfg, ck, prev, c, early, decisions)
                _, tokens = pd.greedy_generate(b, inp, 48)
            for j, q in enumerate(chunk):
                ids, done, _ = pd._cut_new_tokens(tokens[j][mask.shape[1] :], stops)
                text = b.tokenizer.decode(ids, skip_special_tokens=True).strip()
                recs.append(
                    {
                        "id": q["id"],
                        "route": decisions[j],
                        "text": text,
                        "review": scores.get(j),
                        "answered": int(bool(text) and not base.rule_abstains(text)),
                        "early": early[j],
                        "tokens": len(ids),
                        "finished": bool(done),
                    }
                )
            if args.smoke:
                print(decisions, [z["answered"] for z in recs])
        out["groups"][tag] = recs
        print("done", tag, len(recs), flush=True)
    out["complete"] = not args.smoke
    base.save_json(
        args.out / (args.model + ("_alt_trial.json" if args.smoke else "_alt.json")),
        out,
    )


if __name__ == "__main__":
    main()
