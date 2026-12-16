"""End-to-end development run of the two-position selector.
Two short probes, then one chosen decode at original batch size. No scores or archived answer text used in route().
"""

from contextlib import ExitStack

import torch
from prefix import args, base, fd, inputs, load, observe, pd, scale, summarize
from rules import route


@torch.no_grad()
def main():
    b, groups, cfg, ident, ck, _, c, n, cal, _prev_sha = load()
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
            u = observe(b, inp, mask, chunk, cfg, ck, "unit", cal)
            pr = summarize(x, u, stops, cal)
            decisions = [
                route({"cf": q["cf"], "p1": q["p1"], "c": q["c"], "pr": {"unit": z}})
                for q, z in zip(chunk, pr, strict=True)
            ]
            use_e = torch.tensor([a != "x" for a in decisions], device=mask.device)
            use_c = torch.tensor([a == "ec" for a in decisions], device=mask.device)
            amp = scale(chunk, "unit", float(cfg["e_strength"])) * float(ck["gap"])
            effort = -torch.tensor(
                [q["p1"] * q["c"] for q in chunk], dtype=torch.float32
            ) * (float(cfg["c_strength"]) * float(c["gap"]))
            with ExitStack() as stack:
                for who, vec, amounts in [(use_e, ck, amp), (use_c, c, effort)]:
                    if who.any():
                        gate = mask & who[:, None]
                        assert gate.any(1).equal(who)
                        stack.enter_context(
                            pd.clamp(
                                b,
                                vec["layer"],
                                fd.ShiftHook(
                                    vec["w"],
                                    amounts=amounts,
                                    mask=gate,
                                    decode_all=False,
                                    record=False,
                                ),
                            )
                        )
                _, tokens = pd.greedy_generate(b, inp, 48)
            for j, q in enumerate(chunk):
                ids, done, _ = pd._cut_new_tokens(tokens[j][mask.shape[1] :], stops)
                text = b.tokenizer.decode(ids, skip_special_tokens=True).strip()
                recs.append(
                    {
                        "id": q["id"],
                        "route": decisions[j],
                        "text": text,
                        "answered": int(bool(text) and not base.rule_abstains(text)),
                        "tokens": len(ids),
                        "finished": bool(done),
                    }
                )
            if args.smoke:
                print(decisions, [r["answered"] for r in recs])
        out["groups"][tag] = recs
        print("done", args.model, tag, len(recs), flush=True)
    out["complete"] = not args.smoke
    base.save_json(
        args.out / (args.model + ("_try.json" if args.smoke else "_selected.json")), out
    )


if __name__ == "__main__":
    main()
