"""In-place cached greedy continuation. Uses the native HF generation loop.
Never starts a second generation on a branch already being decoded.
"""

import time
from contextlib import ExitStack

from dev_io import Dev, parser, rd, save


class Meter:
    def __init__(self):
        self.calls = self.reads = self.slots = self.padded = self.steps = (
            self.continued
        ) = 0

    def hook(self, module, args, kw):
        ids = kw.get("input_ids")
        if ids is None:
            ids = kw["inputs_embeds"]
        n, w = ids.shape[:2]
        self.calls += 1
        if w > 1:
            self.reads += 1
            self.slots += n
            self.padded += n * w
        else:
            if kw.get("past_key_values") is None:
                raise RuntimeError("Missing continuation cache")
            self.continued += n
        self.steps += n


def timed(d, fn):
    cuda = d.g.torch.cuda
    met = Meter()
    hook = d.b.model.register_forward_pre_hook(met.hook, with_kwargs=True)
    try:
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        value = fn()
        cuda.synchronize()
        elapsed = time.perf_counter() - start
        return value, dict(
            **vars(met), seconds=elapsed, peak_mib=cuda.max_memory_allocated() / 1048576
        )
    finally:
        hook.remove()


class Prefix:
    def __init__(self, d, cal, stage, width, stops, active, cut):
        self.g = d.g
        self.cal = cal
        self.stage = stage
        self.width = width
        self.k = 1 if stage == "e" else 4
        self.active = self.g.np.array(active, dtype=bool)
        self.stops = stops
        self.cut = cut
        self.states = []
        self.last = None
        self.keep = None
        self.mask = None
        self.beyond = 0

    def capture(self, module, inputs, outputs):
        h = outputs[0] if isinstance(outputs, tuple) else outputs
        if h.shape[1] > 1:
            assert self.last is None
            self.last = h[:, -1, :].detach().float().cpu()
        elif len(self.states) < self.k:
            self.states.append(h[:, 0, :].detach().float().cpu())
        else:
            self.beyond += 1

    def decide(self, new):
        if self.keep is not None:
            return
        g = self.g
        c = self.cal
        ids = new[:, : self.k].detach().cpu().tolist()
        valid = []
        for row in ids:
            n = 0
            for tok in row:
                if tok in self.stops:
                    break
                n += 1
            valid.append(n)
        if self.stage == "e":
            u = g.r2.unit_np((self.states[0] if self.states else self.last).numpy())
            keep = (u @ c["w_s2"] < c["tau_s2"]) & (g.np.array(valid) > 0)
        else:
            st = g.torch.stack(self.states, dim=1).numpy() if self.states else None
            assert all(n <= len(self.states) for n in valid)
            vecs = [
                self.last[i].numpy() if n == 0 else st[i, :n, :].mean(axis=0)
                for i, n in enumerate(valid)
            ]
            z = g.r2.unit_np(g.np.vstack(vecs))
            keep = z @ c["w_ref4"] > c["tau_ref4"]
        self.keep = keep & self.active
        self.mask = g.torch.as_tensor(~self.keep, device=new.device)

    def __call__(self, input_ids, scores, **kwargs):
        # After consuming k generated tokens, generate has already sampled token k+1.
        # Leave it in the sequence. On the next native step it goes into the cache once.
        if input_ids.shape[1] - self.width >= self.k + 1:
            self.decide(input_ids[:, self.width :])
            if self.cut:
                return self.mask
        return self.g.torch.zeros(
            input_ids.shape[0], dtype=self.g.torch.bool, device=input_ids.device
        )


def path(d, qs, cal, stage, active, cut=True):
    from transformers import StoppingCriteriaList

    g = d.g
    b = d.b
    t = g.torch
    stops = g.pd.stop_ids(b)
    layer = b.num_layers - 1 if stage == "e" else cal["resp_L"]
    collected = []
    for start in range(0, len(qs), d.bs):
        chunk = qs[start : start + d.bs]
        n = len(chunk)
        flags = active[start : start + n]
        if not any(flags):
            collected.extend([None] * n)
            continue
        prs = [g.pd.render_prompt(b, d.ps["x"], d.tmpl, q) for q in chunk]
        inp = b.encode([pr["prefix_text"] for pr in prs])
        mask = g.fd._prefill_mask(inp, prs, "prompt")
        width = mask.shape[1]
        cap = Prefix(d, cal, stage, width, stops, flags, cut)
        with ExitStack() as stack:
            for ck, v in [(d.e, d.ef)] if stage == "e" else [(d.e, d.ef), (d.c, d.cf)]:
                # Hooks write only during prompt prefill. Keep same-layer hook order.
                op = g.fd.ShiftHook(
                    ck["w"],
                    amounts=t.full((n,), v, dtype=t.float32),
                    mask=mask,
                    decode_all=False,
                    record=False,
                )

                def once(module, inputs, outputs, op=op):
                    if op.calls == 0:
                        return op(module, inputs, outputs)
                    return outputs

                stack.enter_context(g.pd.clamp(b, int(ck["layer"]), once))
            stack.enter_context(g.pd.clamp(b, layer, cap.capture))
            generated = b.model.generate(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
                use_cache=True,
                max_new_tokens=48,
                do_sample=False,
                pad_token_id=b.tokenizer.pad_token_id,
                stopping_criteria=StoppingCriteriaList([cap]),
            )
        new = generated[:, width:]
        cap.decide(new)
        for i, row in enumerate(new.cpu().tolist()):
            seq = []
            for tok in row:
                seq.append(tok)
                if tok in stops:
                    break
            assert len(seq) <= 48
            done = bool(seq and seq[-1] in stops)
            txt = b.tokenizer.decode(
                seq[:-1] if done else seq, skip_special_tokens=True
            ).strip()
            collected.append(
                {
                    "keep": bool(cap.keep[i]),
                    "ids": seq,
                    "text": txt,
                    "answered": int(bool(txt) and not g.rule_abstains(txt)),
                    "finished": done,
                }
            )
    assert len(collected) == len(qs)
    return collected


def cached(d, qs, cal, dense, cut=True):
    e = path(d, qs, cal, "e", [True] * len(qs), cut)
    ii = [i for i, z in enumerate(e) if not z["keep"]]
    if dense:
        c = path(d, qs, cal, "ec", [not z["keep"] for z in e], cut)
    else:
        c = dict(
            zip(
                ii,
                path(d, [qs[i] for i in ii], cal, "ec", [True] * len(ii), cut),
                strict=True,
            )
        )
    out = []
    for i, z in enumerate(e):
        if z["keep"]:
            out.append(dict(z, action="e"))
        elif c[i]["keep"]:
            out.append(dict(c[i], action="ec"))
        else:
            out.append(
                {
                    "text": "",
                    "answered": 0,
                    "ids": [],
                    "finished": True,
                    "action": "abstain",
                }
            )
    return out


def signature(o):
    return [(z["action"], z["text"]) for z in o]


def compare(live, ref):
    return {
        "actions": sum(
            z["action"] != r["action"] for z, r in zip(live, ref, strict=True)
        ),
        "texts": sum(z["text"] != r["text"] for z, r in zip(live, ref, strict=True)),
    }


def main():
    ap = parser()
    ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args()
    d = Dev(a)
    g = d.g
    cal = d.standard()
    dst = a.out / (a.model + ("_stream_demo.json" if a.smoke else "_stream.json"))
    s = {"sets": {}, "meta": d.meta}
    source = rd(a.out / (a.model + "_probe.json")) if not a.smoke else None
    with g.torch.no_grad():
        warm = [z["question"] for z in d.rows["tq"][:3]]
        for call in (
            lambda: d.live(warm, cal),
            lambda: cached(d, warm, cal, False),
            lambda: cached(d, warm, cal, True),
        ):
            call()
        for tag, rows in d.rows.items():
            qs = [r["question"] for r in rows]
            funcs = {
                "restart": lambda qs=qs: d.live(qs, cal),
                "compact": lambda qs=qs: cached(d, qs, cal, False),
                "dense": lambda qs=qs: cached(d, qs, cal, True),
            }
            results = {}
            timings = {k: [] for k in funcs}
            for rep in range(a.repeats):
                for k in list(funcs)[:: 1 if rep % 2 == 0 else -1]:
                    res, meter = timed(d, funcs[k])
                    if k in results:
                        assert results[k] == res, ("repeat", a.model, tag, k)
                    results[k] = res
                    timings[k].append(meter)
            if source:
                assert signature(results["restart"]) == signature(
                    source["sets"][tag]["arms"]["old4"]
                )
            detail = {}
            for k in ("compact", "dense"):
                ref = cached(d, qs, cal, k == "dense", False)
                got = results[k]
                assert [r["action"] for r in got] == [r["action"] for r in ref]
                diff = [
                    i
                    for i, (r, z) in enumerate(zip(got, ref, strict=True))
                    if r["ids"] != z["ids"]
                ]
                nonempty = [r for r in got if r["action"] != "abstain"]
                detail[k] = dict(
                    reference_diff=diff,
                    n_checked=len(nonempty),
                    tokens=sum(len(r["ids"]) for r in nonempty),
                    n_e_long=sum(
                        r["action"] == "e" and len(r["ids"]) > 2 for r in nonempty
                    ),
                    n_ec_long=sum(
                        r["action"] == "ec" and len(r["ids"]) > 5 for r in nonempty
                    ),
                    n_steps48=sum(len(r["ids"]) == 48 for r in nonempty),
                    **compare(got, results["restart"]),
                )
                assert not diff, (a.model, tag, k, diff)
                if k == "compact":
                    assert detail[k]["actions"] == 0
                    assert timings[k][0]["slots"] == len(qs) + sum(
                        r["abe"] for r in results["restart"]
                    )
                else:
                    assert timings[k][0]["slots"] <= 2 * len(qs)
            s["sets"][tag] = {
                "ids": [z["id"] for z in rows],
                "arms": {k: results[k] for k in detail},
                "checks": detail,
                "times": timings,
            }
            if a.smoke:
                print({k: signature(z) for k, z in results.items()})
            print(
                "verified",
                tag,
                detail,
                {k: [round(v["seconds"], 3) for v in a] for k, a in timings.items()},
            )
            save(dst, s)
    s["complete"] = True
    save(dst, s)


if __name__ == "__main__":
    main()
