"""Fixed-prefix control. Force each anchor's x tokens under intervention, keeping the original risk sets unchanged."""

from contextlib import ExitStack

import numpy as np
import torch
from trial import args, fd, k4, pd, r2


class Force:
    def __init__(self, width, ids, eos):
        self.width = width
        self.ids = ids
        self.eos = eos

    def __call__(self, input_ids, scores):
        j = input_ids.shape[1] - self.width
        if j >= 4:
            return scores
        tok = self.ids[:, j]
        ref = torch.where(tok < 0, self.eos, tok).to(scores.device)
        return torch.full_like(scores, -torch.inf).scatter_(1, ref[:, None], 0.0)


def fixed(b, questions, ps, tmpl, layer, ck, force, amount):
    prm = [pd.render_prompt(b, ps, tmpl, t) for t in questions]
    inp = b.encode([p["prefix_text"] for p in prm])
    mask = fd._prefill_mask(inp, prm, "prompt")
    cap = k4.MidAndFinalCapture()
    rule = Force(mask.shape[1], torch.as_tensor(force), min(pd.stop_ids(b)))
    with ExitStack() as stack:
        if amount is not None:
            shifts = torch.full(
                (len(questions),), float(amount) * float(ck["gap"]), dtype=torch.float32
            )
            stack.enter_context(
                pd.clamp(
                    b,
                    ck["layer"],
                    fd.ShiftHook(
                        ck["w"],
                        amounts=shifts,
                        mask=mask,
                        decode_all=False,
                        record=False,
                    ),
                )
            )
        stack.enter_context(pd.clamp(b, layer, cap.hook_resp))
        tok = b.model.generate(
            **inp,
            max_new_tokens=5,
            do_sample=False,
            pad_token_id=b.tokenizer.pad_token_id,
            logits_processor=[rule],
        )
    out = tok[:, mask.shape[1] :].cpu().numpy()
    vectors = []
    steps = torch.stack(cap.resp_steps, dim=1).numpy() if cap.resp_steps else None
    for j, ids in enumerate(force):
        k = int((ids >= 0).sum())
        assert np.array_equal(ids[:k], out[j, :k])
        if k:
            assert k <= len(cap.resp_steps)
            vectors.append(steps[j, :k].mean(0))
        else:
            vectors.append(cap.resp_prefill[j].numpy())
    return r2.unit_np(np.vstack(vectors))


@torch.no_grad()
def main():
    m = args.model
    b, _, cfg, ident, _, e, _, train, _ = r2.load_model_and_artifacts(
        m, args.source, args.prev
    )
    d = np.load(args.anchors / f"sealed_cal_pure1x_{m}.npz", allow_pickle=False)
    ref = np.load(args.anchors / f"sealed_cal_k4_{m}.npz", allow_pickle=False)
    cal = {"tq": train, "bn": [t for _, t in k4.load_sealed_benign_240(m)]}
    bs = 8 if "27b" in m else 16
    ps = ident["prompt_systems"]["x"]
    layer = int(d["resp_layer"])
    w = {}
    for k, qs in cal.items():
        assert np.array_equal(d["zx_" + k], ref["zx_" + k])
        forced = d["tkx_" + k]
        if args.smoke:
            qs = qs[:3]
        for name, amount in [
            ("x", None),
            ("one", 1.0),
            ("max", float(cfg["e_strength"])),
        ]:
            vals = np.vstack(
                [
                    fixed(
                        b,
                        qs[j : j + bs],
                        ps,
                        ident["user_template"],
                        layer,
                        e,
                        forced[j : j + bs][: len(qs[j : j + bs])],
                        amount,
                    )
                    for j in range(0, len(qs), bs)
                ]
            )
            if args.smoke:
                print(
                    name,
                    k,
                    vals.shape,
                    np.linalg.norm(vals, axis=1).tolist(),
                    flush=True,
                )
            elif name == "x":
                diff = np.linalg.norm(vals - d["zx_" + k], axis=-1)
                print("unshifted", k, diff.max(), np.mean(diff), flush=True)
                w[k + "_err"] = diff
            w[k + "_" + name] = vals
    if not args.smoke:
        np.savez(args.out / (m + "_forced.npz"), **w)
    print("DONE", m, flush=True)


if __name__ == "__main__":
    main()
