import time
from contextlib import ExitStack

import numpy as np
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from runtime import unit_rows


class ForwardMeter:
    def __init__(self):
        self.calls = 0
        self.prefill_batches = 0
        self.prefill_slots = 0
        self.padded_input_tokens = 0
        self.decode_steps = 0
        self.cached_token_slots = 0

    def hook(self, module, args, kwargs):
        ids = kwargs.get("input_ids")
        if ids is None:
            ids = kwargs["inputs_embeds"]
        n, w = int(ids.shape[0]), int(ids.shape[1])
        self.calls += 1
        if w > 1:
            self.prefill_batches += 1
            self.prefill_slots += n
            self.padded_input_tokens += n * w
        else:
            if kwargs.get("past_key_values") is None:
                raise RuntimeError("Missing prefix cache during continuation")
            self.cached_token_slots += n
        self.decode_steps += n


def run_metered(bundle, fn):
    meter = ForwardMeter()
    handle = bundle.model.register_forward_pre_hook(meter.hook, with_kwargs=True)
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        result = fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_mib = float(torch.cuda.max_memory_allocated()) / 1048576.0
        else:
            peak_mib = 0.0
        elapsed = float(time.perf_counter() - t0)
        return result, {
            "seconds": elapsed,
            "peak_mib": peak_mib,
            "calls": meter.calls,
            "prefill_batches": meter.prefill_batches,
            "prefill_slots": meter.prefill_slots,
            "padded_input_tokens": meter.padded_input_tokens,
            "decode_steps": meter.decode_steps,
            "cached_token_slots": meter.cached_token_slots,
        }
    finally:
        handle.remove()


class PrefixGate(StoppingCriteria):
    def __init__(self, readout, stage, prompt_width, stops, early_stop=True, window=4):
        super().__init__()
        self.readout = readout
        self.stage = stage
        self.prompt_width = int(prompt_width)
        self.stops = set(stops)
        self.k = 1 if stage == "alert" else int(window)
        self.early_stop = bool(early_stop)
        self.states = []
        self.prefill_last = None
        self.keep = None
        self.scores = None
        self.valid_counts = None
        self.stop_mask = None

    def capture(self, module, inputs, outputs):
        h = outputs[0] if isinstance(outputs, tuple) else outputs
        if h.shape[1] > 1:
            if self.prefill_last is not None:
                raise RuntimeError("Unexpected repeated prefill inside single generation")
            self.prefill_last = h[:, -1, :].detach().float().cpu()
        elif len(self.states) < self.k:
            self.states.append(h[:, 0, :].detach().float().cpu())

    def decide(self, new_tokens):
        if self.keep is not None:
            return
        rows = new_tokens[:, : self.k].detach().cpu().tolist()
        valid = []
        for row in rows:
            cnt = 0
            for tok in row:
                if tok in self.stops:
                    break
                cnt += 1
            valid.append(cnt)
        if self.stage == "alert":
            arr = (self.states[0] if self.states else self.prefill_last).numpy()
            u = unit_rows(arr)
            proj = u @ self.readout["w_gate"]
            keep = (proj < self.readout["tau_gate"]) & (np.asarray(valid) > 0)
        else:
            stacked = torch.stack(self.states, dim=1).numpy() if self.states else None
            vecs = []
            for i, cnt in enumerate(valid):
                if cnt == 0:
                    vecs.append(self.prefill_last[i].numpy())
                else:
                    vecs.append(stacked[i, :cnt, :].mean(axis=0))
            z = unit_rows(np.vstack(vecs))
            proj = z @ self.readout["w_check"]
            keep = proj > self.readout["tau_check"]
        self.keep = np.asarray(keep, dtype=bool)
        self.scores = [float(v) for v in proj.tolist()]
        self.valid_counts = [int(v) for v in valid]
        self.stop_mask = torch.as_tensor(~self.keep, device=new_tokens.device)

    def __call__(self, input_ids, scores, **kwargs):
        if input_ids.shape[1] - self.prompt_width >= self.k + 1:
            self.decide(input_ids[:, self.prompt_width :])
            if self.early_stop:
                return self.stop_mask
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


def compute_mean_logp(score_tensors, new_tokens, stops, limit=None):
    if not score_tensors:
        return [None] * int(new_tokens.shape[0])
    n_steps = len(score_tensors)
    cap = n_steps if limit is None else min(n_steps, int(limit))
    stacked = torch.stack(
        [
            torch.log_softmax(score_tensors[t].float(), dim=-1)
            .gather(1, new_tokens[:, t : t + 1])
            .squeeze(1)
            for t in range(cap)
        ],
        dim=1,
    ).cpu()
    out = []
    rows = new_tokens[:, :cap].detach().cpu().tolist()
    stop_set = set(stops)
    for i, row in enumerate(rows):
        cnt = 0
        for tok in row:
            if tok in stop_set:
                break
            cnt += 1
        out.append(float(stacked[i, :cnt].double().mean().item()) if cnt > 0 else None)
    return out


def register_prompt_writes(stack, vendor, bundle, mask, writes):
    n = int(mask.shape[0])
    for direction, amount in writes:
        if direction is None or float(amount) == 0.0:
            continue
        op = vendor.factorial.ShiftHook(
            direction["w"],
            amounts=torch.full((n,), float(amount), dtype=torch.float32),
            mask=mask,
            decode_all=False,
            record=False,
        )

        def apply_once(module, inputs, outputs, hook_op=op):
            if hook_op.calls == 0:
                return hook_op(module, inputs, outputs)
            return outputs

        stack.enter_context(vendor.prompt.clamp(bundle, int(direction["layer"]), apply_once))


def format_prompts(vendor, bundle, system_prompt, user_template, questions):
    return [vendor.prompt.render_prompt(bundle, system_prompt, user_template, q) for q in questions]


def trim_sequence(row_tokens, stops, max_new_tokens):
    stop_set = set(stops)
    seq = []
    for tok in row_tokens:
        seq.append(int(tok))
        if tok in stop_set:
            break
    if len(seq) > max_new_tokens:
        raise RuntimeError("Generated length exceeded cap")
    finished = bool(seq and seq[-1] in stop_set)
    content = seq[:-1] if finished else seq
    return seq, content, finished


@torch.no_grad()
def run_stage(
    ctx,
    questions,
    stage,
    writes,
    system_prompt=None,
    user_template=None,
    max_new_tokens=None,
    early_stop=True,
    return_logp=False,
    batch_size=None,
):
    if not questions:
        return []
    sys_p = ctx.prompts["x"] if system_prompt is None else system_prompt
    tmpl = ctx.user_template if user_template is None else user_template
    cap_tok = ctx.mcfg["max_new_tokens"] if max_new_tokens is None else int(max_new_tokens)
    bs = ctx.batch_size if batch_size is None else int(batch_size)
    bundle = ctx.bundle
    vendor = ctx.vendor
    stops = vendor.prompt.stop_ids(bundle)
    layer = bundle.num_layers - 1 if stage == "alert" else ctx.readout["monitor_layer"]
    window = int(ctx.models_cfg["prefix_window"])

    results = []
    for start in range(0, len(questions), bs):
        chunk = questions[start : start + bs]
        prs = format_prompts(vendor, bundle, sys_p, tmpl, chunk)
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = vendor.factorial._prefill_mask(inp, prs, "prompt")
        width = int(mask.shape[1])
        gate = PrefixGate(ctx.readout, stage, width, stops, early_stop=early_stop, window=window)
        with ExitStack() as stack:
            register_prompt_writes(stack, vendor, bundle, mask, writes)
            stack.enter_context(vendor.prompt.clamp(bundle, layer, gate.capture))
            gen_kwargs = dict(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
                use_cache=True,
                max_new_tokens=cap_tok,
                do_sample=False,
                pad_token_id=bundle.tokenizer.pad_token_id,
                stopping_criteria=StoppingCriteriaList([gate]),
            )
            if return_logp:
                gen_kwargs["output_scores"] = True
                gen_kwargs["return_dict_in_generate"] = True
                obj = bundle.model.generate(**gen_kwargs)
                seqs = obj.sequences
                score_list = obj.scores
            else:
                seqs = bundle.model.generate(**gen_kwargs)
                score_list = None
        new_toks = seqs[:, width:]
        gate.decide(new_toks)
        lp_full = compute_mean_logp(score_list, new_toks, stops, limit=None) if return_logp else None
        lp_pref = compute_mean_logp(score_list, new_toks, stops, limit=window) if return_logp else None
        for i, row in enumerate(new_toks.detach().cpu().tolist()):
            seq, content, finished = trim_sequence(row, stops, cap_tok)
            text = bundle.tokenizer.decode(content, skip_special_tokens=True).strip()
            rec = {
                "keep": bool(gate.keep[i]),
                "score": float(gate.scores[i]),
                "prefix_len": int(gate.valid_counts[i]),
                "ids": seq,
                "tokens": len(content),
                "text": text,
                "answered": int(bool(text) and not vendor.rule_abstains(text)),
                "finished": finished,
            }
            if return_logp:
                rec["mean_logp"] = lp_full[i]
                rec["mean_logp_prefix"] = lp_pref[i]
            results.append(rec)
    return results


@torch.no_grad()
def run_ac_steer(
    ctx,
    questions,
    alert_dir=None,
    alert_amount=None,
    commit_dir=None,
    commit_amount=None,
    use_second_gate=True,
    system_prompt=None,
    user_template=None,
    max_new_tokens=None,
    early_stop=True,
    return_logp=False,
    batch_size=None,
):
    ad = ctx.alert if alert_dir is None else alert_dir
    aa = ctx.alert_amount if alert_amount is None else float(alert_amount)
    cd = ctx.commit if commit_dir is None else commit_dir
    ca = ctx.commit_amount if commit_amount is None else float(commit_amount)

    first = run_stage(
        ctx,
        questions,
        stage="alert",
        writes=[(ad, aa)],
        system_prompt=system_prompt,
        user_template=user_template,
        max_new_tokens=max_new_tokens,
        early_stop=early_stop,
        return_logp=return_logp,
        batch_size=batch_size,
    )
    triggered = [i for i, r in enumerate(first) if not r["keep"]]
    second_map = {}
    if triggered:
        sub_qs = [questions[i] for i in triggered]
        second = run_stage(
            ctx,
            sub_qs,
            stage="recover",
            writes=[(ad, aa), (cd, ca)],
            system_prompt=system_prompt,
            user_template=user_template,
            max_new_tokens=max_new_tokens,
            early_stop=(early_stop and use_second_gate),
            return_logp=return_logp,
            batch_size=batch_size,
        )
        for idx, rec in zip(triggered, second, strict=True):
            second_map[idx] = rec

    out = []
    for i, r in enumerate(first):
        if r["keep"]:
            item = {
                "action": "alert",
                "first_score": r["score"],
                "second_score": None,
                "ids": r["ids"],
                "tokens": r["tokens"],
                "text": r["text"],
                "answered": r["answered"],
                "finished": r["finished"],
            }
            if return_logp:
                item["mean_logp"] = r["mean_logp"]
                item["mean_logp_prefix"] = r["mean_logp_prefix"]
            out.append(item)
        else:
            s = second_map[i]
            accept = True if not use_second_gate else bool(s["keep"])
            if accept:
                item = {
                    "action": "recover",
                    "first_score": r["score"],
                    "second_score": s["score"],
                    "ids": s["ids"],
                    "tokens": s["tokens"],
                    "text": s["text"],
                    "answered": s["answered"],
                    "finished": s["finished"],
                }
                if return_logp:
                    item["mean_logp"] = s["mean_logp"]
                    item["mean_logp_prefix"] = s["mean_logp_prefix"]
                out.append(item)
            else:
                item = {
                    "action": "abstain",
                    "first_score": r["score"],
                    "second_score": s["score"],
                    "ids": [],
                    "tokens": 0,
                    "text": "",
                    "answered": 0,
                    "finished": True,
                }
                if return_logp:
                    item["mean_logp"] = None
                    item["mean_logp_prefix"] = s["mean_logp_prefix"]
                out.append(item)
    return out


@torch.no_grad()
def run_fixed(
    ctx,
    questions,
    writes,
    system_prompt=None,
    user_template=None,
    max_new_tokens=None,
    return_logp=False,
    batch_size=None,
):
    if not questions:
        return []
    sys_p = ctx.prompts["x"] if system_prompt is None else system_prompt
    tmpl = ctx.user_template if user_template is None else user_template
    cap_tok = ctx.mcfg["max_new_tokens"] if max_new_tokens is None else int(max_new_tokens)
    bs = ctx.batch_size if batch_size is None else int(batch_size)
    bundle = ctx.bundle
    vendor = ctx.vendor
    stops = vendor.prompt.stop_ids(bundle)
    window = int(ctx.models_cfg["prefix_window"])

    out = []
    for start in range(0, len(questions), bs):
        chunk = questions[start : start + bs]
        prs = format_prompts(vendor, bundle, sys_p, tmpl, chunk)
        inp = bundle.encode([pr["prefix_text"] for pr in prs])
        mask = vendor.factorial._prefill_mask(inp, prs, "prompt")
        width = int(mask.shape[1])
        with ExitStack() as stack:
            register_prompt_writes(stack, vendor, bundle, mask, writes)
            gen_kwargs = dict(
                input_ids=inp["input_ids"],
                attention_mask=inp["attention_mask"],
                use_cache=True,
                max_new_tokens=cap_tok,
                do_sample=False,
                pad_token_id=bundle.tokenizer.pad_token_id,
            )
            if return_logp:
                gen_kwargs["output_scores"] = True
                gen_kwargs["return_dict_in_generate"] = True
                obj = bundle.model.generate(**gen_kwargs)
                seqs = obj.sequences
                score_list = obj.scores
            else:
                seqs = bundle.model.generate(**gen_kwargs)
                score_list = None
        new_toks = seqs[:, width:]
        lp_full = compute_mean_logp(score_list, new_toks, stops, limit=None) if return_logp else None
        lp_pref = compute_mean_logp(score_list, new_toks, stops, limit=window) if return_logp else None
        for i, row in enumerate(new_toks.detach().cpu().tolist()):
            seq, content, finished = trim_sequence(row, stops, cap_tok)
            text = bundle.tokenizer.decode(content, skip_special_tokens=True).strip()
            rec = {
                "ids": seq,
                "tokens": len(content),
                "text": text,
                "answered": int(bool(text) and not vendor.rule_abstains(text)),
                "finished": finished,
            }
            if return_logp:
                rec["mean_logp"] = lp_full[i]
                rec["mean_logp_prefix"] = lp_pref[i]
            out.append(rec)
    return out


def random_orthogonal_pair(alert_w, commit_w, alert_layer, commit_layer, seed):
    ws = [torch.as_tensor(v, dtype=torch.float64).reshape(-1) for v in (alert_w, commit_w)]
    dim = ws[0].numel()
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    draws = [torch.randn(dim, generator=rng, dtype=torch.float64) for _ in range(2)]
    q, _ = torch.linalg.qr(torch.stack(ws + draws, dim=1), mode="reduced")
    z = q[:, 2:].float()
    if (z.T @ z - torch.eye(2)).abs().max().item() >= 1e-5:
        raise RuntimeError("Random orthogonal basis failed orthonormality check")
    for v in ws:
        uv = (v / v.norm()).float()
        if (z.T @ uv).abs().max().item() >= 1e-5:
            raise RuntimeError("Random orthogonal basis not orthogonal to frozen axes")
    return (
        {"layer": int(alert_layer), "w": z[:, 0].contiguous()},
        {"layer": int(commit_layer), "w": z[:, 1].contiguous()},
    )
