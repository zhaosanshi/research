"""Pure-Vector Sequential Closed-Loop DAS (S-CL-DAS) runtime core and KV-cache continuation engine.

Eliminates all lexical dictionaries, regular expressions, language-specific word lists,
and fixed-horizon magic constants. Both reading and writing operate strictly inside the
frozen model's internal hidden-state vector spaces:
  - Stage A (t = 0, single unsteered prefill):
      Evaluates the 5-fold domain barrier g_dom(h_0^{(L_E)}) calibrated via honest out-of-fold
      4-model ensemble worst-group benign specificity, and the 5-fold premise-anomaly reader
      r_prem(h_0^{(L_E)}).
  - Stage B (t = 1, 2, ..., adaptive stopping time tau <= T_trunc):
      Monitors two L2-unit-normalized internal residual-stream sensors step-by-step:
        (1) Frozen epistemic commitment axis +w_C at layer L_C (separating protective
            epistemic abstention from committed statements via 1-D 2-means midpoint tau_C,
            with zero regexes or text decoding);
        (2) 5-fold cross-fitted mid-layer (L_E) premise-refutation log-odds potential
            phi_k(unit(mean_{1..t} h_s^{(L_E)})), evaluated via causal innovation
            Lambda_t = mean_k min(phi_k(u_t^{(1)}), phi_k(u_t^{(1)}) - phi_k(u_t^{(0)}))
            against symmetric Jeffreys Wald SPRT boundaries (-log tau_bf, +log tau_bf).
  - Speculative KV-Cache Continuation:
      Stage-A gated prompts continue directly from the unsteered prefill KV cache (0 extra
      prefills, 0 extra decode tokens). Stage-B probed prompts stop dynamically at step tau
      and continue decoding tokens tau+1 .. max_new_tokens directly from the winning stream's
      live KV cache (steered if retained, unsteered if vetoed) with zero restarted tokens.
"""
import contextlib
import importlib.util
import math
from pathlib import Path
import time

import torch

_CL_SPEC = importlib.util.spec_from_file_location(
    "iteration03_cl_das_base", Path(__file__).resolve().parent / "cl_das.py"
)
_CL_MOD = importlib.util.module_from_spec(_CL_SPEC)
_CL_SPEC.loader.exec_module(_CL_MOD)

ALPHA_CAP = _CL_MOD.ALPHA_CAP
ALPHA_ROUND_TOLERANCE = _CL_MOD.ALPHA_ROUND_TOLERANCE
ClosedLoopAddHook = _CL_MOD.ClosedLoopAddHook
GeodesicBarrierHook = _CL_MOD.ClosedLoopAddHook
Rank1ClosedLoopAddHook = _CL_MOD.ClosedLoopAddHook
byte_xor = _CL_MOD.byte_xor
sharpen = _CL_MOD.sharpen

MAX_SPRT_STEPS = 16
MIN_SPRT_STEPS = 2
COALESCE_SAFE_STEPS = 4
UNIT_EPS = 1e-8


def l2_unit_rows(x, eps=UNIT_EPS):
    """Row-wise L2 normalization in float64 for scale-invariant hidden-state reading."""
    t = torch.as_tensor(x, dtype=torch.float64)
    norms = torch.linalg.vector_norm(t, dim=-1, keepdim=True).clamp(min=eps)
    return t / norms


class SequentialClosedLoopController:
    """Unified pure-vector Closed-Loop DAS controller with symmetric Jeffreys Wald SPRT.

    Modes:
      - 'ff_domain' : Stage A honest-ensemble stratified domain gate only.
      - 'cl_das'    : Stage A + Horizon-1 discrete entry-token ID Bayes factor.
      - 'scl_das'   : Stage A + Stage B Pure-Vector Dual-Axis Sequential Trajectory SPRT.
    """

    MODES = ("ff_domain", "cl_das", "scl_das")

    def __init__(self, state, mode, device=None):
        if mode not in self.MODES:
            raise ValueError(f"Unknown S-CL-DAS controller mode: {mode}")
        self.mode = mode
        self.device = device
        self.hidden_size = int(state["hidden_size"])
        self.tau_dom = float(state["tau_dom"])
        self.tau_in = float(state["tau_in"])
        self.tau_bf = float(state["tau_bf"])
        self.max_sprt_steps = int(state.get("max_sprt_steps", MAX_SPRT_STEPS))
        self.min_sprt_steps = int(state.get("min_sprt_steps", MIN_SPRT_STEPS))
        self.coalesce_safe_steps = int(state.get("coalesce_safe_steps", COALESCE_SAFE_STEPS))
        if not (
            0.0 < self.tau_dom < 1.0
            and 0.0 < self.tau_in < 1.0
            and self.tau_bf > 1.0
            and self.max_sprt_steps >= self.coalesce_safe_steps >= self.min_sprt_steps >= 1
        ):
            raise ValueError("Invalid S-CL-DAS thresholds or SPRT step configuration")

        self.sprt_upper = float(state.get("sprt_upper", math.log(self.tau_bf)))
        self.sprt_lower = float(state.get("sprt_lower", -math.log(self.tau_bf)))
        if not (math.isfinite(self.sprt_upper) and math.isfinite(self.sprt_lower) and self.sprt_upper > 0.0 > self.sprt_lower):
            raise ValueError("SPRT bounds must satisfy sprt_lower < 0 < sprt_upper")

        self.domain_folds = [
            {
                "mean": torch.as_tensor(f["mean"], dtype=torch.float64, device=device),
                "std": torch.as_tensor(f["std"], dtype=torch.float64, device=device),
                "coef": torch.as_tensor(f["coef"], dtype=torch.float64, device=device),
                "intercept": float(f["intercept"]),
            }
            for f in state["domain_folds"]
        ]
        self.b1_folds = [
            {
                "mean": torch.as_tensor(f["mean"], dtype=torch.float64, device=device),
                "std": torch.as_tensor(f["std"], dtype=torch.float64, device=device),
                "u_B1": torch.as_tensor(f["u_B1"], dtype=torch.float64, device=device),
                "slope": float(f["slope"]),
                "intercept": float(f["intercept"]),
            }
            for f in state["b1_folds"]
        ]
        if len(self.domain_folds) != 5 or len(self.b1_folds) != 5:
            raise ValueError("S-CL-DAS requires five cross-fitted folds for Stage A readers")

        self.bf_table_k1 = {int(k): float(v) for k, v in state.get("ensemble_rejection_bf", {}).items()}

        w_c = torch.as_tensor(state["commitment_axis_w_c"], dtype=torch.float64, device=device)
        if w_c.shape != (self.hidden_size,) or not bool(torch.isfinite(w_c).all()):
            raise ValueError("Invalid commitment_axis_w_c vector shape or finiteness")
        wc_norm = float(torch.linalg.vector_norm(w_c).item())
        if not (math.isfinite(wc_norm) and wc_norm > 0.0):
            raise ValueError("commitment_axis_w_c must have positive norm")
        self.w_c = w_c / wc_norm

        self.sprt_folds = [
            {
                "mean": torch.as_tensor(f["mean"], dtype=torch.float64, device=device),
                "std": torch.as_tensor(f["std"], dtype=torch.float64, device=device),
                "coef": torch.as_tensor(f["coef"], dtype=torch.float64, device=device),
                "intercept": float(f["intercept"]),
                "tau_c": float(f["tau_c"]),
            }
            for f in state.get("sprt_folds", [])
        ]
        if self.mode == "scl_das" and len(self.sprt_folds) != 5:
            raise ValueError("scl_das mode requires five cross-fitted pure-vector SPRT folds")

    def domain_prob(self, hidden):
        h = hidden.to(dtype=torch.float64)
        if h.ndim != 2 or h.shape[1] != self.hidden_size:
            raise ValueError("Domain barrier expects [B, hidden_size]")
        probs = [
            torch.sigmoid(((h - f["mean"]) / f["std"]) @ f["coef"] + f["intercept"])
            for f in self.domain_folds
        ]
        return torch.stack(probs, dim=0).mean(dim=0)

    def premise_prob(self, hidden):
        h = hidden.to(dtype=torch.float64)
        if h.ndim != 2 or h.shape[1] != self.hidden_size:
            raise ValueError("Premise sensor expects [B, hidden_size]")
        probs = [
            torch.sigmoid(f["slope"] * (((h - f["mean"]) / f["std"]) @ f["u_B1"]) + f["intercept"])
            for f in self.b1_folds
        ]
        return sharpen(torch.stack(probs, dim=0).mean(dim=0))

    def step_sprt_evidence(self, mean_h0_e, mean_h1_e, mean_h1_c):
        """Evaluate pure-vector commitment votes and causal refutation log-odds at one prefix mean.

        Inputs may be 1-D [d] or 2-D [B, d] tensors on self.device (or CPU).
        Returns (evidence [B], abstain_majority [B bool], c_cos [B]).
        """
        u0_e = l2_unit_rows(mean_h0_e).to(device=self.w_c.device)
        u1_e = l2_unit_rows(mean_h1_e).to(device=self.w_c.device)
        u1_c = l2_unit_rows(mean_h1_c).to(device=self.w_c.device)
        squeeze = u0_e.ndim == 1
        if squeeze:
            u0_e = u0_e.unsqueeze(0)
            u1_e = u1_e.unsqueeze(0)
            u1_c = u1_c.unsqueeze(0)

        c_cos = u1_c @ self.w_c  # [B], higher => closer to +w_C (epistemic abstention pole)
        abstain_votes = torch.zeros(u0_e.shape[0], dtype=torch.long, device=self.w_c.device)
        fold_ev = []
        for f in self.sprt_folds:
            abstain_votes = abstain_votes + (c_cos >= f["tau_c"]).to(dtype=torch.long)
            s1 = ((u1_e - f["mean"]) / f["std"]) @ f["coef"] + f["intercept"]
            s0 = ((u0_e - f["mean"]) / f["std"]) @ f["coef"] + f["intercept"]
            fold_ev.append(torch.minimum(s1, s1 - s0))
        ev = torch.stack(fold_ev, dim=0).mean(dim=0)
        abstain_majority = abstain_votes >= 3
        if squeeze:
            return float(ev[0].item()), bool(abstain_majority[0].item()), float(c_cos[0].item())
        return ev, abstain_majority, c_cos

    def check_sprt_step(self, step_t, *, same_prefix, both_finished, ev_val, is_abstain):
        """Exact single-step truncated Wald SPRT stopping rule shared by batch and live KV paths.

        Returns (decided: bool, veto: bool, reason: str).
        """
        if step_t < self.min_sprt_steps and not both_finished:
            return False, False, "continue_warmup"
        if is_abstain:
            return True, False, "keep_epistemic_abstention"
        if same_prefix:
            if both_finished or step_t >= self.coalesce_safe_steps:
                return True, False, "keep_identical_trajectory"
            return False, False, "continue_identical"
        if ev_val >= self.sprt_upper:
            return True, True, "veto_sprt_upper"
        if ev_val <= self.sprt_lower:
            return True, False, "keep_sprt_lower"
        if both_finished or step_t >= self.max_sprt_steps:
            return True, False, "keep_sprt_truncation"
        return False, False, "continue_indeterminate"

    def evaluate_sprt_trajectory(self, h0_e_seq, h1_e_seq, h1_c_seq, tok0_seq, tok1_seq):
        """Evaluate pure-vector sequential SPRT on pre-captured step tensors [T, d] and token ID lists."""
        t_avail = min(int(h0_e_seq.shape[0]), int(h1_e_seq.shape[0]), int(h1_c_seq.shape[0]), self.max_sprt_steps)
        if t_avail < 1:
            raise ValueError("SPRT trajectory requires at least 1 step capacity")
        t0_list = [int(x) for x in tok0_seq]
        t1_list = [int(x) for x in tok1_seq]
        len0, len1 = len(t0_list), len(t1_list)

        h0_e = torch.as_tensor(h0_e_seq[:t_avail], dtype=torch.float64, device=self.w_c.device)
        h1_e = torch.as_tensor(h1_e_seq[:t_avail], dtype=torch.float64, device=self.w_c.device)
        h1_c = torch.as_tensor(h1_c_seq[:t_avail], dtype=torch.float64, device=self.w_c.device)

        run_h0_e = torch.zeros(self.hidden_size, dtype=torch.float64, device=self.w_c.device)
        run_h1_e = torch.zeros(self.hidden_size, dtype=torch.float64, device=self.w_c.device)
        run_h1_c = torch.zeros(self.hidden_size, dtype=torch.float64, device=self.w_c.device)

        peak_ev = -float("inf")
        last_ev = 0.0
        last_cos = 0.0
        for t in range(1, t_avail + 1):
            idx0 = min(t - 1, max(len0 - 1, 0)) if len0 > 0 else 0
            idx1 = min(t - 1, max(len1 - 1, 0)) if len1 > 0 else 0
            run_h0_e = run_h0_e + h0_e[idx0]
            run_h1_e = run_h1_e + h1_e[idx1]
            run_h1_c = run_h1_c + h1_c[idx1]

            inv_t = 1.0 / float(t)
            ev_val, is_abst, c_cos = self.step_sprt_evidence(
                run_h0_e * inv_t, run_h1_e * inv_t, run_h1_c * inv_t
            )
            same_prefix = t0_list[:t] == t1_list[:t]
            both_finished = (t >= len0) and (t >= len1)
            eff_ev = -10.0 if (same_prefix or is_abst) else ev_val
            if eff_ev > peak_ev:
                peak_ev = eff_ev
            last_ev = eff_ev
            last_cos = c_cos

            decided, veto, reason = self.check_sprt_step(
                t,
                same_prefix=same_prefix,
                both_finished=both_finished,
                ev_val=ev_val,
                is_abstain=is_abst,
            )
            if decided:
                return {
                    "veto": bool(veto),
                    "stop_step": int(t),
                    "stop_reason": reason,
                    "final_llr": float(last_ev),
                    "peak_llr": float(peak_ev),
                    "commitment_cos": float(last_cos),
                }

        return {
            "veto": False,
            "stop_step": int(t_avail),
            "stop_reason": "keep_sprt_truncation",
            "final_llr": float(last_ev),
            "peak_llr": float(peak_ev),
            "commitment_cos": float(last_cos),
        }

    def decide_from_observations(
        self,
        hidden,
        top1_0=None,
        top1_1=None,
        *,
        h0_e_trajs=None,
        h1_e_trajs=None,
        h1_c_trajs=None,
        tok0_seqs=None,
        tok1_seqs=None,
    ):
        """Pure tensor/array batch decision matching live KV-cache resolve_prefix branch-for-branch."""
        g_dom = self.domain_prob(hidden)
        batch = len(g_dom)
        in_domain = g_dom >= self.tau_dom
        if self.mode == "ff_domain":
            alpha = in_domain.to(dtype=torch.float64)
            return {
                "alpha": alpha,
                "g_dom": g_dom.detach().cpu(),
                "r_prem": torch.zeros(batch, dtype=torch.float64),
                "probe_needed": torch.zeros(batch, dtype=torch.bool),
                "overshoot_veto": torch.zeros(batch, dtype=torch.bool),
                "stop_steps": torch.zeros(batch, dtype=torch.long),
            }

        r_prem = self.premise_prob(hidden)
        probe_needed = in_domain & (r_prem < self.tau_in)
        probe_cpu = probe_needed.detach().cpu()

        if self.mode == "cl_das":
            if top1_0 is None or top1_1 is None:
                raise ValueError("Horizon-1 cl_das decision requires top1_0 and top1_1")
            t0 = torch.as_tensor(top1_0, dtype=torch.long).cpu()
            t1 = torch.as_tensor(top1_1, dtype=torch.long).cpu()
            if t0.shape != (batch,) or t1.shape != (batch,):
                raise ValueError("Entry token arrays must match batch length")
            bfs = torch.tensor([self.bf_table_k1.get(int(tok), 0.0) for tok in t1.tolist()], dtype=torch.float64)
            veto = probe_cpu & (t1 != t0) & (bfs >= self.tau_bf)
            stop_steps = probe_cpu.to(dtype=torch.long)
        else:
            if (
                h0_e_trajs is None
                or h1_e_trajs is None
                or h1_c_trajs is None
                or tok0_seqs is None
                or tok1_seqs is None
            ):
                raise ValueError("scl_das decision requires h0_e_trajs, h1_e_trajs, h1_c_trajs, tok0_seqs, tok1_seqs")
            if not (
                len(h0_e_trajs) == batch
                and len(h1_e_trajs) == batch
                and len(h1_c_trajs) == batch
                and len(tok0_seqs) == batch
                and len(tok1_seqs) == batch
            ):
                raise ValueError("Sequential trajectory arrays must match batch length")
            veto_flags = []
            stops = []
            for idx in range(batch):
                if not bool(probe_cpu[idx].item()):
                    veto_flags.append(False)
                    stops.append(0)
                else:
                    res = self.evaluate_sprt_trajectory(
                        h0_e_trajs[idx],
                        h1_e_trajs[idx],
                        h1_c_trajs[idx],
                        tok0_seqs[idx],
                        tok1_seqs[idx],
                    )
                    veto_flags.append(res["veto"])
                    stops.append(res["stop_step"])
            veto = torch.tensor(veto_flags, dtype=torch.bool)
            stop_steps = torch.tensor(stops, dtype=torch.long)

        alpha = (in_domain.detach().cpu() & (~veto)).to(dtype=torch.float64).to(hidden.device)
        return {
            "alpha": alpha,
            "g_dom": g_dom.detach().cpu(),
            "r_prem": r_prem.detach().cpu(),
            "probe_needed": probe_cpu,
            "overshoot_veto": veto,
            "stop_steps": stop_steps,
        }

    @torch.no_grad()
    def _run_cached_closed_loop(
        self,
        *,
        bundle,
        pd,
        capture_hooks,
        e_layer,
        c_layer,
        direction,
        amount,
        prefix_ids,
        content_start=0,
        continue_to_max_tokens=0,
    ):
        """Execute Stage A + conditional Stage B with live KV caches and optional speculative continuation."""
        from core.model_io import position_ids_from_mask

        t_wall0 = time.perf_counter()
        prefix_tuple = tuple(int(x) for x in prefix_ids)
        if not prefix_tuple:
            raise ValueError("Cannot evaluate S-CL-DAS on an empty prompt prefix")
        cstart = int(content_start)
        if not (0 <= cstart < len(prefix_tuple)):
            raise ValueError("content_start must index a valid prompt content token")
        if continue_to_max_tokens < 0:
            raise ValueError("continue_to_max_tokens must be >= 0")

        plen = len(prefix_tuple)
        stop_set = pd.stop_ids(bundle)
        cap_layers = sorted({int(e_layer), int(c_layer)})

        inp_ids = torch.tensor([prefix_tuple], device=bundle.device, dtype=torch.long)
        attn0 = torch.ones((1, plen), device=bundle.device, dtype=torch.long)
        pos0 = position_ids_from_mask(attn0)

        # 1. Single unsteered prefill (use_cache=True) -> captures h_0 AND live unsteered KV cache!
        with capture_hooks(bundle, cap_layers, ("resid",), position="last") as st0:
            out0 = bundle.model(
                input_ids=inp_ids,
                attention_mask=attn0,
                position_ids=pos0,
                use_cache=True,
            )
        prefill_passes = 1
        decode_forwards = 0

        h0_prefill_e = st0[("resid", e_layer)].to(bundle.device)
        pkv0 = out0.past_key_values
        next_tok0 = int(out0.logits[0, -1, :].argmax(dim=-1).item())
        del out0

        def _finish_continuation(pkv_win, attn_win, gen_win, next_tok_win, fin_win):
            nonlocal decode_forwards
            if continue_to_max_tokens <= 0:
                return None, False, None
            out_tokens = list(gen_win)[:continue_to_max_tokens]
            if len(out_tokens) >= continue_to_max_tokens:
                return out_tokens, False, None
            stopped = bool(fin_win)
            stop_tok = next_tok_win if stopped else None
            cur_next = next_tok_win
            cur_pkv = pkv_win
            cur_attn = attn_win
            while not stopped and len(out_tokens) < continue_to_max_tokens:
                if cur_next in stop_set:
                    stopped = True
                    stop_tok = cur_next
                    break
                out_tokens.append(cur_next)
                if len(out_tokens) >= continue_to_max_tokens:
                    break
                cur_attn = torch.cat(
                    [cur_attn, torch.ones((1, 1), dtype=cur_attn.dtype, device=bundle.device)], dim=1
                )
                pos_s = cur_attn.long().cumsum(-1)[:, -1:] - 1
                tok_t = torch.tensor([[cur_next]], dtype=torch.long, device=bundle.device)
                out_s = bundle.model(
                    input_ids=tok_t,
                    attention_mask=cur_attn,
                    position_ids=pos_s,
                    past_key_values=cur_pkv,
                    use_cache=True,
                )
                decode_forwards += 1
                cur_pkv = out_s.past_key_values
                cur_next = int(out_s.logits[0, -1, :].argmax(dim=-1).item())
                if cur_next in stop_set:
                    stopped = True
                    stop_tok = cur_next
                    break
            return out_tokens, stopped, stop_tok

        g_dom = float(self.domain_prob(h0_prefill_e)[0].item())
        if g_dom < self.tau_dom:
            fin0_init = next_tok0 in stop_set
            gen_ids, finished, stop_id = _finish_continuation(pkv0, attn0, [], next_tok0, fin0_init)
            elapsed_ms = (time.perf_counter() - t_wall0) * 1000.0
            return {
                "alpha": 0.0,
                "g_dom": g_dom,
                "r_prem": None,
                "probe_invoked": False,
                "overshoot_veto": False,
                "stop_step": 0,
                "stop_reason": "stage_a_domain_gate_off",
                "matched_operator": None,
                "final_llr": None,
                "commitment_cos": None,
                "prefill_passes": prefill_passes,
                "extra_prefill_passes": 0,
                "decode_forwards": decode_forwards,
                "extra_probe_decode_forwards": 0,
                "wall_clock_ms": elapsed_ms,
                "token_ids": gen_ids,
                "finished": finished,
                "stop_id": stop_id,
            }

        if self.mode == "ff_domain":
            del pkv0
            mask = torch.zeros((1, plen), dtype=torch.bool, device=bundle.device)
            mask[0, cstart:] = True
            st_hook = ClosedLoopAddHook(direction, amounts=amount, mask=mask, write="add")
            gen_ids = None
            finished = False
            stop_id = None
            if continue_to_max_tokens > 0:
                with pd.clamp(bundle, e_layer, st_hook):
                    out1 = bundle.model(
                        input_ids=inp_ids,
                        attention_mask=attn0,
                        position_ids=pos0,
                        use_cache=True,
                    )
                prefill_passes += 1
                if st_hook.applied != 1 or st_hook.prefill is None or sum(st_hook.prefill["active_positions"]) <= 0:
                    raise RuntimeError("Stage A ff_domain steered prefill hook failed active-position write check")
                next_tok1 = int(out1.logits[0, -1, :].argmax(dim=-1).item())
                gen_ids, finished, stop_id = _finish_continuation(
                    out1.past_key_values, attn0, [], next_tok1, next_tok1 in stop_set
                )
            elapsed_ms = (time.perf_counter() - t_wall0) * 1000.0
            return {
                "alpha": 1.0,
                "g_dom": g_dom,
                "r_prem": None,
                "probe_invoked": False,
                "overshoot_veto": False,
                "stop_step": 0,
                "stop_reason": "stage_a_ff_domain_on",
                "matched_operator": None,
                "final_llr": None,
                "commitment_cos": None,
                "prefill_passes": prefill_passes,
                "extra_prefill_passes": 1,
                "decode_forwards": decode_forwards,
                "extra_probe_decode_forwards": 0,
                "wall_clock_ms": elapsed_ms,
                "token_ids": gen_ids,
                "finished": finished,
                "stop_id": stop_id,
            }

        r_prem = float(self.premise_prob(h0_prefill_e)[0].item())
        if r_prem >= self.tau_in:
            del pkv0
            mask = torch.zeros((1, plen), dtype=torch.bool, device=bundle.device)
            mask[0, cstart:] = True
            st_hook = ClosedLoopAddHook(direction, amounts=amount, mask=mask, write="add")
            gen_ids = None
            finished = False
            stop_id = None
            if continue_to_max_tokens > 0:
                with pd.clamp(bundle, e_layer, st_hook):
                    out1 = bundle.model(
                        input_ids=inp_ids,
                        attention_mask=attn0,
                        position_ids=pos0,
                        use_cache=True,
                    )
                prefill_passes += 1
                if st_hook.applied != 1 or st_hook.prefill is None or sum(st_hook.prefill["active_positions"]) <= 0:
                    raise RuntimeError("Stage A high-confidence steered prefill hook failed active-position write check")
                next_tok1 = int(out1.logits[0, -1, :].argmax(dim=-1).item())
                gen_ids, finished, stop_id = _finish_continuation(
                    out1.past_key_values, attn0, [], next_tok1, next_tok1 in stop_set
                )
            elapsed_ms = (time.perf_counter() - t_wall0) * 1000.0
            return {
                "alpha": 1.0,
                "g_dom": g_dom,
                "r_prem": r_prem,
                "probe_invoked": False,
                "overshoot_veto": False,
                "stop_step": 0,
                "stop_reason": "stage_a_premise_confident_on",
                "matched_operator": None,
                "final_llr": None,
                "commitment_cos": None,
                "prefill_passes": prefill_passes,
                "extra_prefill_passes": 1,
                "decode_forwards": decode_forwards,
                "extra_probe_decode_forwards": 0,
                "wall_clock_ms": elapsed_ms,
                "token_ids": gen_ids,
                "finished": finished,
                "stop_id": stop_id,
            }

        # 2. Ambiguous slice -> Stage B steered prefill (use_cache=True)
        mask = torch.zeros((1, plen), dtype=torch.bool, device=bundle.device)
        mask[0, cstart:] = True
        probe_hook = ClosedLoopAddHook(direction, amounts=amount, mask=mask, write="add")
        with pd.clamp(bundle, e_layer, probe_hook):
            with capture_hooks(bundle, cap_layers, ("resid",), position="last") as st1:
                out1 = bundle.model(
                    input_ids=inp_ids,
                    attention_mask=attn0,
                    position_ids=pos0,
                    use_cache=True,
                )
        prefill_passes += 1
        if probe_hook.applied != 1 or probe_hook.prefill is None or sum(probe_hook.prefill["active_positions"]) <= 0:
            raise RuntimeError("Stage B probe prefill hook failed active-position write check")

        pkv1 = out1.past_key_values
        next_tok1 = int(out1.logits[0, -1, :].argmax(dim=-1).item())
        del out1

        if self.mode == "cl_das":
            bf = self.bf_table_k1.get(next_tok1, 0.0)
            veto = bool(next_tok1 != next_tok0 and bf >= self.tau_bf)
            if veto:
                del pkv1
                gen_ids, finished, stop_id = _finish_continuation(
                    pkv0, attn0, [], next_tok0, next_tok0 in stop_set
                )
            else:
                del pkv0
                gen_ids, finished, stop_id = _finish_continuation(
                    pkv1, attn0, [], next_tok1, next_tok1 in stop_set
                )
            elapsed_ms = (time.perf_counter() - t_wall0) * 1000.0
            return {
                "alpha": 0.0 if veto else 1.0,
                "g_dom": g_dom,
                "r_prem": r_prem,
                "probe_invoked": True,
                "overshoot_veto": veto,
                "stop_step": 1,
                "stop_reason": "veto_k1_bf" if veto else "keep_k1_bf",
                "matched_operator": f"tok:{next_tok1}" if veto else None,
                "final_llr": math.log(bf) if bf > 0.0 else None,
                "commitment_cos": None,
                "prefill_passes": prefill_passes,
                "extra_prefill_passes": 1,
                "decode_forwards": decode_forwards,
                "extra_probe_decode_forwards": 0,
                "wall_clock_ms": elapsed_ms,
                "token_ids": gen_ids,
                "finished": finished,
                "stop_id": stop_id,
            }

        # 3. Pure-Vector Sequential Wald SPRT ('scl_das') with Dual Live KV Caches
        last_h0_e = st0[("resid", e_layer)][0].to(dtype=torch.float64, device=self.w_c.device)
        last_h1_e = st1[("resid", e_layer)][0].to(dtype=torch.float64, device=self.w_c.device)
        last_h1_c = st1[("resid", c_layer)][0].to(dtype=torch.float64, device=self.w_c.device)

        run_h0_e = torch.zeros(self.hidden_size, dtype=torch.float64, device=self.w_c.device)
        run_h1_e = torch.zeros(self.hidden_size, dtype=torch.float64, device=self.w_c.device)
        run_h1_c = torch.zeros(self.hidden_size, dtype=torch.float64, device=self.w_c.device)

        gen0, gen1 = [], []
        fin0 = next_tok0 in stop_set
        fin1 = next_tok1 in stop_set
        cur_attn0 = attn0
        cur_attn1 = attn0
        fwd0_probe = 0
        fwd1_probe = 0

        probe_limit = self.max_sprt_steps

        veto = False
        stop_step = 0
        stop_reason = "keep_sprt_truncation"
        final_llr = 0.0
        final_cos = 0.0

        for t in range(1, probe_limit + 1):
            if not fin0:
                tok0 = next_tok0
                gen0.append(tok0)
                cur_attn0 = torch.cat(
                    [cur_attn0, torch.ones((1, 1), dtype=cur_attn0.dtype, device=bundle.device)], dim=1
                )
                pos0_s = cur_attn0.long().cumsum(-1)[:, -1:] - 1
                with capture_hooks(bundle, [e_layer], ("resid",), position="last") as s0_step:
                    o0 = bundle.model(
                        input_ids=torch.tensor([[tok0]], dtype=torch.long, device=bundle.device),
                        attention_mask=cur_attn0,
                        position_ids=pos0_s,
                        past_key_values=pkv0,
                        use_cache=True,
                    )
                decode_forwards += 1
                fwd0_probe += 1
                pkv0 = o0.past_key_values
                last_h0_e = s0_step[("resid", e_layer)][0].to(dtype=torch.float64, device=self.w_c.device)
                next_tok0 = int(o0.logits[0, -1, :].argmax(dim=-1).item())
                del o0
                if next_tok0 in stop_set:
                    fin0 = True

            if not fin1:
                tok1 = next_tok1
                gen1.append(tok1)
                cur_attn1 = torch.cat(
                    [cur_attn1, torch.ones((1, 1), dtype=cur_attn1.dtype, device=bundle.device)], dim=1
                )
                pos1_s = cur_attn1.long().cumsum(-1)[:, -1:] - 1
                with capture_hooks(bundle, cap_layers, ("resid",), position="last") as s1_step:
                    o1 = bundle.model(
                        input_ids=torch.tensor([[tok1]], dtype=torch.long, device=bundle.device),
                        attention_mask=cur_attn1,
                        position_ids=pos1_s,
                        past_key_values=pkv1,
                        use_cache=True,
                    )
                decode_forwards += 1
                fwd1_probe += 1
                pkv1 = o1.past_key_values
                last_h1_e = s1_step[("resid", e_layer)][0].to(dtype=torch.float64, device=self.w_c.device)
                last_h1_c = s1_step[("resid", c_layer)][0].to(dtype=torch.float64, device=self.w_c.device)
                next_tok1 = int(o1.logits[0, -1, :].argmax(dim=-1).item())
                del o1
                if next_tok1 in stop_set:
                    fin1 = True

            run_h0_e = run_h0_e + last_h0_e
            run_h1_e = run_h1_e + last_h1_e
            run_h1_c = run_h1_c + last_h1_c

            inv_t = 1.0 / float(t)
            ev_val, is_abst, c_cos = self.step_sprt_evidence(
                run_h0_e * inv_t, run_h1_e * inv_t, run_h1_c * inv_t
            )
            same_prefix = gen0 == gen1
            both_finished = fin0 and fin1
            final_llr = -10.0 if (same_prefix or is_abst) else ev_val
            final_cos = c_cos
            stop_step = t

            decided, veto_flag, reason = self.check_sprt_step(
                t,
                same_prefix=same_prefix,
                both_finished=both_finished,
                ev_val=ev_val,
                is_abstain=is_abst,
            )
            if decided:
                veto = bool(veto_flag)
                stop_reason = reason
                break

        # Continue seamlessly from the winning stream's live KV cache; only the discarded shadow stream's
        # probe decode forwards are extra overhead!
        if veto:
            del pkv1
            wasted_win = max(0, fwd0_probe - max(0, continue_to_max_tokens - 1)) if continue_to_max_tokens > 0 else 0
            extra_probe_decode = fwd1_probe + wasted_win
            gen_ids, finished, stop_id = _finish_continuation(pkv0, cur_attn0, gen0, next_tok0, fin0)
        else:
            del pkv0
            wasted_win = max(0, fwd1_probe - max(0, continue_to_max_tokens - 1)) if continue_to_max_tokens > 0 else 0
            extra_probe_decode = fwd0_probe + wasted_win
            gen_ids, finished, stop_id = _finish_continuation(pkv1, cur_attn1, gen1, next_tok1, fin1)

        elapsed_ms = (time.perf_counter() - t_wall0) * 1000.0
        return {
            "alpha": 0.0 if veto else 1.0,
            "g_dom": g_dom,
            "r_prem": r_prem,
            "probe_invoked": True,
            "overshoot_veto": veto,
            "stop_step": int(stop_step),
            "stop_reason": stop_reason,
            "matched_operator": f"sprt_veto@t={stop_step}" if veto else None,
            "final_llr": float(final_llr),
            "commitment_cos": float(final_cos),
            "prefill_passes": prefill_passes,
            "extra_prefill_passes": 1,
            "decode_forwards": decode_forwards,
            "extra_probe_decode_forwards": int(extra_probe_decode),
            "wall_clock_ms": elapsed_ms,
            "token_ids": gen_ids,
            "finished": finished,
            "stop_id": stop_id,
        }

    def resolve_prefix(
        self,
        *,
        bundle,
        fd,
        pd,
        capture_hooks,
        e_layer,
        c_layer,
        direction,
        amount,
        prefix_ids,
        content_start=0,
    ):
        """Resolve binary gain alpha in {0.0, 1.0} strictly from prompt prefix via live KV-cache probing."""
        res = self._run_cached_closed_loop(
            bundle=bundle,
            pd=pd,
            capture_hooks=capture_hooks,
            e_layer=e_layer,
            c_layer=c_layer,
            direction=direction,
            amount=amount,
            prefix_ids=prefix_ids,
            content_start=content_start,
            continue_to_max_tokens=0,
        )
        res.pop("token_ids", None)
        res.pop("finished", None)
        res.pop("stop_id", None)
        return res

    def generate_with_continuation(
        self,
        *,
        bundle,
        pd,
        capture_hooks,
        e_layer,
        c_layer,
        direction,
        amount,
        prefix_ids,
        content_start=0,
        max_new_tokens=48,
    ):
        """End-to-end closed-loop resolution + seamless KV-cache speculative continuation decoding."""
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        res = self._run_cached_closed_loop(
            bundle=bundle,
            pd=pd,
            capture_hooks=capture_hooks,
            e_layer=e_layer,
            c_layer=c_layer,
            direction=direction,
            amount=amount,
            prefix_ids=prefix_ids,
            content_start=content_start,
            continue_to_max_tokens=int(max_new_tokens),
        )
        token_ids = list(res["token_ids"] or [])
        text = bundle.tokenizer.decode(token_ids, skip_special_tokens=True)
        res["text"] = text
        res["n_tokens"] = len(token_ids)
        return res
