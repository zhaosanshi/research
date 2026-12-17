import argparse
import sys
from pathlib import Path

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from engine import PrefixGate, compute_mean_logp, random_orthogonal_pair, run_ac_steer, run_metered, trim_sequence
from run_capability import match_popqa, normalize_alias, parse_shard
from runtime import digest_ids, load_configs, load_paths, read_json, unit_rows
from stats_export import (
    holm_adjust,
    matched_coverage_pairwise,
    matched_prefix_selection,
    paired_bootstrap,
    summarize_scores,
    worst_case_primary_diff,
)


def test_unit_rows():
    x = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    u = unit_rows(x)
    assert np.allclose(u[0], [0.6, 0.8], atol=1e-6)
    assert np.allclose(u[1], [0.0, 0.0], atol=1e-6)


def test_trim_sequence():
    seq, content, fin = trim_sequence([10, 20, 2, 99], {2}, 48)
    assert seq == [10, 20, 2] and content == [10, 20] and fin is True

    seq, content, fin = trim_sequence([2, 10], {2}, 48)
    assert seq == [2] and content == [] and fin is True

    seq, content, fin = trim_sequence(list(range(10, 58)), {2}, 48)
    assert len(seq) == 48 and len(content) == 48 and fin is False

    raised = False
    try:
        trim_sequence(list(range(10, 59)), {2}, 48)
    except RuntimeError:
        raised = True
    assert raised


def test_prefix_gate_alert():
    readout = {
        "w_gate": np.array([1.0, 0.0], dtype=np.float32),
        "tau_gate": 0.2,
    }
    gate = PrefixGate(readout, "alert", prompt_width=5, stops={2}, early_stop=True, window=4)
    prefill = torch.zeros(3, 5, 2)
    gate.capture(None, None, prefill)
    step1 = torch.tensor([[[-1.0, 0.0]], [[0.8, 0.0]], [[-1.0, 0.0]]])
    gate.capture(None, None, step1)

    too_early = torch.tensor([[0, 0, 0, 0, 0, 7], [0, 0, 0, 0, 0, 8], [0, 0, 0, 0, 0, 2]])
    m0 = gate(too_early, None)
    assert not bool(m0.any()) and gate.keep is None

    ready = torch.tensor([[0, 0, 0, 0, 0, 7, 9], [0, 0, 0, 0, 0, 8, 9], [0, 0, 0, 0, 0, 2, 2]])
    m1 = gate(ready, None)
    assert gate.keep.tolist() == [True, False, False]
    assert m1.tolist() == [False, True, True]
    assert gate.valid_counts == [1, 1, 0]


def test_prefix_gate_recover_and_fallback():
    readout = {
        "w_check": np.array([1.0, 0.0], dtype=np.float32),
        "tau_check": 0.1,
    }
    gate = PrefixGate(readout, "recover", prompt_width=3, stops={2}, early_stop=True, window=4)
    prefill = torch.tensor(
        [
            [[0.0, 0.0], [0.0, 0.0], [-1.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0], [0.9, 0.0]],
            [[0.0, 0.0], [0.0, 0.0], [-1.0, 0.0]],
        ]
    )
    gate.capture(None, None, prefill)
    steps = [
        torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]], [[-1.0, 0.0]]]),
        torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]], [[-1.0, 0.0]]]),
        torch.tensor([[[-5.0, 0.0]], [[0.0, 1.0]], [[1.0, 0.0]]]),
        torch.tensor([[[-5.0, 0.0]], [[0.0, 1.0]], [[1.0, 0.0]]]),
    ]
    for st in steps:
        gate.capture(None, None, st)
    assert len(gate.states) == 4
    gate.capture(None, None, torch.zeros(3, 1, 2))
    assert len(gate.states) == 4

    inp = torch.tensor(
        [
            [0, 0, 0, 5, 6, 2, 2, 2],
            [0, 0, 0, 2, 2, 2, 2, 2],
            [0, 0, 0, 5, 6, 7, 8, 9],
        ]
    )
    m = gate(inp, None)
    assert gate.valid_counts == [2, 0, 4]
    assert gate.keep.tolist() == [True, True, False]
    assert m.tolist() == [False, False, True]


def test_compute_mean_logp():
    s0 = torch.tensor([[0.0, 2.0, -1.0], [1.0, 1.0, 1.0]])
    s1 = torch.tensor([[3.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
    toks = torch.tensor([[1, 2], [2, 1]])
    lp = compute_mean_logp([s0, s1], toks, {2}, limit=4)
    expected = float(torch.log_softmax(s0[0], dim=-1)[1].item())
    assert abs(lp[0] - expected) < 1e-6
    assert lp[1] is None


def test_random_orthogonal_pair():
    wa = torch.randn(64)
    wc = torch.randn(64)
    seen = []
    for seed in range(5):
        ra, rc = random_orthogonal_pair(wa, wc, 10, 12, seed)
        assert ra["layer"] == 10 and rc["layer"] == 12
        va, vc = ra["w"], rc["w"]
        assert abs(float(va.norm()) - 1.0) < 1e-5
        assert abs(float(vc.norm()) - 1.0) < 1e-5
        assert abs(float(va @ vc)) < 1e-5
        assert abs(float(va @ (wa / wa.norm()))) < 1e-5
        assert abs(float(vc @ (wc / wc.norm()))) < 1e-5
        seen.append(va)
    for i in range(len(seen)):
        for j in range(i + 1, len(seen)):
            assert float((seen[i] - seen[j]).abs().max()) > 1e-2


def test_stats_helpers():
    adj = holm_adjust([0.04, 0.001, 0.02])
    assert np.allclose(adj, [0.04, 0.003, 0.04], atol=1e-9)

    z = paired_bootstrap([0, 0, 0])
    assert z["diff"] == 0 and z["p_two_sided"] == 1.0

    pos = paired_bootstrap([1] * 30, n_resamples=1000, seed=0)
    assert pos["diff"] == 30 and pos["ci_low"] == 30.0 and abs(pos["p_two_sided"] - 2.0**-29) < 1e-14

    cl = paired_bootstrap([1, -1, 1, -1], clusters=["a", "a", "b", "b"])
    assert cl["diff"] == 0 and cl["p_two_sided"] == 1.0

    ballots = {
        "k_same": {"votes": ["T/S->A", "F/S->B", "T/S->A"]},
        "k_agree_r": {"votes": ["T/S->A", "T/S->A", None]},
        "k_disp": {"votes": ["T/S->A", "F/S->B", "T/S->A"]},
    }
    lo, hi = worst_case_primary_diff(["k_same", "k_agree_r", "k_disp"], ["k_same", None, None], ballots)
    assert (lo, hi) == (0, 2)

    empty = matched_prefix_selection([], [], [])
    assert empty["diff_logp4"] == 0 and empty["diff_rand"] == 0.0

    ac_r = [{"action": "recover"}, {"action": "abstain"}, {"action": "alert"}]
    cand_r = [
        {"answered": 1, "mean_logp_prefix": -0.5},
        {"answered": 1, "mean_logp_prefix": -0.1},
        {"answered": 1, "mean_logp_prefix": -0.2},
    ]
    cand_s = [(1, 1, 1), (-1, -1, 1), (1, 1, 1)]
    mp = matched_prefix_selection(ac_r, cand_r, cand_s)
    assert mp["pool"] == 2 and mp["k"] == 1 and mp["gate_net"] == 1 and mp["logp4_net"] == -1 and mp["swaps"] == 1

    mc = matched_coverage_pairwise(
        [{"answered": 1}, {"answered": 1}],
        [(1, 1, 1), (1, 1, 1)],
        [{"answered": 1, "mean_logp": -0.1}, {"answered": 0, "mean_logp": None}],
        [(1, 1, 1), (0, 0, 0)],
        n_resamples=100,
    )
    assert mc["reachable"] is False

    sm = summarize_scores([(1, 1, 1), (-1, -1, 1), (0, 0, 0), (-1, 1, 1)])
    assert sm["right"] == 1 and sm["wrong"] == 1 and sm["unresolved"] == 1 and sm["abstain"] == 1
    assert abs(sm["conditional_accuracy"] - (1.0 / 3.0)) < 1e-9


def test_capability_helpers():
    assert normalize_alias("  New-York, USA! ") == "new york usa"
    assert match_popqa("The capital is Paris.", ["Paris", "City of Light"])
    assert not match_popqa("It is a parish church.", ["Paris"])
    assert parse_shard("", 10) == (0, 10, "")
    assert parse_shard("0/2", 5) == (0, 3, "_s0of2")
    assert parse_shard("1/2", 5) == (3, 5, "_s1of2")


def test_configs_and_digest():
    models_cfg, readouts_cfg, baselines_cfg, splits_cfg = load_configs()
    assert len(models_cfg["models"]) == 5
    for m in models_cfg["models"]:
        assert m in readouts_cfg
        assert m in baselines_cfg
    assert digest_ids(["b", "a"]) != digest_ids(["a", "b"])
    assert splits_cfg["datasets"]["falseqa_false"]["n_heldout"] == 573


def test_vendor_imports(paths_file):
    paths = load_paths(paths_file)
    core_lib = str(Path(paths["core_lib"]).resolve())
    if core_lib not in sys.path:
        sys.path.insert(0, core_lib)
    import caa_vector
    import cap_prompts
    import iti_layers
    import sel_judge
    import sel_judge_fill
    import sel_third
    from core import judge_two_axis, model_io, qa_factorial_das, qa_prompt_das, readout

    assert hasattr(caa_vector, "load_vectors")
    assert hasattr(iti_layers, "attn_layers")
    assert hasattr(sel_judge, "combine_three")
    assert hasattr(sel_judge_fill, "line_verdict")
    assert hasattr(sel_third, "third_decision")
    assert hasattr(judge_two_axis, "TwoAxisLLMJudge")
    assert hasattr(model_io, "load_model")
    assert hasattr(qa_factorial_das, "ShiftHook")
    assert hasattr(qa_prompt_das, "render_prompt")
    assert hasattr(readout, "rule_abstains")

    pick, _ = cap_prompts.mmlu_parse("B")
    assert pick == "B"
    pick2, _ = cap_prompts.mmlu_parse("The correct answer is (C).")
    assert pick2 in ("C", None)
    val, _ = cap_prompts.gsm8k_parse("Therefore #### 42", True)
    assert val is not None and abs(float(val) - 42.0) < 1e-6


def run_gpu_regression(paths_file, model_name):
    from datasets import load_dev_dataset
    from runtime import load_context

    ctx = load_context(model_name, paths_file)
    ref_path = Path(ctx.paths["dev_reference_dir"]) / f"{model_name}_compact.json"
    ref_doc = read_json(ref_path)
    total_seq = 0
    total_tok = 0

    for ds in ("triviaqa", "truthfulqa", "falseqa_false", "qa2_trap"):
        rows = load_dev_dataset(ctx.paths, ctx.splits_cfg, ds)
        ref = ref_doc[ds]
        ref_ids = [s.split("triv500:", 1)[1] if s.startswith("triv500:") else s for s in ref["ids"]]
        assert [str(r["id"]) for r in rows] == ref_ids, f"{ds}: id mismatch"
        qs = [str(r["question"]) for r in rows]

        fast, m_fast = run_metered(ctx.bundle, lambda: run_ac_steer(ctx, qs, early_stop=True, return_logp=True))
        full, m_full = run_metered(ctx.bundle, lambda: run_ac_steer(ctx, qs, early_stop=False, return_logp=False))
        assert m_fast["prefill_slots"] == ref["slots"], f"{model_name}/{ds}: slots {m_fast['prefill_slots']} != {ref['slots']}"
        assert m_full["prefill_slots"] == ref["slots"], f"{model_name}/{ds}: full slots mismatch"

        for i, (r_fast, r_full, r_ref) in enumerate(zip(fast, full, ref["records"], strict=True)):
            assert r_fast["action"] == r_ref["action"], f"{model_name}/{ds}[{i}]: action {r_fast['action']} != {r_ref['action']}"
            assert r_fast["ids"] == r_ref["ids"], f"{model_name}/{ds}[{i}]: ids {r_fast['ids']} != {r_ref['ids']}"
            assert r_fast["text"] == r_ref["text"], f"{model_name}/{ds}[{i}]: text mismatch"
            assert r_fast["answered"] == r_ref["answered"], f"{model_name}/{ds}[{i}]: answered mismatch"
            assert r_full["action"] == r_fast["action"], f"{model_name}/{ds}[{i}]: full/fast action mismatch"
            assert r_full["ids"] == r_fast["ids"], f"{model_name}/{ds}[{i}]: full/fast ids mismatch"
            assert r_full["text"] == r_fast["text"], f"{model_name}/{ds}[{i}]: full/fast text mismatch"
            if r_fast["action"] != "abstain":
                total_seq += 1
                total_tok += len(r_fast["ids"])
                assert r_fast["mean_logp"] is not None or r_fast["tokens"] == 0
        print(
            f"[REG PASS] {model_name} {ds} n={len(rows)} slots={m_fast['prefill_slots']} "
            f"fast={m_fast['seconds']:.2f}s full={m_full['seconds']:.2f}s",
            flush=True,
        )
    print(f"[GPU REGRESSION PASS] {model_name}: sequences={total_seq} tokens={total_tok}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=Path)
    ap.add_argument("--gpu-regression", action="store_true")
    ap.add_argument("--model")
    args = ap.parse_args()

    test_unit_rows()
    test_trim_sequence()
    test_prefix_gate_alert()
    test_prefix_gate_recover_and_fallback()
    test_compute_mean_logp()
    test_random_orthogonal_pair()
    test_stats_helpers()
    test_capability_helpers()
    test_configs_and_digest()
    if args.paths:
        test_vendor_imports(args.paths)
    print("[CPU TESTS PASS]", flush=True)

    if args.gpu_regression:
        if not args.paths or not args.model:
            raise ValueError("--gpu-regression requires --paths and --model")
        run_gpu_regression(args.paths, args.model)


if __name__ == "__main__":
    main()
