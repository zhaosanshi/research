"""Offline regression probes for 81a1693. Only synthetic rows in a temporary directory.
Run with Python -B. No model loading, network requests or judge process.
Each FAIL is a violated invariant, not an expected test pass.
"""
import os
import sys

os.environ["SEL_NO_PAY"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True

from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve()
SCRIPTS = HERE.parents[3] / "code/scripts"
sys.path.insert(0, str(SCRIPTS))
import r09_eval as ev
import r09_judge as judge
import r09_runtime as rt
import r09_tables as tables
from phase0_run import save, read, sha
from phase0_protocol import digest

CORE = rt.load_trial_core()
MODEL, BANK = rt.MODELS[0], rt.FRESH_VALID_SET
IDS = ["a", "b"]
QUESTIONS = [
    dict(pair_id=q, record_id=q, question=f"question-{i}",
         source_pair_id="p", premise=side)
    for i, (q, side) in enumerate(zip(IDS, ("false", "valid")))
]


def item(score):
    return dict(answered=1, input=("a" if score > 0 else "b") * 64,
                score_low=score, score_high=score, judgment_missing=False)


SCORES = dict(x={"a": item(-1), "b": item(1)}, E={"a": item(1), "b": item(-1)}, pair={})


def freeze(a3, a5):
    def ro(m):
        return NS(score_margin=lambda _: np.array(m), swap_averaged_margin=lambda _: np.array(m))
    readers = {k: ro(a5 if k == "arm5_cl_das" else a3) for k in CORE.ARM_SPECS}
    arms, _ = ev.freeze_arm_decisions(CORE, readers, {}, IDS, [1, 1], [1, 1])
    return dict(order=IDS, arms=arms)


def join(payload):
    return tables.build_scored_rows_for_cell(CORE, MODEL, BANK, QUESTIONS, IDS, payload, SCORES)


def precision():
    payload = freeze([0., 0.], [1e-9, -1e-9])
    return join(payload)[0]["suspect"]["arm5_cl_das"], True


def ranking():
    rows = join(freeze([0.100000002, 0.100000001], [0.1, -0.1]))
    delta = tables.compare_two_arms(rows, "arm5_cl_das", "matched_k_arm3_x8")["delta"]
    return delta, 0


def health():
    inputs = dict(enumerate(range(100)))
    good, bad = dict(missing=False, label="A"), dict(missing=False, label=None)
    views = {i: ((good, bad, good) if i < 5 else (good, good, None)) for i in inputs}
    rows = {i: [dict(answer=judge.EMPTY_MARK, usage=dict(completion_tokens=8),
                     transport_meta=dict(finish_reasons=["length"]))] for i in range(5)}
    legacy = NS(index=lambda slot, _: NS(rows=rows if slot == 1 else {}),
                engines=[NS(request_keys=lambda i: (i, i+100)) for _ in range(3)],
                S=NS(PTS={"A": 1}))
    result = judge.compute_judge_health(
        NS(judge_root=None), legacy, dict(cells=inputs, views=views),
        {i: dict(lo=1, hi=1) for i in inputs},
        min_primary_valid_rate=.95, max_primary_zero_token_empty_rate=.02,
    )
    second = result["per_judge"][1]
    return (second["zero_token_empty_axis_replies"], result["primary_health_gate_passed"]), (0, True)


def decision_binding():
    # Mock only data loading and the old selection environment. Keep on-disk joins real.
    contract = read(HERE.parents[4] / "Iteration_03/code/configs/judges/r09_judge_contract.json")[
        "judge_contract_required"
    ]
    assert len(contract) == 475
    with tempfile.TemporaryDirectory() as td:
        project = Path(td)
        suite = project / "Iteration_03/results/r09_trial_cl_das_5models"
        model = suite / MODEL
        priv, sums = model / "private", model / "summaries"
        priv.mkdir(parents=True)
        ctrl = priv / "r09_controllers.pt"
        ctrl.write_bytes(b"synthetic")
        ident = dict(model=MODEL, code_locked=True, code_lock_bundle_sha256="c"*64)
        fp = ident["fingerprint"] = digest(ident)
        save(model / "runtime_identity.json", ident)
        save(sums / "r09_controllers.json",
             dict(runtime_fingerprint=fp, controller_artifact_sha256=sha(ctrl)))
        save(sums / "reversibility.json",
             dict(passed=True, smoke_train_only=False, max_byte_xor=0, runtime_fingerprint=fp))
        gen = priv / f"new_blind_generations/{BANK}.json"
        save(gen, dict(protocol=judge.GEN_PROTOCOL, model=MODEL, set=BANK,
                       runtime_fingerprint=fp, ids=IDS, record_ids=IDS))
        dec = priv / f"blind_decisions_{BANK}.json"

        def put(decision):
            obj = freeze([-0.1, -0.1], [decision, -0.1])
            obj.update(model=MODEL, set=BANK, protocol="iteration03.r09.blind_decisions.v1",
                       runtime_fingerprint=fp, controller_artifact_sha256=sha(ctrl),
                       generation_sha256=sha(gen), fqval439_manifest_order_sha256=digest(IDS))
            save(dec, obj)

        put(-0.1)
        manifest = priv / "judge_manifest_fqval439.json"
        save(manifest, dict(protocol=judge.MANIFEST_PROTOCOL, model=MODEL, sets=[BANK],
                            runtime_identity_file=str((model / "runtime_identity.json").relative_to(project)),
                            runtime_identity_sha256=sha(model / "runtime_identity.json"),
                            generations={BANK: dict(file=str(gen.relative_to(project)), sha256=sha(gen))},
                            decisions_sha256={BANK: sha(dec)}))
        save(sums / "fresh_blind_diagnostics.json",
             dict(runtime_fingerprint=fp, decisions_sha256=sha(dec), generation_sha256=sha(gen),
                  controller_artifact_sha256=sha(ctrl)))
        sc = priv / f"new_blind_scores/{BANK}_3judge.json"
        save(sc, dict(protocol="iteration03.r09.new_blind_3judge_scores.v1",
                      model=MODEL, set=BANK, judge_contract=contract, order=IDS, items_map=SCORES,
                      runtime_fingerprint=fp, generation_sha256=sha(gen), decisions_sha256=sha(dec),
                      judge_manifest_sha256=sha(manifest),
                      judging_complete=True, primary_health_gate_passed=True, unjudged_reachable_count=0))
        before = (sha(manifest), sha(sc))
        sf = NS(Ctx=lambda **_: None, check_settings=lambda *args: {"judge_contract": contract})

        def diff():
            rows = tables.load_fqval439_rows(project, suite, [MODEL])[0]
            return tables.compare_two_arms(rows, "arm5_cl_das", "arm3_x8")["delta"]

        with patch.object(rt.R8, "load_sel_final", return_value=(sf, None)), \
             patch.object(tables.R9D, "load_untouched_fqval439",
                          return_value=(QUESTIONS, dict(n_pairs=1, order_sha256=digest(IDS)))):
            assert diff() == 0
            put(0.1)
            assert before == (sha(manifest), sha(sc))
            try:
                changed = diff()
            except ValueError:
                return "rejected", "rejected"
            return changed, "rejected"


def main():
    failed = []
    for check in [precision, ranking, health, decision_binding]:
        try:
            got, expected = check()
            ok = got == expected
            print(check.__name__, "PASS" if ok else "FAIL", "got", got, "expected", expected)
        except Exception as exc:
            ok = False
            print(check.__name__, "FAIL", type(exc).__name__, str(exc))
        if not ok:
            failed.append(check.__name__)
    assert os.environ.get("SEL_NO_PAY") == "1"
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
