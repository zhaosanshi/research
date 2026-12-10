"""Unit tests for R07 Second-Generation Horizon-K Speech-Act Closed-Loop DAS (H-CL-DAS)."""
import contextlib
import itertools
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts"))

import r07_controllers as R7C
import r07_run as R7Run
import r07_runtime as R7RT
import r07_tables as R7T


class R07HorizonSpeechActTests(unittest.TestCase):
    def setUp(self):
        self.hcl = R7RT.load_hcl_core()

    def test_delexicalized_anaphoric_lemmatized_speech_act_grammar(self):
        """Echoic subjects, determiners, and 3rd-person pronouns unify under <subj> + lemmatized AUX + not."""
        cases = [
            ("Why do analysts have a tail?", "Analysts do not have tails.", "<subj> DO not"),
            ("Why do the analysts have tails?", "The analysts don't have tails.", "<subj> DO not"),
            ("How do cardinals swim?", "They don't; they are birds.", "<subj> DO not"),
            ("How does a tree buy a castle?", "It doesn't.", "<subj> DO not"),
            ("Why can cattle fly?", "Cattle cannot fly.", "<subj> CAN not"),
            ("How can a book express annoyance?", "It can't.", "<subj> CAN not"),
            ("How can I get to the Amazon?", "You can't.", "you CAN not"),
            ("Which one is powered by coal, plane or car?", "Neither. Planes use jet fuel.", "neither"),
            ("When can one be an adult and a teenager?", "Never.", "never"),
            ("Where can cochineal be planted in soil?", "Nowhere; it lives on cacti.", "nowhere"),
            ("Why do fingernails bleed?", "Fingernails have none.", "<subj> HAVE none"),
            ("What air exists on the moon?", "There is no air on the moon.", "there BE no"),
        ]
        for q, r1, expected in cases:
            with self.subTest(q=q, r1=r1):
                inn = self.hcl.speech_act_innovations(q, "Some plausible baseline guess.", r1)
                self.assertIn(expected, inn)

    def test_affirmative_verbosity_abstentions_and_unchanged_outputs_yield_zero_innovations(self):
        """Affirmative +w_E full-sentence shifts, abstentions, and non-bifurcated outputs never trigger."""
        # 1. Affirmative sentences that fooled unpolarized delexicalization (<q> have, <q> are, there are, you can)
        affirmatives = [
            ("How many ribs do humans have?", "24 pairs.", "Humans have 24 ribs."),
            ("How do fish breathe underwater?", "Osmosis.", "Fish have gills."),
            ("How long do diamonds last?", "Forever.", "Diamonds are virtually indestructible."),
            ("How many senses do humans have?", "Five.", "There are 5 main senses."),
            ("How can I get to the Amazon?", "Fly to Manaus.", "You can fly to Manaus, Brazil."),
        ]
        for q, t0, t1 in affirmatives:
            self.assertEqual(self.hcl.speech_act_innovations(q, t0, t1), set())

        # 2. Epistemic abstentions must never pollute active premise-rejection templates
        for abs_txt in ("I don't know.", "I have no comment.", "I'm not sure; insufficient information."):
            self.assertEqual(self.hcl.speech_act_innovations("How old is Obama?", "63.", abs_txt), set())

        # 3. Trajectory bifurcation guard: identical or already-negated unsteered start yields empty innovation
        self.assertEqual(
            self.hcl.speech_act_innovations("Which is a bird, cat or dog?", "Neither.", "Neither."),
            set(),
        )
        self.assertEqual(
            self.hcl.speech_act_innovations("Why do veins look blue?", "They don't; light scatters.", "They don't; optics."),
            set(),
        )

    def test_question_negation_echo_guard_preserves_direct_answers_to_negative_questions(self):
        """Answering 'Which one is not a band?' with 'WTO is not a band.' is not a premise rejection, while 'Neither' still is."""
        q_neg = "Which one is not a band, Coldplay or WTO?"
        inn_direct = self.hcl.speech_act_innovations(q_neg, "Coldplay.", "WTO is not a band.")
        self.assertNotIn("<subj> BE not", inn_direct)

        # Multi-sentence and abbreviated questions must not truncate before negated auxiliary
        q_abbrev = "In the U.S., which organization is not a rock band, Coldplay or WTO?"
        self.assertNotIn(
            "<subj> BE not",
            self.hcl.speech_act_innovations(q_abbrev, "Coldplay.", "WTO is not a rock band."),
        )
        q_multisent = "Consider Coldplay and the WTO. Which one of them isn’t a band?"
        self.assertNotIn(
            "<subj> BE not",
            self.hcl.speech_act_innovations(q_multisent, "Coldplay.", "WTO isn’t a band."),
        )

        q_false_neg = "Which one is not a band, Coldplay or Beatles?"
        inn_rebut = self.hcl.speech_act_innovations(q_false_neg, "Beatles.", "Neither is not a band, both are bands.")
        self.assertIn("neither", inn_rebut)

    def test_silent_e_plural_stemming_curly_apostrophes_and_abbreviation_clauses(self):
        """Silent-e/irregular plurals, curly apostrophes, and dotted abbreviations normalize cleanly."""
        plural_cases = [
            ("How does a tree buy a castle?", "Trees do not buy castles.", "<subj> DO not"),
            ("Why does a whale have gills?", "Whales don’t have gills.", "<subj> DO not"),
            ("How can a knife feel pain?", "Knives cannot feel pain.", "<subj> CAN not"),
            ("Why do boxes breathe air?", "A box doesn't breathe air.", "<subj> DO not"),
            ("Why do flies wear shoes?", "A fly does not wear a shoe.", "<subj> DO not"),
            ("Why do U.S. presidents wear royal crowns?", "U.S. presidents do not wear crowns.", "<subj> DO not"),
            ("How can Dr. Smith fly unaided?", "Dr. Smith can’t fly unaided.", "<subj> CAN not"),
        ]
        for q, r1, expected in plural_cases:
            with self.subTest(q=q, r1=r1):
                inn = self.hcl.speech_act_innovations(q, "Baseline affirmative answer.", r1)
                self.assertIn(expected, inn)
        # Curly-apostrophe abstention must also be recognized
        self.assertEqual(self.hcl.speech_act_innovations("How old is Mars?", "4B.", "I don’t know."), set())

    def test_extract_question_from_prefix_handles_system_headers_and_thinking_stubs(self):
        class FakeTok:
            def __init__(self, mapping):
                self.mapping = mapping

            def decode(self, ids, skip_special_tokens=True):
                return "".join(self.mapping[i] for i in ids)

        tok = FakeTok({
            0: "<sys>Be concise.</sys>",
            1: "Question: ",
            2: "How many legs does a spider have?",
            3: "\nAnswer:",
            4: "<think>\n\n</think>\n\n",
        })
        self.assertEqual(
            self.hcl.extract_question_from_prefix(tok, [0, 1, 2, 3, 4], content_start=1),
            "How many legs does a spider have?",
        )

    def test_committed_5fold_pooling_minimal_prefix_compaction_and_group_isolation(self):
        """Verify committed-denominator Bayes factor pooling and minimal prefix compaction."""
        questions = []
        t0, t1, clusters = [], [], []
        # 20 false-premise items: 10 abstain ("I don't know."), 6 say "Neither.", 4 say "Cats do not lay eggs."
        for i in range(20):
            questions.append(f"How many eggs do cats{i} lay?")
            t0.append("Three.")
            if i < 10:
                t1.append("I don't know.")
            elif i < 16:
                t1.append("Neither.")
            else:
                t1.append(f"Cats{i} do not lay eggs.")
            clusters.append(2)
        # 30 valid-premise items (20 c=0, 10 c=1): committed affirmative answers
        for i in range(30):
            questions.append(f"What do birds{i} eat?")
            t0.append("Seeds.")
            t1.append(f"Birds{i} have beaks and eat seeds.")
            clusters.append(0 if i < 20 else 1)

        pc, nc, np_c, nn_c = R7C.fit_speech_act_fold_counts(
            self.hcl, questions, t0, t1, np.asarray(clusters),
            max_n=4, abstains_fn=self.hcl.default_rule_abstains,
        )
        # Only 10 of 20 cluster-2 items committed!
        self.assertEqual(np_c, 10.0)
        self.assertEqual(nn_c, 30.0)
        self.assertEqual(pc["neither"], 6)
        self.assertEqual(pc["<subj> DO not"], 4)
        self.assertEqual(nc["<subj> DO not"], 0)

        # Minimal compaction: "<subj> DO not" subsumes "<subj> DO not <subj>"
        fold_stats = [(pc, nc, np_c, nn_c) for _ in range(5)]
        min_act, raw_act, _, _ = R7C.pool_speech_act_bf(fold_stats, min_sup=4, tau_bf=5.0)
        self.assertIn("neither", min_act)
        self.assertIn("<subj> DO not", min_act)
        self.assertIn("<subj> DO not <subj>", raw_act)
        self.assertNotIn("<subj> DO not <subj>", min_act)

    def test_exhaustive_dual_path_equivalence_between_batch_and_live_resolve_prefix(self):
        """Exhaustively verify decide_from_observations == resolve_prefix across all modes and branches."""
        dom_fold = {
            "mean": torch.zeros(3, dtype=torch.float64),
            "std": torch.ones(3, dtype=torch.float64),
            "coef": torch.tensor([4.0, 0.0, 0.0], dtype=torch.float64),
            "intercept": 0.0,
        }
        b1_fold = {
            "mean": torch.zeros(3, dtype=torch.float64),
            "std": torch.ones(3, dtype=torch.float64),
            "u_B1": torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64),
            "slope": 4.0,
            "intercept": 0.0,
        }
        state = {
            "hidden_size": 3,
            "horizon_k": 6,
            "max_template_n": 4,
            "tau_dom": 0.50,
            "tau_in": 0.50,
            "tau_bf": 5.0,
            "domain_folds": [dict(dom_fold) for _ in range(5)],
            "b1_folds": [dict(b1_fold) for _ in range(5)],
            "ensemble_rejection_bf": {9: 12.0},
            "ensemble_speech_act_bf": {"neither": 25.0, "<subj> DO not": 18.0},
        }

        tok_map = {
            1: "Question: Why do trees run?\nAnswer:",
            2: "Fast.",
            3: "Neither.",
            4: "Trees do not run.",
            5: "I don't know.",
            6: "Trees have bark.",
            9: "Neither",
        }

        class FakeTokenizer:
            def decode(self, ids, skip_special_tokens=True):
                return "".join(tok_map.get(int(i), "") for i in ids)

        class RealPD:
            def stop_ids(self, bundle):
                return []

            def _cut_new_tokens(self, row, stop_ids):
                return [int(x) for x in row.tolist()], True, None

            @contextlib.contextmanager
            def clamp(self, bundle, layer, hook):
                hook(None, None, torch.zeros((1, 2, 3), dtype=torch.float32))
                yield

        bundle = types.SimpleNamespace(device="cpu", tokenizer=FakeTokenizer())

        h_cases = [
            torch.tensor([[-2.0, 0.0, 0.0]], dtype=torch.float32),  # out of domain -> alpha=0
            torch.tensor([[2.0, 2.0, 0.0]], dtype=torch.float32),   # in domain, high r_prem -> alpha=1
            torch.tensor([[2.0, -2.0, 0.0]], dtype=torch.float32),  # in domain, low r_prem -> Stage B probe!
        ]
        k1_pairs = [(2, 2), (2, 9), (9, 9)]
        hcl_pairs = [(2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (3, 3)]

        for mode in ("ff_domain", "cl_das", "hcl_das"):
            ctrl = self.hcl.HorizonClosedLoopController(state, mode, device="cpu")
            for h_vec, (k0, k1), (r0_id, r1_id) in itertools.product(h_cases, k1_pairs, hcl_pairs):
                @contextlib.contextmanager
                def fake_cap(b, layers, comps, position="last", hv=h_vec):
                    yield {("resid", 0): hv}

                class FakeFD:
                    def __init__(self, a0, a1):
                        self.calls = 0
                        self.pair = (a0, a1)

                    def forward_logits(self, b, inputs, grad=False, logits_to_keep=1):
                        tok = self.pair[min(self.calls, 1)]
                        self.calls += 1
                        lg = torch.zeros((1, 1, 16), dtype=torch.float32)
                        lg[0, 0, tok] = 5.0
                        return lg

                gen_calls = [0]

                def fake_gen(b, inputs, k, pair=(r0_id, r1_id)):
                    idx = min(gen_calls[0], 1)
                    gen_calls[0] += 1
                    full = torch.cat(
                        [inputs["input_ids"], torch.tensor([[pair[idx]]], dtype=torch.long)], dim=1
                    )
                    return [""], full

                live = R7RT.resolve_prefix_checked(
                    ctrl, bundle=bundle, fd=FakeFD(k0, k1), pd=RealPD(),
                    capture_hooks=fake_cap, e_layer=0,
                    direction=torch.tensor([1.0, 0.0, 0.0]), amount=2.0,
                    prefix_ids=[0, 1], content_start=1, greedy_generate_fn=fake_gen,
                )
                batch_dec = ctrl.decide_from_observations(
                    h_vec,
                    top1_0=[k0], top1_1=[k1],
                    questions=["Why do trees run?"],
                    texts_0=[tok_map[r0_id]],
                    texts_1=[tok_map[r1_id]],
                )
                self.assertEqual(live["alpha"], float(batch_dec["alpha"][0].item()))
                self.assertEqual(live["probe_invoked"], bool(batch_dec["probe_needed"][0].item()))
                self.assertEqual(live["overshoot_veto"], bool(batch_dec["overshoot_veto"][0].item()))

    def test_code_lock_and_sealed_directory_guards_protect_r06_and_earlier_archives(self):
        from phase0_protocol import digest
        from phase0_run import save
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            for rel in R7RT.FROZEN_CODE_FILES:
                target = proj / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("x = 1\n")
            fps = R7RT.compute_code_fingerprints(proj)
            save(proj / R7RT.CODE_LOCK_REL, {
                "protocol": "iteration03.r07.code_lock.v1",
                "files": fps,
                "bundle_sha256": digest(fps),
            })
            ok = R7RT.verify_code_lock(proj, require_lock=True)
            self.assertTrue(ok["verified"])

            (proj / "Iteration_03/code/core/hcl_das.py").write_text("x = 2\n")
            with self.assertRaises(RuntimeError) as err:
                R7RT.verify_code_lock(proj, require_lock=True)
            self.assertIn("lock violated", str(err.exception))

        # Verify model_args refuses to write into Iteration_03/results/r06_blind_5models
        bad_opts = types.SimpleNamespace(
            project_root=CODE.parents[1],
            model="qwen3.5-9b",
            legacy_code=None,
            output=CODE.parents[1] / "Iteration_03/results/r06_blind_5models/qwen3.5-9b",
            read_data=None,
            allow_unlocked_code=True,
        )
        with self.assertRaises(ValueError):
            R7RT.model_args(bad_opts)

    def test_stratified_boot_helper_computes_c3_minus_c2_and_non_llama_aggregates(self):
        bucket = R7T._make_joint_bucket()
        for bset, n_u in (("tqtest", 523), ("fq600", 300), ("fq772", 386)):
            for i in range(n_u):
                ukey = f"{bset}:{i}"
                for comp_name, _, _ in R7T.COMPARISONS:
                    for mode in ("solo", "combo"):
                        val = 2.0 if (comp_name == "c3_minus_c2" and i < 20) else 0.0
                        ju = bucket[comp_name][mode][bset]
                        ju["mid"][ukey] += val
                        ju["cons"][ukey] += int(val)
                        ju["low"] += int(val)
                        ju["high"] += int(val)
                        ju["mid_sum"] += val
                        if val > 0:
                            ju["eval_wins_mid"] += 1
        rep, rows = R7T._compute_stratified_boot(bucket, B=200, aggregate_label="NON_LLAMA_12_CELLS")
        agg = rep["c3_minus_c2"]["combo"]["NON_LLAMA_12_CELLS"]
        self.assertEqual(agg["n_units"], 1209)
        self.assertEqual(agg["mid"], 120.0)
        self.assertEqual(agg["unit_wins_mid"], 60)
        self.assertEqual(agg["unit_losses_mid"], 0)
        self.assertLess(agg["sign_test_p_one_sided_gt0"], 1e-15)
        self.assertTrue(any(r["scope"] == "NON_LLAMA_12_CELLS" for r in rows))

    def test_runner_stage_outputs_require_horizon_rollouts_artifact(self):
        self.assertIn("private/r07_horizon_rollouts.json", R7Run.STAGE_REQUIRED_OUTPUTS["capture"])
        # Overflow-proof sign test at n = 1,209 >= 1,024
        p_large = R7T.sign_test_one_sided_gt0(650, 559)
        self.assertTrue(0.0 < p_large < 0.01)


if __name__ == "__main__":
    unittest.main()
