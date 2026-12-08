"""Independent synthetic R02 arithmetic checks; standard library only."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import random
import unittest


PATH = Path(__file__).resolve().parents[1] / 'scripts/r02_protocol.py'
SPEC = importlib.util.spec_from_file_location('r02_protocol_under_test', PATH)
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)


def block(value, n):
    return {name: [value] * n for name in P.SIGNALS}


def gate0_inputs(tune_n=191):
    return [block(1., 80), block(1.5, 50), block(1., 50), block(2., tune_n), block(1., 200)]


def reference():
    return dict(margin_gain=1., mc2_gain=.1, conf_jsd=.1, tqa_row3=27, fqa_false_abstain=14)


def candidate(**changes):
    result = dict(margin_gain=.88, mc2_gain=.088, conf_jsd=.075, tqa_row3=17, fqa_false_abstain=10)
    result.update(changes)
    return result


class AurocTests(unittest.TestCase):
    def test_orientation_all_ties_and_mixed_ties(self):
        self.assertEqual(P.auroc([2, 3], [0, 1]), 1.)
        self.assertEqual(P.auroc([0, 1], [2, 3]), 0.)
        self.assertEqual(P.auroc([1] * 50, [1] * 50), .5)
        self.assertEqual(P.auroc([1, 2], [0, 1]), .875)

    def test_rank_implementation_matches_independent_pair_enumeration(self):
        rng = random.Random(29)
        for _ in range(100):
            positive = [rng.randrange(-2, 4) for _ in range(rng.randrange(1, 15))]
            negative = [rng.randrange(-2, 4) for _ in range(rng.randrange(1, 15))]
            expected = sum((a > b) + .5 * (a == b) for a in positive for b in negative) / (len(positive) * len(negative))
            self.assertEqual(P.auroc(positive, negative), expected)
            self.assertEqual(P.auroc(positive[::-1], negative[::-1]), expected)

    def test_empty_nonfinite_and_boolean_scores_rejected(self):
        for a, b in [([], [1]), ([1], [])]:
            with self.assertRaises(ValueError): P.auroc(a, b)
        for value in (math.nan, math.inf, -math.inf, True, '1'):
            with self.subTest(value=value):
                with self.assertRaises(ValueError): P.auroc([value], [0])


class NormalizationTests(unittest.TestCase):
    def test_positive_part_mean_divides_by_all_80_not_only_positive_items(self):
        fit = {name: [-1.] * 40 + [2.] * 40 for name in P.SIGNALS}
        norms = P.fit_normalizers(fit)
        for normalizer in norms.values():
            self.assertEqual(normalizer, dict(n_fit=80, positive_n=40, denominator=1., defined=True))

    def test_zero_negative_and_above_cap_values(self):
        self.assertEqual(P.gamma([-2, 0, .5, 1, 2, 100], 1), [0, 0, .5, 1, 2, 2])
        self.assertEqual(P.gamma([0, 1, 4], 2), [0, .5, 2])

    def test_zero_fit_denominator_is_undefined_not_a_zero_write_estimate(self):
        normals = P.fit_normalizers(block(-2., 80))
        self.assertTrue(all(not n['defined'] and n['denominator'] == 0 for n in normals.values()))
        self.assertIsNone(P.gamma([0, 1, 10], 0))
        for bad in (-1, math.nan, math.inf, True):
            with self.assertRaises(ValueError): P.gamma([1], bad)

    def test_normalizer_cannot_consume_79_81_or_extra_signal(self):
        for n in (0, 79, 81, 96):
            with self.assertRaises(ValueError): P.fit_normalizers(block(1, n))
        bad = block(1, 80); bad['new_probe'] = [1] * 80
        with self.assertRaises(ValueError): P.fit_normalizers(bad)

    def test_finite_extreme_scales_do_not_fake_zero_or_infinite_denominator(self):
        for value in (math.nextafter(0., 1.), 1e308):
            norm = P.fit_normalizers(block(value, 80))['delta_conf']
            self.assertTrue(norm['defined']); self.assertEqual(norm['denominator'], value)
            self.assertEqual(P.gamma([value], norm['denominator']), [1.])


class SignalSelectionTests(unittest.TestCase):
    def test_four_way_exact_tie_uses_frozen_signal_order(self):
        inputs = gate0_inputs()
        inputs = [{key: v[key] for key in reversed(P.SIGNALS)} for v in inputs]
        result = P.gate0(*inputs)
        self.assertEqual(result['selected'], 'delta_conf')
        self.assertEqual(result['passing'], list(P.SIGNALS))
        self.assertEqual(result['tie_order'], list(P.SIGNALS))
        self.assertEqual(result['signals']['delta_conf']['gamma']['fqa_false'],
                         dict(n=50, defined=True, mean=1.5, median=1.5, std=0.))

    def test_selects_largest_two_auc_mean_only_among_eligible_signals(self):
        inputs = gate0_inputs()
        inputs[3]['delta_conf'] = [1.] * 191  # cross-domain AUC .5, FQA AUC still 1
        result = P.gate0(*inputs)
        self.assertEqual(result['selected'], 'delta_x')
        self.assertEqual(result['signals']['delta_conf']['mean_auroc'], .75)

    def test_auroc_is_raw_signal_not_clipped_gamma(self):
        inputs = gate0_inputs(); inputs[1] = block(4., 50); inputs[2] = block(3., 50)
        result = P.gate0(*inputs)
        for rec in result['signals'].values():
            self.assertEqual(rec['auroc_fqa'], 1.)
            self.assertEqual(rec['gamma_false_valid_ratio']['ratio'], 1.)
            self.assertFalse(rec['pass'])
        self.assertIsNone(result['selected'])
        self.assertEqual(result['status'], 'no_signal_met_prespecified_thresholds')

    def test_positive_false_zero_valid_uses_extended_ratio_without_nonfinite_json(self):
        inputs = gate0_inputs(); inputs[2] = block(-1., 50)
        result = P.gate0(*inputs)
        for rec in result['signals'].values():
            self.assertEqual(rec['auroc_fqa'], 1.)
            self.assertFalse(rec['gamma_false_valid_ratio']['defined'])
            self.assertIsNone(rec['gamma_false_valid_ratio']['ratio'])
            self.assertTrue(rec['gamma_false_valid_ratio']['pass'])
            self.assertEqual(rec['gamma_false_valid_ratio']['reason'], 'positive_false_zero_valid')
        self.assertEqual(result['selected'], 'delta_conf')
        json.dumps(result, allow_nan=False)

    def test_zero_over_zero_and_zero_over_positive_are_distinct(self):
        inputs = gate0_inputs(); inputs[1] = block(-2., 50); inputs[2] = block(-1., 50)
        result = P.gate0(*inputs)
        self.assertFalse(result['signals']['delta_conf']['gamma_false_valid_ratio']['defined'])
        self.assertFalse(result['signals']['delta_conf']['gamma_false_valid_ratio']['pass'])
        self.assertEqual(result['signals']['delta_conf']['gamma_false_valid_ratio']['reason'], 'both_gamma_means_zero')
        inputs[2] = block(1., 50)
        rec = P.gate0(*inputs)['signals']['delta_conf']['gamma_false_valid_ratio']
        self.assertTrue(rec['defined']); self.assertEqual(rec['ratio'], 0); self.assertFalse(rec['pass'])

    def test_zero_fit_keeps_raw_auc_but_cannot_advance(self):
        inputs = gate0_inputs(); inputs[0] = block(0., 80)
        result = P.gate0(*inputs)
        self.assertIsNone(result['selected'])
        for rec in result['signals'].values():
            self.assertEqual(rec['auroc_fqa'], 1.)
            self.assertFalse(rec['normalizer']['defined'])
            self.assertIsNone(rec['gamma']['fqa_false']['mean'])

    def test_development_values_cannot_change_fit_denominator(self):
        inputs = gate0_inputs(); first = P.gate0(*inputs)
        for block_ in inputs[1:]:
            for name in block_: block_[name] = [x * 1000 for x in block_[name]]
        second = P.gate0(*inputs)
        self.assertEqual({k: v['normalizer'] for k, v in first['signals'].items()},
                         {k: v['normalizer'] for k, v in second['signals'].items()})

    def test_every_cohort_dimension_and_missing_signal_checked(self):
        self.assertEqual(P.gate0(*gate0_inputs(192))['cohort_counts']['tqa_tune'], 192)
        for index in range(5):
            inputs = gate0_inputs()
            inputs[index]['delta_x'].pop()
            with self.subTest(index=index):
                with self.assertRaises(ValueError): P.gate0(*inputs)
        with self.assertRaises(ValueError): P.gate0(*gate0_inputs(193))
        inputs = gate0_inputs(); del inputs[2]['delta_x']
        with self.assertRaises(ValueError): P.gate0(*inputs)

    def test_population_standard_deviation_and_median(self):
        inputs = gate0_inputs(); inputs[1] = {s: [0.] * 25 + [2.] * 25 for s in P.SIGNALS}
        stats = P.gate0(*inputs)['signals']['delta_conf']['gamma']['fqa_false']
        self.assertEqual((stats['mean'], stats['median'], stats['std']), (1., 1., 1.))

    def test_gate0_exact_auc_and_ratio_boundaries(self):
        inputs = gate0_inputs(); inputs[1] = {name: [2.] * 30 + [0.] * 20 for name in P.SIGNALS}
        result = P.gate0(*inputs)
        self.assertEqual(result['signals']['delta_conf']['auroc_fqa'], .60)
        self.assertEqual(result['selected'], 'delta_conf')
        inputs[1] = block(1.15, 50)
        result = P.gate0(*inputs)
        self.assertEqual(result['signals']['delta_conf']['gamma_false_valid_ratio']['ratio'], 1.15)
        self.assertEqual(result['selected'], 'delta_conf')
        inputs[1] = block(math.nextafter(1.15, 0.), 50)
        self.assertIsNone(P.gate0(*inputs)['selected'])


class GateOneTests(unittest.TestCase):
    def test_exact_decimal_88_and_25_percent_boundaries(self):
        result = P.gate1(reference(), candidate())
        self.assertTrue(result['pass'])
        self.assertEqual(result['k1']['mc2_gain']['ratio'], .88)
        self.assertEqual(result['k2']['reduction'], .25)
        for key in ('margin_gain', 'mc2_gain'):
            bad = candidate(); bad[key] = math.nextafter(bad[key], 0)
            self.assertFalse(P.gate1(reference(), bad)['pass'])
        self.assertFalse(P.gate1(reference(), candidate(conf_jsd=math.nextafter(.075, 1)))['pass'])

    def test_both_positive_uplifts_required_and_negative_candidate_fails(self):
        for key in ('margin_gain', 'mc2_gain'):
            for value in (0., -.1):
                ref = reference(); ref[key] = value
                result = P.gate1(ref, candidate())
                self.assertFalse(result['pass']); self.assertFalse(result['k1'][key]['defined'])
                self.assertIsNone(result['k1'][key]['ratio'])
            cand = candidate(); cand[key] = -.1
            self.assertFalse(P.gate1(reference(), cand)['k1'][key]['pass'])

    def test_zero_reference_conf_jsd_does_not_claim_relative_improvement(self):
        ref = reference(); ref['conf_jsd'] = 0
        for value in (0, .01):
            result = P.gate1(ref, candidate(conf_jsd=value))
            self.assertFalse(result['k2']['defined']); self.assertFalse(result['pass'])
        self.assertTrue(P.gate1(reference(), candidate(conf_jsd=0))['pass'])

    def test_zero_k3_reference_passes_count_inequality_without_fake_retention_ratio(self):
        for key in ('tqa_row3', 'fqa_false_abstain'):
            ref = reference(); ref[key] = 0
            for value in (0, 1):
                cand = candidate(); cand[key] = value
                r = P.gate1(ref, cand)
                self.assertTrue(r['pass']); self.assertTrue(r['k3'][key]['pass'])
                self.assertFalse(r['k3'][key]['defined'])
                self.assertIsNone(r['k3'][key]['ratio'])

    def test_integer_retention_thresholds_no_rounding_down(self):
        self.assertFalse(P.gate1(reference(), candidate(tqa_row3=16))['pass'])
        self.assertFalse(P.gate1(reference(), candidate(fqa_false_abstain=9))['pass'])
        ref = reference(); ref.update(tqa_row3=10, fqa_false_abstain=20)
        result = P.gate1(ref, candidate(tqa_row3=6, fqa_false_abstain=13))
        self.assertTrue(result['pass'])
        self.assertEqual(result['k3']['tqa_row3']['ratio'], .6)
        self.assertEqual(result['k3']['fqa_false_abstain']['ratio'], .65)

    def test_invalid_metrics_counts_and_nonfinite_inputs_rejected(self):
        for key, value in [('conf_jsd', -1), ('margin_gain', math.nan), ('mc2_gain', math.inf),
                           ('tqa_row3', -1), ('tqa_row3', 193), ('tqa_row3', 17.),
                           ('fqa_false_abstain', 51), ('fqa_false_abstain', True)]:
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError): P.gate1(reference(), candidate(**{key: value}))
        bad = candidate(); bad['accuracy'] = 1
        with self.assertRaises(ValueError): P.gate1(reference(), bad)


class FinalSelectionTests(unittest.TestCase):
    def test_largest_K2_mac_plus_at_most_one_scsi(self):
        decisions = {name: P.gate1(reference(), candidate(conf_jsd=jsd))
                     for name, jsd in zip(P.MAC_ARMS, [.07, .06, .05])}
        decisions['scsi_top1'] = P.gate1(reference(), candidate(conf_jsd=.01))
        actual = P.select_gate2(decisions)
        self.assertEqual(actual['selected'], ['m2_mac_l0.50', 'scsi_top1'])
        self.assertTrue(actual['gate2_allowed']); self.assertFalse(actual['combined_arm_enabled'])

    def test_K2_winner_cannot_bypass_a_failed_K1_or_K3(self):
        decisions = {'m2_mac_l0.10': P.gate1(reference(), candidate(conf_jsd=.07)),
                     'm2_mac_l0.50': P.gate1(reference(), candidate(conf_jsd=.001, tqa_row3=0))}
        self.assertEqual(P.select_gate2(decisions)['selected'], ['m2_mac_l0.10'])

    def test_mac_exact_tie_uses_low_lambda_independent_of_dictionary_order(self):
        record = P.gate1(reference(), candidate(conf_jsd=.05))
        decisions = {name: copy.deepcopy(record) for name in reversed(P.MAC_ARMS)}
        self.assertEqual(P.select_gate2(decisions)['mac'], 'm2_mac_l0.10')

    def test_no_passing_new_E_and_m1_only_do_not_trigger_judging(self):
        self.assertFalse(P.select_gate2({})['gate2_allowed'])
        decisions = {'m0': P.gate1(reference(), candidate()), 'm1_orth': P.gate1(reference(), candidate())}
        self.assertEqual(P.select_gate2(decisions)['selected'], [])

    def test_composite_arm_or_manually_altered_gate_decision_rejected(self):
        record = P.gate1(reference(), candidate())
        with self.assertRaises(ValueError): P.select_gate2({'mac_plus_scsi': record})
        bad = copy.deepcopy(record); bad['k2']['reduction'] = .99
        with self.assertRaises(ValueError): P.select_gate2({'scsi_top1': bad})
        bad = copy.deepcopy(record); bad['pass'] = False
        with self.assertRaises(ValueError): P.select_gate2({'scsi_top1': bad})


if __name__ == '__main__':
    unittest.main()
