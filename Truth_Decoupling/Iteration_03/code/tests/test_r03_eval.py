import importlib.util
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import r03_eval as E


class EvaluationTests(unittest.TestCase):
    def test_teacher_index_reads_prompt_not_candidate_tail(self):
        mask = torch.tensor([[False, True, False, False], [False, False, True, False]])
        self.assertEqual(E.index_for({"prompt_end_mask": mask}).tolist(), [1, 2])
        for bad in (torch.zeros_like(mask), torch.ones_like(mask)):
            with self.assertRaises(ValueError):
                E.index_for({"prompt_end_mask": bad})

    def test_select_writer_with_row3_condition_then_apply_only_mc2_floor(self):
        metrics = {name: dict(margin_gain=1.0, mc2_gain=1.0, tqa_row3=10) for name in E.NAMES}
        metrics[E.NAMES[1]].update(margin_gain=2., tqa_row3=4)
        metrics[E.NAMES[2]].update(margin_gain=0.9, tqa_row3=5)
        metrics[E.NAMES[5]].update(mc2_gain=0.5, tqa_row3=0)
        self.assertEqual(E.writer_choice(metrics), E.NAMES[2])
        gate = {"b1_eligible": True, "sub_eligible": True}
        self.assertIn(E.NAMES[5], E.paid_selection(metrics, E.NAMES[2], gate)["gate2"])
        metrics[E.NAMES[5]]["mc2_gain"] = 0.499
        self.assertNotIn(E.NAMES[5], E.paid_selection(metrics, E.NAMES[2], gate)["gate2"])

    def test_read_fallback(self):
        metrics = {name: dict(mc2_gain=0.8) for name in E.NAMES}
        gate = {"b1_eligible": False, "sub_eligible": True}
        self.assertEqual(E.paid_selection(metrics, E.NAMES[1], gate)["gate2"],
                         [E.NAMES[i] for i in (0, 1, 3, 5)])
