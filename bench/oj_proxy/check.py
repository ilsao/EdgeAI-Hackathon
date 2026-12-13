"""Small deterministic fixtures for the proxy's scoring, pairing and report."""

import unittest

from analysis import analyze
from config import NAMES
from diagnostics import binary_check, paired_timing, small_panels
from metrics import aggregate, agreement, per_answer
from report import check_cost, summarize


def outcome(ok):
    return per_answer("B" if ok else "A", ["B"])


def sample(i, mode):
    # The same 30 IDs have opposite B vs C gaps in the two modes.
    base = i % 3 != 2
    pred = [i < n for n in (10, 15, 12, 20, 19)]
    if mode == "prompt":
        pred[1] = i < 12
        pred[2] = i < 15
    return {
        "id": str(i),
        "kind": "multi",
        "bin": "4-8k",
        "mode": mode,
        "bf16": outcome(base),
        "versions": {
            name: {**outcome(bit), "agreement": int(bit == base)}
            for name, bit in zip(NAMES, pred, strict=True)
        },
    }


class Checks(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(per_answer(" A ", [" b ", "a"]), outcome(True))
        self.assertEqual(agreement(" A ", "a"), 0)
        self.assertEqual(per_answer("12", "2")["contains"], 1)
        self.assertEqual(per_answer("12", "2")["exact"], 0)
        self.assertEqual(per_answer("a", "b")["normalized"], 0)
        self.assertEqual(per_answer("The red car.", "red car")["normalized"], 1)
        self.assertEqual(per_answer("−20.5%", "20.5%")["normalized"], 0)
        self.assertEqual(per_answer("橘子", "橘色")["f1"], 0.5)
        self.assertEqual(per_answer("a a b", "a b b")["f1"], 2 / 3)
        with self.assertRaises(ValueError):
            per_answer("a", [" "])

    def test_retention(self):
        row = sample(0, "delayed")
        wrong = sample(2, "delayed")
        row["versions"]["fit176"] = {**outcome(False), "agreement": 0}
        self.assertIsNone(aggregate([wrong])["fit176"]["exact"]["performance"])
        exact = aggregate([row, wrong])["fit176"]["exact"]
        self.assertEqual((exact["performance"], exact["retention"]), (100, 0))
        self.assertEqual((exact["losses"], exact["gains"]), (1, 1))

    def test_paired(self):
        rows = [sample(i, m) for i in range(30) for m in ("delayed", "prompt")]
        modes = analyze(rows)["modes"]
        mixed = modes["mixed"]
        self.assertEqual((mixed["n"], mixed["answers"]), (30, 60))

        def exact(m):
            return modes[m]["distributions"]["observed"]["metrics"]["exact"]

        self.assertTrue(exact("delayed")["b_gt_c_gt_a"])
        self.assertFalse(exact("prompt")["b_gt_c_gt_a"])
        self.assertFalse(exact("mixed")["b_gt_c_gt_a"])
        self.assertEqual(exact("mixed")["bootstrap_b_gt_c_gt_a"], 0)
        self.assertAlmostEqual(
            paired_timing(rows)["exact"]["delayed_minus_prompt_B_minus_C_pp"], 30
        )
        self.assertIn("missing_tasks", mixed["distributions"]["target"])
        panels = small_panels(rows)["modes"]
        self.assertEqual(panels["delayed"]["exact"]["b_gt_c_gt_a"], 1)
        self.assertEqual(panels["prompt"]["exact"]["b_gt_c_gt_a"], 0)
        with self.assertRaises(ValueError):
            analyze([rows[0]] * 2)

    def test_budget(self):
        cost = {
            "n": 5000,
            "raw": 737280000,
            "size": 2000000,
            "visible": 100,
            "encode_peak": 2**30,
            "decode_peak": 2**31,
            "pre": 1.0,
            "compress": 50,
            "dump": 1.0,
            "load": 1.0,
            "restore": 2.0,
            "decode": 5,
        }
        check_cost(cost, 5000)
        stats = summarize([cost, {**cost, "size": 4000000, "decode": 6}])
        self.assertEqual(stats["ratio"], 245.76)
        self.assertEqual((stats["masked_packets"], stats["timeouts"]), (2, 1))
        self.assertEqual(stats["max_time"], 61)
        self.assertFalse(
            any(r["compatible"] for r in binary_check()["equal_weight_binary"].values())
        )


if __name__ == "__main__":
    unittest.main()
