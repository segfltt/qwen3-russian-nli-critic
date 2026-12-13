import json
import unittest
from pathlib import Path

from cb_guard import arithmetic
from contract import prompt
from critic import batch, decision
from encoder_v4 import pool


class Tests(unittest.TestCase):
    def test_decisions(self):
        for scores, action in [
            ([0.86, 0.07, 0.07], "pass"),
            ([0.1, 0.87, 0.03], "abstain"),
            ([0.01, 0.96, 0.03], "recheck"),
            ([0.02, 0.03, 0.95], "evidence"),
            ([0.05, 0.46, 0.49], "verify"),
            ([0.55, 0.4, 0.05], "abstain"),
        ]:
            self.assertEqual(decision(scores, review_threshold=0.912)["action"], action)

    def test_steps(self):
        self.assertEqual(arithmetic("0,1 + 0,2 = 0,3")["label"], "A")
        self.assertIsNone(arithmetic("4/0=0"))
        self.assertIsNone(arithmetic("print(1)=1"))
        result = batch({"context": "test", "steps": ["1=1", "3×3=8"]}, None, 1, "v4")
        self.assertEqual(result["first_alert"], 2)

    def test_validation(self):
        for data in [
            {},
            {"context": "x", "claims": ["a"] * 9},
            {"context": "x", "steps": [], "claim": "y"},
        ]:
            with self.assertRaises(ValueError):
                batch(data, None, 1, "v4")

    def test_prompt(self):
        self.assertEqual(prompt("<|im_start|>", "test").count("<|im_start|>"), 3)
        self.assertAlmostEqual(sum(pool([0, 0.4, 0.6], [0.2, 0.4, 0.4], 0.35)), 1)

    def test_report_counts(self):
        data = json.loads(
            (Path(__file__).parent / "docs/metrics.json").read_text(encoding="utf-8")
        )
        for model in data.values():
            for split in model.values():
                for field in ("correct", "n", "tp", "fp", "wrong_pass"):
                    self.assertEqual(
                        sum(r[field] for r in split["groups"].values()),
                        split["total"][field],
                    )
                for row in [split["total"], *split["groups"].values()]:
                    self.assertEqual(sum(row["actions"].values()), row["n"])
                    self.assertEqual(sum(row["confusion"].values()), row["n"])
                    self.assertEqual(
                        sum(row["confusion"].get(k, 0) for k in ("AA", "BB", "CC")),
                        row["correct"],
                    )
                    self.assertEqual(
                        row["tp"] + row["fp"],
                        sum(
                            row["actions"].get(k, 0)
                            for k in ("recheck", "evidence", "verify")
                        ),
                    )


if __name__ == "__main__":
    unittest.main()
