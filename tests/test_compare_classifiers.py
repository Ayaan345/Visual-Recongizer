import unittest

from training.compare_classifiers import compare_reports


class CompareClassifierReportsTests(unittest.TestCase):
    def report(self, model, digest, sentiment_f1):
        return {
            "model": model,
            "held_out_ids_sha256": digest,
            "held_out_examples": 100,
            "held_out_partition": "test" if model == "laya" else "development",
            "prediction_coverage": 0.99,
            "tasks": {
                task: {
                    "accuracy": 0.9,
                    "macro_f1": sentiment_f1 if task == "sentiment" else 0.8,
                    "weighted_f1": 0.85,
                    "calibration": None,
                }
                for task in ("sentiment", "intent", "sarcasm")
            },
        }

    def test_compares_only_reports_on_identical_ordered_examples(self):
        result = compare_reports(
            self.report("laya", "same-digest", 0.7),
            self.report("kev", "same-digest", 0.8),
        )

        self.assertTrue(result["same_held_out_examples"])
        self.assertEqual(result["held_out_examples"], 100)
        self.assertEqual(result["tasks"]["sentiment"]["macro_f1_difference_kev_minus_laya"], 0.1)

    def test_rejects_different_held_out_example_sets(self):
        with self.assertRaisesRegex(ValueError, "same ordered example IDs"):
            compare_reports(
                self.report("laya", "digest-a", 0.7),
                self.report("kev", "digest-b", 0.8),
            )

    def test_rejects_mislabelled_model_reports(self):
        with self.assertRaisesRegex(ValueError, "one Laya report"):
            compare_reports(
                self.report("kev", "same", 0.7),
                self.report("kev", "same", 0.8),
            )


if __name__ == "__main__":
    unittest.main()
