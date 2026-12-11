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
                    "per_class": {
                        "positive": {
                            "precision": 0.9 if model == "laya" else 0.91,
                            "recall": 0.8 if model == "laya" else 0.9,
                            "f1": 0.85 if model == "laya" else 0.88,
                            "support": 50,
                        },
                        "negative": {
                            "precision": 0.8 if model == "laya" else 0.82,
                            "recall": 0.9 if model == "laya" else 0.92,
                            "f1": 0.85 if model == "laya" else 0.87,
                            "support": 50,
                        },
                    },
                    "calibration": {
                        "multiclass_brier": 0.12 if model == "laya" else 0.10,
                        "expected_calibration_error": 0.08 if model == "laya" else 0.06,
                    },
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
        self.assertEqual(result["engines"], {"laya": "Laya", "kev": "Kev"})
        self.assertEqual(result["held_out_examples"], 100)
        self.assertEqual(result["tasks"]["sentiment"]["macro_f1_difference_kev_minus_laya"], 0.1)

    def test_exposes_baseline_engine_names_in_comparison(self):
        laya = self.report("laya", "same-digest", 0.7)
        kev = self.report("kev", "same-digest", 0.8)
        laya["engine"] = "hashed_multinomial_naive_bayes"
        kev["engine"] = "local Kev checkpoint"

        result = compare_reports(laya, kev)

        self.assertEqual(
            result["engines"],
            {
                "laya": "hashed_multinomial_naive_bayes",
                "kev": "local Kev checkpoint",
            },
        )

    def test_reports_per_class_differences_and_calibration_deltas(self):
        result = compare_reports(
            self.report("laya", "same-digest", 0.7),
            self.report("kev", "same-digest", 0.8),
        )
        sentiment = result["tasks"]["sentiment"]

        self.assertEqual(sentiment["per_class"]["positive"]["kev_minus_laya"]["recall"], 0.1)
        self.assertEqual(
            sentiment["calibration_difference_kev_minus_laya"],
            {"multiclass_brier": -0.02, "expected_calibration_error": -0.02},
        )
        self.assertTrue(result["same_held_out_examples"])

    def test_adds_baseline_and_pairwise_metrics_when_given_a_baseline_report(self):
        laya = self.report("laya", "same-digest", 0.7)
        kev = self.report("kev", "same-digest", 0.8)
        baseline = self.report("laya", "same-digest", 0.75)
        baseline["engine"] = "hashed_multinomial_naive_bayes"
        baseline["classifier"] = "hashed_multinomial_naive_bayes"
        baseline["held_out_partition"] = "test"
        baseline["tasks"]["sentiment"]["accuracy"] = 0.78
        baseline["tasks"]["sentiment"]["macro_f1"] = 0.75
        baseline["tasks"]["sentiment"]["per_class"]["positive"]["recall"] = 0.85

        result = compare_reports(laya, kev, baseline)
        sentiment = result["tasks"]["sentiment"]

        self.assertEqual(result["schema"], "visual-recognizer.model-comparison.v2")
        self.assertEqual(result["engines"]["baseline"], "hashed_multinomial_naive_bayes")
        self.assertEqual(result["baseline_partition"], "test")
        self.assertEqual(sentiment["baseline"]["macro_f1"], 0.75)
        self.assertEqual(sentiment["accuracy_difference_baseline_minus_laya"], -0.12)
        self.assertEqual(sentiment["macro_f1_difference_baseline_minus_kev"], -0.05)
        self.assertEqual(
            sentiment["per_class"]["positive"]["baseline_minus_laya"]["recall"],
            0.05,
        )

    def test_rejects_baseline_report_with_different_held_out_examples(self):
        laya = self.report("laya", "same-digest", 0.7)
        kev = self.report("kev", "same-digest", 0.8)
        baseline = self.report("laya", "different-digest", 0.75)
        baseline["engine"] = "hashed_multinomial_naive_bayes"
        baseline["classifier"] = "hashed_multinomial_naive_bayes"

        with self.assertRaisesRegex(ValueError, "baseline and Laya/Kev reports"):
            compare_reports(laya, kev, baseline)

    def test_rejects_non_baseline_engine_in_optional_baseline_slot(self):
        laya = self.report("laya", "same-digest", 0.7)
        kev = self.report("kev", "same-digest", 0.8)
        baseline = self.report("laya", "same-digest", 0.75)
        baseline["engine"] = "local Laya checkpoint"

        with self.assertRaisesRegex(ValueError, "hashed Naive Bayes trainer"):
            compare_reports(laya, kev, baseline)

    def test_rejects_reports_with_different_index_sidecar_hashes(self):
        laya = self.report("laya", "same-digest", 0.7)
        kev = self.report("kev", "same-digest", 0.8)
        laya["dataset_fingerprints"] = {"held_out_index_sha256": "a" * 64}
        kev["dataset_fingerprints"] = {"held_out_index_sha256": "b" * 64}

        with self.assertRaisesRegex(ValueError, "different held-out index sidecars"):
            compare_reports(laya, kev)

    def test_marks_three_model_index_lineage_verified_when_sidecars_match(self):
        laya = self.report("laya", "same-digest", 0.7)
        kev = self.report("kev", "same-digest", 0.8)
        baseline = self.report("laya", "same-digest", 0.75)
        baseline["engine"] = "hashed_multinomial_naive_bayes"
        baseline["classifier"] = "hashed_multinomial_naive_bayes"
        laya["dataset_fingerprints"] = {"held_out_index_sha256": "a" * 64}
        kev["dataset_fingerprints"] = {"held_out_index_sha256": "a" * 64}
        baseline["dataset_fingerprints"] = {"held_out_index_sha256": "a" * 64}

        result = compare_reports(laya, kev, baseline)

        self.assertTrue(result["dataset_fingerprints"]["shared_index_verified"])
        self.assertEqual(
            result["dataset_fingerprints"]["shared_held_out_index_sha256"],
            "a" * 64,
        )

    def test_rejects_baseline_with_different_index_sidecar_hash(self):
        laya = self.report("laya", "same-digest", 0.7)
        kev = self.report("kev", "same-digest", 0.8)
        baseline = self.report("laya", "same-digest", 0.75)
        baseline["engine"] = "hashed_multinomial_naive_bayes"
        baseline["classifier"] = "hashed_multinomial_naive_bayes"
        laya["dataset_fingerprints"] = {"held_out_index_sha256": "a" * 64}
        kev["dataset_fingerprints"] = {"held_out_index_sha256": "a" * 64}
        baseline["dataset_fingerprints"] = {"held_out_index_sha256": "c" * 64}

        with self.assertRaisesRegex(ValueError, "baseline and Laya reports"):
            compare_reports(laya, kev, baseline)

    def test_rejects_validation_or_calibration_reports_in_held_out_slots(self):
        laya = self.report("laya", "same-digest", 0.7)
        kev = self.report("kev", "same-digest", 0.8)
        laya["held_out_partition"] = "validation"
        with self.assertRaisesRegex(ValueError, "Laya report must use"):
            compare_reports(laya, kev)

        laya = self.report("laya", "same-digest", 0.7)
        kev["held_out_partition"] = "calibration"
        with self.assertRaisesRegex(ValueError, "Kev report must use"):
            compare_reports(laya, kev)

    def test_rejects_mismatched_held_out_example_counts(self):
        laya = self.report("laya", "same-digest", 0.7)
        kev = self.report("kev", "same-digest", 0.8)
        kev["held_out_examples"] = 99

        with self.assertRaisesRegex(ValueError, "same held-out example count"):
            compare_reports(laya, kev)

    def test_rejects_baseline_validation_report_or_mismatched_count(self):
        laya = self.report("laya", "same-digest", 0.7)
        kev = self.report("kev", "same-digest", 0.8)
        baseline = self.report("laya", "same-digest", 0.75)
        baseline["engine"] = "hashed_multinomial_naive_bayes"
        baseline["classifier"] = "hashed_multinomial_naive_bayes"
        baseline["held_out_partition"] = "validation"

        with self.assertRaisesRegex(ValueError, "baseline report must use its held-out test"):
            compare_reports(laya, kev, baseline)

        baseline["held_out_partition"] = "test"
        baseline["held_out_examples"] = 99
        with self.assertRaisesRegex(ValueError, "same held-out example count"):
            compare_reports(laya, kev, baseline)

    def test_missing_metric_is_not_silently_treated_as_zero(self):
        laya = self.report("laya", "same-digest", 0.7)
        kev = self.report("kev", "same-digest", 0.8)
        laya["tasks"]["sentiment"].pop("macro_f1")

        result = compare_reports(laya, kev)

        self.assertIsNone(result["tasks"]["sentiment"]["macro_f1_difference_kev_minus_laya"])

    def test_requires_held_out_id_digest(self):
        laya = self.report("laya", None, 0.7)
        kev = self.report("kev", None, 0.8)
        with self.assertRaisesRegex(ValueError, "same ordered example IDs"):
            compare_reports(laya, kev)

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
