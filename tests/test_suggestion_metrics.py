import unittest

from app.suggestion_metrics import summarize_suggestion_agreement


def annotation(example_id, labels, predictions=None):
    record = {"example_id": example_id, "labels": labels}
    if predictions is not None:
        record["model_suggestion"] = {
            "model": "local Laya checkpoint",
            "suggestions": predictions,
        }
    return record


def prediction(label, probability, alternatives):
    return {
        "label": label,
        "probability": probability,
        "probabilities": alternatives,
    }


class SuggestionAgreementTests(unittest.TestCase):
    def test_reports_agreement_and_disagreement_by_field(self):
        annotations = {
            "one": annotation(
                "one",
                {"sentiment": "negative", "intent": "complaint", "sarcasm": "yes"},
                {
                    "sentiment": prediction("negative", 0.9, {
                        "positive": 0.02, "negative": 0.9, "neutral": 0.05, "mixed": 0.03
                    }),
                    "intent": prediction("other", 0.55, {
                        "praise": 0.05, "complaint": 0.2, "question": 0.05,
                        "purchase_intent": 0.05, "spam": 0.1, "other": 0.55
                    }),
                    "sarcasm": prediction("yes", 0.7, {"yes": 0.7, "no": 0.2, "uncertain": 0.1}),
                },
            )
        }

        report = summarize_suggestion_agreement(annotations)

        self.assertEqual(report["assisted_examples"], 1)
        self.assertEqual(report["compared_decisions"], 3)
        self.assertEqual(report["agreed_decisions"], 2)
        self.assertAlmostEqual(report["agreement_rate"], 2 / 3, places=4)
        self.assertEqual(report["per_field"]["intent"]["disagreed"], 1)
        self.assertEqual(report["per_field"]["sentiment"]["confidence_bands"]["high"]["agreed"], 1)

    def test_ignores_missing_labels_invalid_predictions_and_unassisted_examples(self):
        annotations = {
            "unassisted": annotation(
                "unassisted",
                {"sentiment": "positive", "intent": "praise", "sarcasm": "no"},
            ),
            "invalid": annotation(
                "invalid",
                {"sentiment": "positive", "intent": "praise", "sarcasm": "no"},
                {"sentiment": {"label": "fantastic", "probability": 1.2}},
            ),
            "partial": annotation(
                "partial",
                {"sentiment": "positive", "intent": None, "sarcasm": "no"},
                {"sentiment": prediction("positive", 0.8, {
                    "positive": 0.8, "negative": 0.05, "neutral": 0.1, "mixed": 0.05
                })},
            ),
        }

        report = summarize_suggestion_agreement(annotations)

        self.assertEqual(report["assisted_examples"], 1)
        self.assertEqual(report["compared_decisions"], 1)
        self.assertEqual(report["agreement_rate"], 1.0)
        self.assertEqual(report["per_field"]["intent"]["compared"], 0)

    def test_reports_laya_and_kev_independently_for_same_human_review(self):
        labels = {"sentiment": "negative", "intent": "complaint", "sarcasm": "yes"}
        laya = annotation(
            "multi", labels,
            {
                "sentiment": prediction("negative", 0.82, {
                    "positive": 0.05, "negative": 0.82, "neutral": 0.08, "mixed": 0.05
                }),
                "intent": prediction("complaint", 0.80, {
                    "praise": 0.02, "complaint": 0.80, "question": 0.05,
                    "purchase_intent": 0.03, "spam": 0.02, "other": 0.08
                }),
                "sarcasm": prediction("yes", 0.61, {"yes": 0.61, "no": 0.24, "uncertain": 0.15}),
            },
        )["model_suggestion"]
        kev = {
            "model": "local Kev checkpoint",
            "suggestions": {
                "sentiment": prediction("positive", 0.55, {
                    "positive": 0.55, "negative": 0.2, "neutral": 0.2, "mixed": 0.05
                }),
                "intent": prediction("complaint", 0.70, {
                    "praise": 0.05, "complaint": 0.70, "question": 0.1,
                    "purchase_intent": 0.05, "spam": 0.05, "other": 0.05
                }),
                "sarcasm": prediction("no", 0.55, {"yes": 0.25, "no": 0.55, "uncertain": 0.2}),
            },
        }
        annotations = {
            "multi": {
                "labels": labels,
                "model_suggestions": {"laya": laya, "kev": kev},
            }
        }

        report = summarize_suggestion_agreement(annotations)

        self.assertAlmostEqual(report["per_model"]["laya"]["agreement_rate"], 1.0)
        self.assertAlmostEqual(report["per_model"]["kev"]["agreement_rate"], 1 / 3, places=4)
        self.assertEqual(report["per_model"]["laya"]["compared_decisions"], 3)
        self.assertEqual(report["per_model"]["kev"]["disagreed_decisions"], 2)
        self.assertEqual(report["assisted_examples"], 2)
        self.assertEqual(report["compared_decisions"], 6)
        self.assertEqual(report["per_model"]["laya"]["agreement_rate"], 1.0)

    def test_tracks_cpu_baseline_reviewer_agreement_separately(self):
        labels = {"sentiment": "negative", "intent": "complaint", "sarcasm": "yes"}
        predictions = {
            "sentiment": prediction("negative", 0.82, {
                "positive": 0.05, "negative": 0.82, "neutral": 0.08, "mixed": 0.05
            }),
            "intent": prediction("complaint", 0.80, {
                "praise": 0.02, "complaint": 0.80, "question": 0.05,
                "purchase_intent": 0.03, "spam": 0.02, "other": 0.08
            }),
            "sarcasm": prediction("no", 0.61, {
                "yes": 0.24, "no": 0.61, "uncertain": 0.15
            }),
        }
        report = summarize_suggestion_agreement({
            "baseline": {
                "labels": labels,
                "model_suggestions": {
                    "baseline": {
                        "model": "local hashed Naive Bayes baseline",
                        "suggestions": predictions,
                    }
                },
            }
        })

        baseline = report["per_model"]["baseline"]
        self.assertEqual(baseline["compared_decisions"], 3)
        self.assertEqual(baseline["agreed_decisions"], 2)
        self.assertAlmostEqual(baseline["agreement_rate"], 2 / 3, places=4)

    def test_empty_history_returns_null_rates_without_errors(self):
        report = summarize_suggestion_agreement({})

        self.assertEqual(report["assisted_examples"], 0)
        self.assertEqual(report["compared_decisions"], 0)
        self.assertIsNone(report["agreement_rate"])
        self.assertIsNone(report["per_field"]["sarcasm"]["agreement_rate"])
        self.assertIn("not independent ground-truth accuracy", report["note"])




    def test_selective_abstentions_are_not_counted_as_model_human_agreement(self):
        annotations = {
            "abstained": {
                "labels": {
                    "sentiment": "negative",
                    "intent": "complaint",
                    "sarcasm": "yes",
                },
                "model_suggestions": {
                    "laya": {
                        "model": "local Laya checkpoint",
                        "suggestions": {
                            "sentiment": {
                                "label": "positive",
                                "probability": 0.55,
                                "probabilities": {
                                    "positive": 0.55, "negative": 0.25, "neutral": 0.1, "mixed": 0.1
                                },
                                "abstained": True,
                            },
                            "intent": {
                                "label": "complaint",
                                "probability": 0.95,
                                "probabilities": {
                                    "praise": 0.01, "complaint": 0.95, "question": 0.01,
                                    "purchase_intent": 0.01, "spam": 0.01, "other": 0.01
                                },
                                "abstained": False,
                            },
                        },
                    }
                },
            }
        }
        report = summarize_suggestion_agreement(annotations)
        laya = report["per_model"]["laya"]
        self.assertEqual(laya["compared_decisions"], 1)
        self.assertEqual(laya["abstained_decisions"], 1)
        self.assertEqual(laya["eligible_decisions"], 2)
        self.assertEqual(laya["decision_coverage"], 0.5)
        self.assertEqual(laya["per_field"]["sentiment"]["compared"], 0)
        self.assertEqual(laya["per_field"]["sentiment"]["abstained"], 1)
        self.assertEqual(laya["per_field"]["intent"]["compared"], 1)


if __name__ == "__main__":
    unittest.main()
