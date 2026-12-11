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

    def test_empty_history_returns_null_rates_without_errors(self):
        report = summarize_suggestion_agreement({})

        self.assertEqual(report["assisted_examples"], 0)
        self.assertEqual(report["compared_decisions"], 0)
        self.assertIsNone(report["agreement_rate"])
        self.assertIsNone(report["per_field"]["sarcasm"]["agreement_rate"])
        self.assertIn("not independent ground-truth accuracy", report["note"])


if __name__ == "__main__":
    unittest.main()
