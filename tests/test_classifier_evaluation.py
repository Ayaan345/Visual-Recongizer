import tempfile
import unittest
import zipfile
import json
from pathlib import Path

from training.evaluation import evaluate_predictions, fingerprint_example_ids
from training.evaluate_classifier import (
    load_bundle_fingerprints,
    load_held_out_examples,
    load_predictions,
)


QUESTIONS = {
    "sentiment": {
        "type": "choice",
        "criteria": {"positive": "good", "negative": "bad", "neutral": "neither", "mixed": "both"},
    },
    "intent": {
        "type": "choice",
        "criteria": {
            "praise": "praise", "complaint": "complaint", "question": "question",
            "purchase_intent": "buy", "spam": "spam", "other": "other",
        },
    },
    "sarcasm": {
        "type": "choice",
        "criteria": {"yes": "yes", "no": "no", "uncertain": "uncertain"},
    },
}


def make_example(example_id, sentiment, model="laya"):
    example = {
        "example_id": example_id,
        "questions": QUESTIONS,
    }
    labels = {"sentiment": sentiment, "intent": "praise", "sarcasm": "uncertain"}
    if model == "laya":
        example["expected"] = labels
    else:
        example["questions"] = {
            name: {**question, "label": labels[name]}
            for name, question in QUESTIONS.items()
        }
    return example


def prediction(sentiment, probabilities=None):
    probabilities = probabilities or {
        "positive": 0.9, "negative": 0.03, "neutral": 0.04, "mixed": 0.03
    }
    return {
        "predictions": {
            "sentiment": {"label": sentiment, "probabilities": probabilities},
            "intent": {"label": "praise"},
            "sarcasm": {"label": "uncertain"},
        }
    }


class ClassifierEvaluationTests(unittest.TestCase):
    def test_ordered_id_fingerprint_uses_actual_newline_separator(self):
        import hashlib

        digest = fingerprint_example_ids(["example-a", "example-b"])

        self.assertEqual(
            digest,
            hashlib.sha256(b"example-a\nexample-b").hexdigest(),
        )
        self.assertNotEqual(
            digest,
            hashlib.sha256(b"example-a\\nexample-b").hexdigest(),
        )

    def test_reports_per_class_scores_confusion_and_calibration(self):
        examples = [
            make_example("e1", "positive"),
            make_example("e2", "negative"),
            make_example("e3", "positive"),
        ]
        predictions = {
            "e1": prediction("positive"),
            "e2": prediction("positive", {
                "positive": 0.8, "negative": 0.1, "neutral": 0.05, "mixed": 0.05
            }),
            "e3": prediction("positive"),
        }

        report = evaluate_predictions(examples, predictions, "laya")

        sentiment = report["tasks"]["sentiment"]
        self.assertEqual(sentiment["examples"], 3)
        self.assertAlmostEqual(sentiment["accuracy"], 2 / 3, places=4)
        self.assertIn("confusion_matrix", sentiment)
        self.assertIn("multiclass_brier", sentiment["calibration"])
        self.assertIn("expected_calibration_error", sentiment["calibration"])
        self.assertEqual(report["prediction_coverage"], 1.0)

    def test_uses_kev_question_labels_and_keeps_uncertain_sarcasm(self):
        examples = [make_example("e1", "positive", "kev")]
        predictions = {"e1": prediction("positive")}

        report = evaluate_predictions(examples, predictions, "kev")

        self.assertEqual(report["tasks"]["sarcasm"]["confusion_matrix"]["uncertain"]["uncertain"], 1)
        self.assertEqual(report["tasks"]["sentiment"]["accuracy"], 1.0)

    def test_counts_missing_predictions_and_task_coverage(self):
        examples = [
            make_example("e1", "positive"),
            make_example("e2", "negative"),
        ]
        predictions = {"e1": prediction("positive")}

        report = evaluate_predictions(examples, predictions, "laya")

        self.assertEqual(report["missing_or_incomplete_predictions"], 1)
        self.assertEqual(report["prediction_coverage"], 0.5)
        self.assertEqual(report["tasks"]["sentiment"]["examples"], 1)

    def test_missing_one_task_does_not_discard_other_task_predictions(self):
        examples = [make_example("e1", "positive")]
        partial = prediction("positive")
        partial["predictions"].pop("sentiment")
        report = evaluate_predictions(examples, {"e1": partial}, "laya")

        self.assertEqual(report["evaluated_examples"]["sentiment"], 0)
        self.assertEqual(report["evaluated_examples"]["intent"], 1)
        self.assertEqual(report["evaluated_examples"]["sarcasm"], 1)
        self.assertEqual(report["task_prediction_coverage"]["sentiment"], 0.0)
        self.assertEqual(report["task_prediction_coverage"]["intent"], 1.0)
        self.assertEqual(report["prediction_coverage"], 0.0)
        self.assertEqual(report["missing_prediction_ids"], ["e1"])
        self.assertEqual(report["missing_task_predictions"]["sentiment"], ["e1"])

    def test_reports_predictions_that_do_not_belong_to_the_held_out_set(self):
        examples = [make_example("e1", "positive")]
        report = evaluate_predictions(
            examples,
            {"e1": prediction("positive"), "not-in-test": prediction("negative")},
            "laya",
        )

        self.assertEqual(report["extra_prediction_ids"], ["not-in-test"])
        self.assertEqual(report["prediction_coverage"], 1.0)

    def test_malformed_prediction_container_is_counted_as_missing(self):
        examples = [make_example("e1", "positive")]
        report = evaluate_predictions(
            examples,
            {"e1": {"predictions": ["not", "a", "mapping"]}},
            "laya",
        )

        self.assertEqual(report["missing_or_incomplete_predictions"], 1)
        self.assertEqual(report["evaluated_examples"], {
            "sentiment": 0, "intent": 0, "sarcasm": 0
        })

    def test_rejects_unknown_predicted_labels(self):
        examples = [make_example("e1", "positive")]
        bad = prediction("sarcastic")

        with self.assertRaisesRegex(ValueError, "Unknown predicted label"):
            evaluate_predictions(examples, {"e1": bad}, "laya")

    def test_loads_held_out_data_using_sidecar_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "laya.zip"
            with zipfile.ZipFile(bundle, "w") as archive:
                archive.writestr(
                    "test.jsonl",
                    json.dumps({
                        "state": "Comment: good",
                        "questions": QUESTIONS,
                        "expected": {"sentiment": "positive", "intent": "praise", "sarcasm": "uncertain"},
                    }) + "\n",
                )
                archive.writestr("index_test.jsonl", json.dumps({
                    "row": 1, "example_id": "record-1:comment-1", "post_group_id": "post-1"
                }) + "\n")

            examples, partition = load_held_out_examples(bundle, "laya")

            self.assertEqual(partition, "test")
            self.assertEqual(examples[0]["example_id"], "record-1:comment-1")

    def test_fingerprints_held_out_bundle_members_without_exposing_text(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "laya.zip"
            payloads = {
                "manifest.json": json.dumps({"model": "laya"}).encode("utf-8"),
                "questions.json": json.dumps(QUESTIONS).encode("utf-8"),
                "test.jsonl": (
                    json.dumps({
                        "state": "Private comment text should not be copied into the report",
                        "questions": QUESTIONS,
                        "expected": {
                            "sentiment": "positive",
                            "intent": "praise",
                            "sarcasm": "uncertain",
                        },
                    }) + "\n"
                ).encode("utf-8"),
                "index_test.jsonl": (
                    json.dumps({
                        "row": 1,
                        "example_id": "record-1:comment-1",
                        "post_group_id": "post-1",
                    }) + "\n"
                ).encode("utf-8"),
            }
            with zipfile.ZipFile(bundle, "w") as archive:
                for name, content in payloads.items():
                    archive.writestr(name, content)

            fingerprints = load_bundle_fingerprints(bundle, "laya")

        self.assertEqual(
            fingerprints["manifest_sha256"],
            __import__("hashlib").sha256(payloads["manifest.json"]).hexdigest(),
        )
        self.assertEqual(
            fingerprints["held_out_index_sha256"],
            __import__("hashlib").sha256(payloads["index_test.jsonl"]).hexdigest(),
        )
        self.assertNotIn("Private comment text", json.dumps(fingerprints))

    def test_fingerprint_loader_rejects_missing_held_out_index(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "kev.zip"
            with zipfile.ZipFile(bundle, "w") as archive:
                archive.writestr("manifest.json", "{}")
                archive.writestr("questions.json", "{}")
                archive.writestr("development.jsonl", "")

            with self.assertRaisesRegex(ValueError, "index_development.jsonl"):
                load_bundle_fingerprints(bundle, "kev")

    def test_rejects_duplicate_prediction_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            row = json.dumps({"example_id": "same", "predictions": {}})
            path.write_text(row + "\n" + row + "\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "duplicate example_id"):
                load_predictions(path)


if __name__ == "__main__":
    unittest.main()
