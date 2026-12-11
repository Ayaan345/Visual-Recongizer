import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from training.predict_baseline import predict_file
from training.evaluate_classifier import load_predictions
from training.evaluation import fingerprint_example_ids
from app.model_exports import QUESTIONS
from app.baseline_predictor import BaselineUnavailableError


def model_payload():
    tasks = {}
    for task, question in QUESTIONS.items():
        classes = list(question["criteria"])
        tasks[task] = {
            "classes": classes,
            "alpha": 1.0,
            "documents": len(classes),
            "class_documents": {label: 1 for label in classes},
            "feature_totals": {label: 1.0 for label in classes},
            "vocabulary_size": 1,
            "feature_counts": {label: {"1": 1.0} for label in classes},
        }
    return {
        "schema": "visual-recognizer.hashed-naive-bayes.v1",
        "engine": "hashed_multinomial_naive_bayes",
        "bundle_model": "laya",
        "hash_buckets": 4096,
        "alpha": 1.0,
        "tasks": tasks,
    }


class BaselinePredictionCliTests(unittest.TestCase):
    def test_predicts_unlabeled_jsonl_in_evaluator_compatible_format(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "baseline-model.json"
            input_path = root / "unlabeled.jsonl"
            output_path = root / "predictions.jsonl"
            rows = [
                {
                    "example_id": "new-1",
                    "state": "Platform: instagram\nPost: New burger\nComment: Bhai this is good 😂",
                },
                {
                    "example_id": "new-2",
                    "state": "Platform: instagram\nPost: Delivery issue\nComment: Not good 🙄",
                },
            ]
            input_bytes = "".join(
                json.dumps(row, ensure_ascii=False) + "\n"
                for row in rows
            ).encode("utf-8")
            model = model_payload()
            model["feature_spec"] = {
                "normalization": "unicode_urdu_casefold_repeat_v1"
            }
            model_path.write_text(json.dumps(model), encoding="utf-8")
            input_path.write_bytes(input_bytes)

            metadata = predict_file(model_path, input_path, output_path)
            predictions = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
            ]
            evaluator_predictions = load_predictions(output_path)
            sidecar = json.loads(
                output_path.with_suffix(output_path.suffix + ".meta.json")
                .read_text(encoding="utf-8")
            )

        self.assertEqual([row["example_id"] for row in predictions], ["new-1", "new-2"])
        self.assertEqual(set(evaluator_predictions), {"new-1", "new-2"})
        self.assertEqual(evaluator_predictions["new-1"], predictions[0])
        for row in predictions:
            self.assertEqual(set(row["predictions"]), set(QUESTIONS))
            for task, prediction in row["predictions"].items():
                self.assertIn(prediction["label"], QUESTIONS[task]["criteria"])
                self.assertAlmostEqual(
                    sum(prediction["probabilities"].values()),
                    1.0,
                    places=6,
                )
                self.assertEqual(
                    prediction["probability"],
                    prediction["probabilities"][prediction["label"]],
                )
        self.assertEqual(metadata["input_sha256"], hashlib.sha256(input_bytes).hexdigest())
        self.assertEqual(metadata["prediction_ids_sha256"], fingerprint_example_ids(["new-1", "new-2"]))
        self.assertEqual(metadata["input_examples"], 2)
        self.assertEqual(
            metadata["feature_normalization"],
            "unicode_urdu_casefold_repeat_v1",
        )
        self.assertEqual(sidecar, metadata)
        self.assertNotIn("Bhai this is good", json.dumps(sidecar))

    def test_rejects_duplicate_ids_without_leaving_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "model.json"
            input_path = root / "input.jsonl"
            output_path = root / "predictions.jsonl"
            model_path.write_text(json.dumps(model_payload()), encoding="utf-8")
            input_path.write_text(
                json.dumps({"example_id": "same", "state": "Comment: hello"}) + "\n" +
                json.dumps({"example_id": "same", "state": "Comment: again"}) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "duplicate example_id"):
                predict_file(model_path, input_path, output_path)

            self.assertFalse(output_path.exists())
            self.assertFalse(output_path.with_suffix(output_path.suffix + ".tmp").exists())

    def test_rejects_state_longer_than_model_training_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "model.json"
            input_path = root / "input.jsonl"
            output_path = root / "predictions.jsonl"
            model_path.write_text(json.dumps(model_payload()), encoding="utf-8")
            input_path.write_text(
                json.dumps({"example_id": "large", "state": "x" * 1301}) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(BaselineUnavailableError, "matching its training export"):
                predict_file(model_path, input_path, output_path)

            self.assertFalse(output_path.exists())

    def test_rejects_empty_state_and_empty_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "model.json"
            input_path = root / "input.jsonl"
            output_path = root / "predictions.jsonl"
            model_path.write_text(json.dumps(model_payload()), encoding="utf-8")
            input_path.write_text(
                json.dumps({"example_id": "empty", "state": " "}) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "state must be a non-empty string"):
                predict_file(model_path, input_path, output_path)

            input_path.write_text("\n  \n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no prediction examples"):
                predict_file(model_path, input_path, output_path)


if __name__ == "__main__":
    unittest.main()
