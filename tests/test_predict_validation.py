import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from app.model_exports import QUESTIONS
from training.predict_validation import predict_validation_file


TASKS = ("sentiment", "intent", "sarcasm")


def _labels(index):
    return {
        "sentiment": "positive" if index % 2 == 0 else "negative",
        "intent": "praise" if index % 2 == 0 else "complaint",
        "sarcasm": "no" if index % 2 == 0 else "yes",
    }


def _bundle(path, bundle_format="laya", count=3):
    records = []
    indexes = []
    for row in range(count):
        labels = _labels(row)
        state = f"Platform: instagram\nPost: post {row}\nComment: reviewed state {row}"
        if bundle_format == "laya":
            record = {"state": state, "questions": QUESTIONS, "expected": labels}
        else:
            record = {
                "state": state,
                "questions": {
                    task: {**QUESTIONS[task], "label": labels[task]}
                    for task in TASKS
                },
            }
        records.append(record)
        indexes.append({
            "row": row + 1,
            "example_id": f"validation-{row}",
            "post_group_id": f"post-{row}",
        })
    validation = "validation" if bundle_format == "laya" else "calibration"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps({"model": bundle_format}))
        archive.writestr("questions.json", json.dumps(QUESTIONS))
        archive.writestr(f"{validation}.jsonl", "".join(json.dumps(row) + "\n" for row in records))
        archive.writestr(f"index_{validation}.jsonl", "".join(json.dumps(row) + "\n" for row in indexes))
        archive.writestr("test.jsonl", "must never be read")
        archive.writestr("index_test.jsonl", "must never be read")


def _provider_result(revision="model-revision"):
    suggestions = {}
    for task in TASKS:
        classes = list(QUESTIONS[task]["criteria"])
        label = classes[0]
        probabilities = {
            class_name: (0.85 if class_name == label else 0.15 / (len(classes) - 1))
            for class_name in classes
        }
        suggestions[task] = {
            "label": label,
            "probability": probabilities[label],
            "probabilities": probabilities,
        }
    return {
        "model": "local checkpoint",
        "model_revision": revision,
        "suggestions": suggestions,
        "requires_human_review": True,
    }


def _baseline_model_payload():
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


class ValidationPredictionTests(unittest.TestCase):
    def test_laya_prediction_cli_writes_exact_validation_ids_and_metadata_without_gold_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "laya.zip"
            output = root / "validation-predictions.jsonl"
            _bundle(bundle, "laya")
            states = []

            def predict(state):
                states.append(state)
                return _provider_result("laya-rev-1")

            with patch("app.laya_predictor.suggest_state", side_effect=predict):
                metadata = predict_validation_file("laya", bundle, "laya", output)

            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            sidecar = json.loads(
                output.with_suffix(output.suffix + ".meta.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(rows), 3)
            self.assertEqual(
                [row["example_id"] for row in rows],
                ["validation-0", "validation-1", "validation-2"],
            )
            self.assertEqual(len(states), 3)
            self.assertTrue(all("reviewed state" in state for state in states))
            self.assertNotIn("expected", rows[0])
            self.assertEqual(metadata["model_revision"], "laya-rev-1")
            self.assertFalse(metadata["gold_labels_passed_to_model"])
            self.assertFalse(metadata["held_out_partition_used"])
            self.assertEqual(sidecar, metadata)
            self.assertEqual(
                metadata["predictions_sha256"],
                hashlib.sha256(output.read_bytes()).hexdigest(),
            )

    def test_kev_prediction_cli_uses_kev_calibration_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "kev.zip"
            output = root / "calibration-predictions.jsonl"
            _bundle(bundle, "kev")
            with patch("app.kev_predictor.suggest_state", return_value=_provider_result("kev-rev-1")) as predictor:
                metadata = predict_validation_file("kev", bundle, "kev", output)
        self.assertEqual(metadata["validation_partition"], "calibration")
        self.assertEqual(predictor.call_count, 3)

    def test_baseline_prediction_cli_binds_policy_revision_to_model_file_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "laya.zip"
            model_path = root / "baseline-model.json"
            output = root / "baseline-validation.jsonl"
            _bundle(bundle, "laya")
            model_path.write_text(json.dumps(_baseline_model_payload()), encoding="utf-8")
            model_revision = hashlib.sha256(model_path.read_bytes()).hexdigest()
            metadata = predict_validation_file(
                "baseline",
                bundle,
                "laya",
                output,
                model_path,
            )
            self.assertEqual(metadata["provider"], "baseline")
            self.assertEqual(metadata["model_revision"], model_revision)
            self.assertEqual(metadata["validation_partition"], "validation")
            self.assertTrue(output.is_file())

    def test_prediction_run_aborts_if_checkpoint_revision_changes_mid_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "laya.zip"
            output = root / "predictions.jsonl"
            _bundle(bundle, "laya")
            with patch(
                "app.laya_predictor.suggest_state",
                side_effect=[_provider_result("revision-a"), _provider_result("revision-b")],
            ):
                with self.assertRaisesRegex(RuntimeError, "changed during validation inference"):
                    predict_validation_file("laya", bundle, "laya", output)
            self.assertFalse(output.exists())

    def test_prediction_output_cannot_overwrite_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "laya.zip"
            _bundle(bundle, "laya")
            with patch("app.laya_predictor.suggest_state", return_value=_provider_result()):
                with self.assertRaisesRegex(ValueError, "must not overwrite"):
                    predict_validation_file("laya", bundle, "laya", bundle)


if __name__ == "__main__":
    unittest.main()
