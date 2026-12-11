import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from app.model_exports import QUESTIONS
from app.selective_policy import apply_selective_policy
from training.selective_policy import build_selective_policy, fit_task_threshold, wilson_lower_bound


TASKS = ("sentiment", "intent", "sarcasm")


def _labels(index):
    return {
        "sentiment": "positive" if index % 2 == 0 else "negative",
        "intent": "praise" if index % 2 == 0 else "complaint",
        "sarcasm": "no" if index % 2 == 0 else "yes",
    }


def _bundle(path, validation_count=40):
    records = []
    index = []
    for row in range(validation_count):
        records.append({
            "state": f"Comment example {row}",
            "questions": QUESTIONS,
            "expected": _labels(row),
        })
        index.append({
            "row": row + 1,
            "example_id": f"validation-{row}",
            "post_group_id": f"post-{row}",
        })
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps({"model": "laya"}))
        archive.writestr("questions.json", json.dumps(QUESTIONS))
        archive.writestr("validation.jsonl", "".join(json.dumps(row) + "\n" for row in records))
        archive.writestr("index_validation.jsonl", "".join(json.dumps(row) + "\n" for row in index))
        archive.writestr("test.jsonl", "not valid jsonl and must not be read")
        archive.writestr("index_test.jsonl", "not valid jsonl and must not be read")


def _prediction_rows(count=40):
    rows = []
    for index in range(count):
        gold = _labels(index)
        predictions = {}
        for task in TASKS:
            classes = list(QUESTIONS[task]["criteria"])
            if index < 36:
                label, confidence = gold[task], 0.92
            else:
                label = next(candidate for candidate in classes if candidate != gold[task])
                confidence = 0.55
            alternatives = [candidate for candidate in classes if candidate != label]
            probabilities = {
                candidate: confidence if candidate == label else (1.0 - confidence) / len(alternatives)
                for candidate in classes
            }
            predictions[task] = {
                "label": label,
                "probability": confidence,
                "probabilities": probabilities,
            }
        rows.append({"example_id": f"validation-{index}", "predictions": predictions})
    return rows


class SelectivePolicyTests(unittest.TestCase):
    def test_wilson_bound_and_threshold_selection_require_statistical_support(self):
        self.assertGreater(wilson_lower_bound(40, 40), 0.90)
        selected = fit_task_threshold([(0.92, True)] * 36 + [(0.55, False)] * 4, 0.90, 30)
        self.assertTrue(selected["enabled"])
        self.assertEqual(selected["threshold"], 0.92)
        self.assertEqual(selected["accepted_validation_examples"], 36)
        self.assertGreaterEqual(selected["wilson_lower_95"], 0.90)
        self.assertAlmostEqual(selected["validation_coverage"], 0.9)
        insufficient = fit_task_threshold([(0.99, True)] * 20, 0.90, 30)
        self.assertFalse(insufficient["enabled"])
        self.assertTrue(insufficient["abstain_all"])

    def test_policy_uses_validation_only_and_records_lineage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "laya.zip"
            predictions = root / "validation-predictions.jsonl"
            _bundle(bundle)
            predictions.write_text("".join(json.dumps(row) + "\n" for row in _prediction_rows()), encoding="utf-8")
            policy = build_selective_policy(
                bundle, predictions, "laya", "laya", "checkpoint-revision-123",
                minimum_accepted_examples=30,
            )
        self.assertEqual(policy["provider"], "laya")
        self.assertEqual(policy["model_revision"], "checkpoint-revision-123")
        self.assertEqual(policy["validation_partition"], "validation")
        self.assertEqual(policy["validation_examples"], 40)
        self.assertTrue(policy["thresholds_use_validation_only"])
        self.assertFalse(policy["held_out_partition_used"])
        self.assertEqual(len(policy["validation_ids_sha256"]), 64)
        for task in TASKS:
            self.assertTrue(policy["tasks"][task]["enabled"])
            self.assertEqual(policy["tasks"][task]["threshold"], 0.92)
            self.assertEqual(policy["tasks"][task]["accepted_validation_examples"], 36)

    def test_policy_builder_rejects_missing_validation_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "laya.zip"
            predictions = root / "predictions.jsonl"
            _bundle(bundle)
            predictions.write_text(json.dumps(_prediction_rows()[0]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly cover"):
                build_selective_policy(bundle, predictions, "laya", "laya", "revision", minimum_accepted_examples=1)

    def test_app_applies_thresholds_and_abstains_on_weak_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            policy = {
                "schema": "visual-recognizer.selective-policy.v1",
                "provider": "laya",
                "model_revision": "current-revision",
                "validation_ids_sha256": "a" * 64,
                "validation_partition": "validation",
                "tasks": {
                    task: {"enabled": True, "abstain_all": False, "threshold": 0.9}
                    for task in TASKS
                },
            }
            path.write_text(json.dumps(policy), encoding="utf-8")
            result = {
                "model": "local Laya checkpoint",
                "model_revision": "current-revision",
                "suggestions": {
                    "sentiment": {"label": "positive", "probability": 0.85, "probabilities": {}},
                    "intent": {"label": "praise", "probability": 0.95, "probabilities": {}},
                    "sarcasm": {"label": "no", "probability": 0.95, "probabilities": {}},
                },
            }
            with patch.dict("os.environ", {"VISUAL_RECOGNIZER_LAYA_SELECTIVE_POLICY": str(path)}):
                output = apply_selective_policy("laya", result)
        self.assertTrue(output["suggestions"]["sentiment"]["abstained"])
        self.assertEqual(output["suggestions"]["sentiment"]["decision_status"], "abstained")
        self.assertFalse(output["suggestions"]["intent"]["abstained"])
        self.assertEqual(output["suggestions"]["intent"]["decision_status"], "accepted")
        self.assertFalse(output["suggestions"]["sarcasm"]["abstained"])
        self.assertTrue(output["requires_human_review"])

    def test_mismatched_checkpoint_revision_forces_abstention(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            path.write_text(json.dumps({
                "schema": "visual-recognizer.selective-policy.v1",
                "provider": "kev",
                "model_revision": "old-revision",
                "tasks": {},
            }), encoding="utf-8")
            result = {
                "model_revision": "new-revision",
                "suggestions": {
                    task: {"label": "positive", "probability": 0.99, "probabilities": {}}
                    for task in TASKS
                },
            }
            with patch.dict("os.environ", {"VISUAL_RECOGNIZER_KEV_SELECTIVE_POLICY": str(path)}):
                output = apply_selective_policy("kev", result)
        self.assertTrue(all(item["abstained"] for item in output["suggestions"].values()))
        self.assertEqual(output["suggestions"]["sentiment"]["decision_status"], "revision_mismatch")

    def test_missing_policy_is_explicitly_unthresholded(self):
        result = {
            "model_revision": "revision",
            "suggestions": {
                task: {"label": "positive", "probability": 0.99, "probabilities": {}}
                for task in TASKS
            },
        }
        with patch.dict("os.environ", {}, clear=True):
            output = apply_selective_policy("baseline", result)
        self.assertTrue(all(item["decision_status"] == "unconfigured" for item in output["suggestions"].values()))
        self.assertTrue(all(item["abstained"] is False for item in output["suggestions"].values()))


if __name__ == "__main__":
    unittest.main()
