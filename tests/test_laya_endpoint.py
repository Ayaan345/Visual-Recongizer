import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from app import main


def record_with_comment():
    return {
        "record_id": "record-1",
        "platform": "instagram",
        "post_caption": "New burger",
        "blocks": [
            {
                "id": "c1",
                "role": "comment",
                "role_confirmed": True,
                "text": "Amazing price 🙄",
            }
        ],
    }


class LayaSuggestionEndpointTests(unittest.TestCase):
    def call_with_files(self, root, callback, annotations=None):
        records = root / "records.jsonl"
        labels = root / "annotations.jsonl"
        predictions = root / "model_predictions.jsonl"
        records.write_text(json.dumps(record_with_comment()) + "\n", encoding="utf-8")
        if annotations is not None:
            labels.write_text(json.dumps(annotations) + "\n", encoding="utf-8")
        with (
            patch.object(main, "RECORDS_FILE", records),
            patch.object(main, "ANNOTATIONS_FILE", labels),
            patch.object(main, "MODEL_PREDICTIONS_FILE", predictions),
        ):
            return callback()

    def test_returns_local_laya_suggestions_for_a_pending_comment(self):
        with tempfile.TemporaryDirectory() as directory:
            expected = {
                "model": "local Laya checkpoint",
                "suggestions": {
                    "sentiment": {"label": "negative", "probability": 0.82},
                    "intent": {"label": "complaint", "probability": 0.80},
                    "sarcasm": {"label": "yes", "probability": 0.61},
                },
                "requires_human_review": True,
            }
            with (
                patch.object(main, "laya_status", return_value={"enabled": True}),
                patch.object(main, "suggest_labels", return_value=expected) as suggest,
                patch.object(main, "label_context_signature", return_value="test-context"),
            ):
                result = self.call_with_files(
                    Path(directory),
                    lambda: main.suggest_annotation(main.PrelabelRequest(example_id="record-1:c1")),
                )

            self.assertEqual(result["suggestions"]["sentiment"]["label"], "negative")
            self.assertTrue(result["requires_human_review"])
            saved_prediction = json.loads(
                (Path(directory) / "model_predictions.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(saved_prediction["model_suggestions"]["laya"]["model"], "local Laya checkpoint")
            self.assertEqual(saved_prediction["context_signature"], "test-context")
            suggest.assert_called_once()

    def test_requires_local_checkpoint_and_known_pending_example(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main, "laya_status", return_value={"enabled": False}):
                with self.assertRaises(HTTPException) as raised:
                    main.suggest_annotation(main.PrelabelRequest(example_id="record-1:c1"))
                self.assertEqual(raised.exception.status_code, 503)

            with patch.object(main, "laya_status", return_value={"enabled": True}):
                with patch.object(main, "RECORDS_FILE", Path(directory) / "records.jsonl"):
                    with patch.object(main, "ANNOTATIONS_FILE", Path(directory) / "annotations.jsonl"):
                        (Path(directory) / "records.jsonl").write_text("", encoding="utf-8")
                        with self.assertRaises(HTTPException) as raised:
                            main.suggest_annotation(main.PrelabelRequest(example_id="missing"))
                        self.assertEqual(raised.exception.status_code, 404)

    def test_refuses_to_overwrite_human_labels_with_new_suggestions(self):
        with tempfile.TemporaryDirectory() as directory:
            annotations = {
                "example_id": "record-1:c1",
                "labels": {
                    "sentiment": "positive",
                    "intent": "praise",
                    "sarcasm": "no",
                },
            }
            with patch.object(main, "laya_status", return_value={"enabled": True}):
                self.call_with_files(
                    Path(directory),
                    lambda: self.assert_raises_suggestion_conflict(),
                    annotations,
                )

    def assert_raises_suggestion_conflict(self):
        with self.assertRaises(HTTPException) as raised:
            main.suggest_annotation(main.PrelabelRequest(example_id="record-1:c1"))
        self.assertEqual(raised.exception.status_code, 409)


if __name__ == "__main__":
    unittest.main()
