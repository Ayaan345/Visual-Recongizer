import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import main
from app.dataset import label_context_signature


def pending_example():
    return {
        "example_id": "record-1:comment-1",
        "source": {"platform": "instagram"},
        "post": {"caption": "New spicy burger"},
        "conversation": {"kind": "comment", "parent_comment": None, "ancestors": []},
        "comment": {"text": "Amazing price 🙄", "likes": 12, "reply_count": 2},
    }


def model_predictions():
    example = pending_example()
    return {
        "example_id": "record-1:comment-1",
        "context_signature": label_context_signature(example),
        "model_suggestions": {
            "laya": {
                "model": "local Laya checkpoint",
                "suggestions": {
                    "sentiment": {"label": "positive", "probability": 0.88},
                    "intent": {"label": "complaint", "probability": 0.52},
                },
            },
            "kev": {
                "model": "local Kev checkpoint",
                "suggestions": {
                    "sentiment": {"label": "negative", "probability": 0.91},
                    "intent": {"label": "complaint", "probability": 0.83},
                },
            },
        },
        "predicted_at": "2026-12-11T12:00:00+00:00",
    }


class PredictionReviewQueueTests(unittest.TestCase):
    def test_queue_uses_cached_disagreement_and_confidence_only_for_review_priority(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = root / "records.jsonl"
            annotations = root / "annotations.jsonl"
            predictions = root / "model_predictions.jsonl"
            records.write_text("{}\n", encoding="utf-8")
            predictions.write_text(json.dumps(model_predictions()) + "\n", encoding="utf-8")

            with (
                patch.object(main, "RECORDS_FILE", records),
                patch.object(main, "ANNOTATIONS_FILE", annotations),
                patch.object(main, "MODEL_PREDICTIONS_FILE", predictions),
                patch.object(main, "build_training_examples", return_value=[pending_example()]),
            ):
                response = main.labeling_queue(limit=10)

            self.assertEqual(response["pending"], 1)
            item = response["items"][0]
            self.assertEqual(
                item["model_review"]["disagreements"][0]["field"],
                "sentiment",
            )
            self.assertEqual(
                item["model_review"]["disagreements"][0]["predictions"],
                {"kev": "negative", "laya": "positive"},
            )
            self.assertEqual(item["model_review"]["low_confidence"][0]["field"], "intent")
            self.assertTrue(any("Laya and Kev disagree" in reason for reason in item["review_reasons"]))

    def test_prediction_cache_alone_never_makes_an_example_training_labeled(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = root / "records.jsonl"
            annotations = root / "annotations.jsonl"
            predictions = root / "model_predictions.jsonl"
            records.write_text("{}\n", encoding="utf-8")
            predictions.write_text(json.dumps(model_predictions()) + "\n", encoding="utf-8")

            with (
                patch.object(main, "RECORDS_FILE", records),
                patch.object(main, "ANNOTATIONS_FILE", annotations),
                patch.object(main, "MODEL_PREDICTIONS_FILE", predictions),
                patch.object(main, "build_training_examples", return_value=[pending_example()]),
            ):
                self.assertEqual(main.load_labeled_examples(), [])

                response = main.labeling_queue(limit=10)

            self.assertEqual(response["labeled"], 0)
            self.assertEqual(response["pending"], 1)


    def test_stale_predictions_are_ignored_after_post_or_comment_context_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = root / "records.jsonl"
            annotations = root / "annotations.jsonl"
            predictions = root / "model_predictions.jsonl"
            records.write_text("{}\n", encoding="utf-8")
            predictions.write_text(json.dumps(model_predictions()) + "\n", encoding="utf-8")
            edited_example = pending_example()
            edited_example["post"]["caption"] = "Updated burger price"

            with (
                patch.object(main, "RECORDS_FILE", records),
                patch.object(main, "ANNOTATIONS_FILE", annotations),
                patch.object(main, "MODEL_PREDICTIONS_FILE", predictions),
                patch.object(main, "build_training_examples", return_value=[edited_example]),
            ):
                response = main.labeling_queue(limit=10)

            item = response["items"][0]
            self.assertEqual(item["model_review"]["disagreements"], [])
            self.assertEqual(item["model_review"]["low_confidence"], [])
            self.assertFalse(any("Laya and Kev disagree" in reason for reason in item["review_reasons"]))


if __name__ == "__main__":
    unittest.main()
