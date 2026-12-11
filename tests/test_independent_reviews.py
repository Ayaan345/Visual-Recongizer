import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from app import main
from app.dataset import build_training_examples, label_context_signature
from app.independent_reviews import summarize_independent_agreement


def _record():
    return {
        "record_id": "record-1",
        "platform": "instagram",
        "post_caption": "New burger",
        "hashtags": [],
        "blocks": [{
            "id": "comment-1",
            "role": "comment",
            "role_confirmed": True,
            "text": "Fresh spicy burger",
        }],
    }


def _primary(directory):
    root = Path(directory)
    records, annotations = root / "records.jsonl", root / "annotations.jsonl"
    independent = root / "independent_reviews.jsonl"
    record = _record()
    records.write_text(json.dumps(record) + "\n", encoding="utf-8")
    example = build_training_examples(record)[0]
    payload = main.AnnotationPayload(
        example_id=example["example_id"],
        context_signature=label_context_signature(example),
        sentiment="positive",
        intent="praise",
        sarcasm="no",
    )
    with patch.object(main, "RECORDS_FILE", records), patch.object(main, "ANNOTATIONS_FILE", annotations):
        main.save_annotation(payload)
    return records, annotations, independent, example


class IndependentReviewTests(unittest.TestCase):
    def test_agreement_uses_latest_revisions_and_excludes_stale_context(self):
        signature = "a" * 64
        labels = [
            ("positive", "praise", "no"),
            ("negative", "complaint", "yes"),
            ("neutral", "question", "uncertain"),
            ("mixed", "other", "no"),
        ]
        rows = []
        for i, (sentiment, intent, sarcasm) in enumerate(labels):
            for reviewer in ("rater-1", "rater-2"):
                rows.append({
                    "example_id": f"item-{i}",
                    "reviewer_id": reviewer,
                    "context_signature": signature,
                    "labels": {"sentiment": sentiment, "intent": intent, "sarcasm": sarcasm},
                    "revision": 1,
                })
        rows.append({
            "example_id": "item-0",
            "reviewer_id": "rater-1",
            "context_signature": signature,
            "labels": {"sentiment": "negative", "intent": "complaint", "sarcasm": "yes"},
            "revision": 2,
        })
        rows.append({
            "example_id": "item-3",
            "reviewer_id": "rater-3",
            "context_signature": "b" * 64,
            "labels": {"sentiment": "positive", "intent": "praise", "sarcasm": "no"},
        })
        contexts = {f"item-{i}": signature for i in range(4)}
        report = summarize_independent_agreement(rows, contexts)
        self.assertEqual(report["examples_with_multiple_reviewers"], 4)
        self.assertEqual(report["stale_context_reviews_excluded"], 1)
        pair = next(p for p in report["pairwise_agreement"] if p["reviewer_a"] == "rater-1" and p["reviewer_b"] == "rater-2")
        self.assertLess(pair["per_field"]["sentiment"]["raw_agreement"], 1.0)

    def test_blind_queue_hides_primary_label_and_skips_reviewer_already_done(self):
        with tempfile.TemporaryDirectory() as directory:
            records, annotations, independent, example = _primary(directory)
            independent.write_text(json.dumps({
                "example_id": example["example_id"],
                "reviewer_id": "rater-2",
                "context_signature": label_context_signature(example),
                "labels": {"sentiment": "positive", "intent": "praise", "sarcasm": "no"},
            }) + "\n", encoding="utf-8")
            with (
                patch.object(main, "RECORDS_FILE", records),
                patch.object(main, "ANNOTATIONS_FILE", annotations),
                patch.object(main, "INDEPENDENT_REVIEWS_FILE", independent),
            ):
                done = main.independent_review_queue("rater-2", 20)
                next_reviewer = main.independent_review_queue("rater-3", 20)
        self.assertEqual(done["pending"], 0)
        self.assertEqual(next_reviewer["pending"], 1)
        self.assertNotIn("labels", next_reviewer["items"][0])
        self.assertNotIn("model_suggestions", next_reviewer["items"][0])
        self.assertTrue(next_reviewer["blind"])

    def test_independent_review_is_saved_separately_from_canonical_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            records, annotations, independent, example = _primary(directory)
            payload = main.IndependentReviewPayload(
                example_id=example["example_id"],
                reviewer_id="rater-2",
                context_signature=label_context_signature(example),
                sentiment="negative",
                intent="complaint",
                sarcasm="yes",
            )
            with (
                patch.object(main, "RECORDS_FILE", records),
                patch.object(main, "ANNOTATIONS_FILE", annotations),
                patch.object(main, "INDEPENDENT_REVIEWS_FILE", independent),
            ):
                result = main.save_independent_review(payload)
                primary = json.loads(annotations.read_text(encoding="utf-8").splitlines()[0])
                peer = json.loads(independent.read_text(encoding="utf-8").splitlines()[0])
        self.assertTrue(result["saved"])
        self.assertEqual(primary["labels"]["sentiment"], "positive")
        self.assertEqual(peer["labels"]["sentiment"], "negative")
        self.assertEqual(peer["label_source"], "independent_human_review")

    def test_rejects_stale_context_and_missing_primary_review(self):
        with tempfile.TemporaryDirectory() as directory:
            records, annotations, independent, example = _primary(directory)
            payload = main.IndependentReviewPayload(
                example_id=example["example_id"],
                reviewer_id="rater-2",
                context_signature="0" * 64,
                sentiment="negative",
                intent="complaint",
                sarcasm="yes",
            )
            with (
                patch.object(main, "RECORDS_FILE", records),
                patch.object(main, "ANNOTATIONS_FILE", annotations),
                patch.object(main, "INDEPENDENT_REVIEWS_FILE", independent),
            ):
                with self.assertRaises(HTTPException) as raised:
                    main.save_independent_review(payload)
                self.assertEqual(raised.exception.status_code, 409)
                annotations.write_text("", encoding="utf-8")
                valid_context = payload.model_copy(update={"context_signature": label_context_signature(example)})
                with self.assertRaises(HTTPException) as raised:
                    main.save_independent_review(valid_context)
                self.assertEqual(raised.exception.status_code, 409)
                self.assertFalse(independent.exists())


if __name__ == "__main__":
    unittest.main()
