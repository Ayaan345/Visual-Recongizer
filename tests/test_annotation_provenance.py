import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from app import main
from app.dataset import build_training_examples, label_context_signature
from app.labeling import latest_annotation_records, latest_annotations
from app.suggestion_metrics import summarize_suggestion_agreement


def reviewed_record():
    return {
        "record_id": "record-1",
        "platform": "instagram",
        "post_caption": "New spicy burger",
        "blocks": [{
            "id": "comment-1",
            "role": "comment",
            "role_confirmed": True,
            "text": "Amazing price 🙄",
        }],
    }


def laya_suggestion():
    return {
        "model": "local Laya checkpoint",
        "suggestions": {
            "sentiment": {
                "label": "negative", "probability": 0.82,
                "probabilities": {
                    "positive": 0.05, "negative": 0.82, "neutral": 0.08, "mixed": 0.05
                },
            },
            "intent": {
                "label": "complaint", "probability": 0.80,
                "probabilities": {
                    "praise": 0.02, "complaint": 0.80, "question": 0.05,
                    "purchase_intent": 0.03, "spam": 0.02, "other": 0.08
                },
            },
            "sarcasm": {
                "label": "yes", "probability": 0.61,
                "probabilities": {"yes": 0.61, "no": 0.24, "uncertain": 0.15},
            },
        },
    }


class AnnotationProvenanceTests(unittest.TestCase):
    def run_save(self, directory, payload):
        root = Path(directory)
        records_path = root / "records.jsonl"
        annotations_path = root / "annotations.jsonl"
        records_path.write_text(json.dumps(reviewed_record()) + "\n", encoding="utf-8")
        with (
            patch.object(main, "RECORDS_FILE", records_path),
            patch.object(main, "ANNOTATIONS_FILE", annotations_path),
        ):
            example = build_training_examples(reviewed_record())[0]
            payload = payload.model_copy(update={
                "context_signature": label_context_signature(example)
            })
            result = main.save_annotation(payload)
        return result, annotations_path

    def test_saves_human_labels_and_original_model_distribution_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = main.AnnotationPayload(
                example_id="record-1:comment-1",
                sentiment="negative",
                intent="complaint",
                sarcasm="yes",
                model_suggestion=laya_suggestion(),
            )

            result, path = self.run_save(directory, payload)
            annotation = json.loads(path.read_text(encoding="utf-8").splitlines()[0])

            self.assertTrue(result["saved"])
            self.assertEqual(annotation["label_source"], "human_review")
            self.assertEqual(annotation["labels"]["sentiment"], "negative")
            self.assertEqual(annotation["model_suggestion"]["suggestions"]["sarcasm"]["probabilities"]["uncertain"], 0.15)
            self.assertEqual(latest_annotations(path)["record-1:comment-1"]["intent"], "complaint")
            report = summarize_suggestion_agreement(latest_annotation_records(path))
            self.assertEqual(report["compared_decisions"], 3)
            self.assertEqual(report["agreement_rate"], 1.0)

    def test_saves_both_model_distributions_separately_from_human_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            kev = laya_suggestion()
            kev["model"] = "local Kev checkpoint"
            payload = main.AnnotationPayload(
                example_id="record-1:comment-1",
                sentiment="negative",
                intent="complaint",
                sarcasm="yes",
                model_suggestions={
                    "laya": laya_suggestion(),
                    "kev": kev,
                },
            )

            _result, path = self.run_save(directory, payload)
            saved = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
            report = summarize_suggestion_agreement(latest_annotation_records(path))

            self.assertEqual(set(saved["model_suggestions"]), {"laya", "kev"})
            self.assertEqual(saved["model_suggestions"]["kev"]["model"], "local Kev checkpoint")
            self.assertEqual(saved["labels"]["sentiment"], "negative")
            self.assertEqual(report["per_model"]["laya"]["agreement_rate"], 1.0)
            self.assertEqual(report["per_model"]["kev"]["agreement_rate"], 1.0)
            self.assertEqual(report["assisted_examples"], 2)

    def test_manual_label_without_laya_is_still_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = main.AnnotationPayload(
                example_id="record-1:comment-1",
                sentiment="neutral",
                intent="question",
                sarcasm="uncertain",
            )

            _result, path = self.run_save(directory, payload)
            annotation = json.loads(path.read_text(encoding="utf-8").splitlines()[0])

            self.assertEqual(annotation["labels"]["sentiment"], "neutral")
            self.assertNotIn("model_suggestion", annotation)
            self.assertEqual(summarize_suggestion_agreement(latest_annotation_records(path))["compared_decisions"], 0)

    def test_rejects_inconsistent_or_incomplete_model_suggestion(self):
        with tempfile.TemporaryDirectory() as directory:
            suggestion = laya_suggestion()
            suggestion["suggestions"]["sentiment"]["probabilities"]["negative"] = 0.2
            payload = main.AnnotationPayload(
                example_id="record-1:comment-1",
                context_signature=label_context_signature(build_training_examples(reviewed_record())[0]),
                sentiment="negative",
                intent="complaint",
                sarcasm="yes",
                model_suggestion=suggestion,
            )
            root = Path(directory)
            records_path = root / "records.jsonl"
            annotations_path = root / "annotations.jsonl"
            records_path.write_text(json.dumps(reviewed_record()) + "\n", encoding="utf-8")
            with (
                patch.object(main, "RECORDS_FILE", records_path),
                patch.object(main, "ANNOTATIONS_FILE", annotations_path),
                self.assertRaises(HTTPException) as raised,
            ):
                main.save_annotation(payload)
            self.assertEqual(raised.exception.status_code, 422)
            self.assertFalse(annotations_path.exists())

    def test_reads_legacy_flattened_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.jsonl"
            path.write_text(json.dumps({
                "example_id": "legacy-1",
                "sentiment": "positive",
                "intent": "praise",
                "sarcasm": "no",
            }) + "\n", encoding="utf-8")

            self.assertEqual(latest_annotations(path)["legacy-1"], {
                "sentiment": "positive", "intent": "praise", "sarcasm": "no"
            })
            self.assertEqual(latest_annotation_records(path)["legacy-1"]["example_id"], "legacy-1")

    def test_rejects_label_save_when_post_context_changed_after_queue_load(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records_path = root / "records.jsonl"
            annotations_path = root / "annotations.jsonl"
            records_path.write_text(json.dumps(reviewed_record()) + "\\n", encoding="utf-8")

            old_example = build_training_examples(reviewed_record())[0]
            old_signature = label_context_signature(old_example)
            edited = main.RecordPayload(
                platform="instagram",
                post_caption="The post context was edited while the label card was open.",
                blocks=[main.TextBlock(
                    id="comment-1",
                    role="comment",
                    role_confirmed=True,
                    text="Amazing price 🙄",
                )],
            )
            with (
                patch.object(main, "RECORDS_FILE", records_path),
                patch.object(main, "ANNOTATIONS_FILE", annotations_path),
            ):
                main.update_record("record-1", edited)
                stale_payload = main.AnnotationPayload(
                    example_id="record-1:comment-1",
                    context_signature=old_signature,
                    sentiment="negative",
                    intent="complaint",
                    sarcasm="yes",
                )
                with self.assertRaises(HTTPException) as raised:
                    main.save_annotation(stale_payload)

            self.assertEqual(raised.exception.status_code, 409)
            saved_rows = [json.loads(line) for line in annotations_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(saved_rows), 1)
            self.assertIn("invalidated_reason", saved_rows[0])

    def test_rejects_annotation_save_without_context_signature(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records_path = root / "records.jsonl"
            annotations_path = root / "annotations.jsonl"
            records_path.write_text(json.dumps(reviewed_record()) + "\\n", encoding="utf-8")
            payload = main.AnnotationPayload(
                example_id="record-1:comment-1",
                sentiment="neutral",
                intent="question",
                sarcasm="uncertain",
            )
            with (
                patch.object(main, "RECORDS_FILE", records_path),
                patch.object(main, "ANNOTATIONS_FILE", annotations_path),
                self.assertRaises(HTTPException) as raised,
            ):
                main.save_annotation(payload)

            self.assertEqual(raised.exception.status_code, 409)
            self.assertFalse(annotations_path.exists())


if __name__ == "__main__":
    unittest.main()
