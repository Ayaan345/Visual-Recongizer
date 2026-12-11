import json
import tempfile
import unittest
from pathlib import Path

from app.labeling import apply_annotations, has_complete_labels, latest_annotations, read_jsonl


class LabelingHelpersTests(unittest.TestCase):
    def test_latest_annotation_wins_for_same_example(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.jsonl"
            rows = [
                {"example_id": "r1:c1", "labels": {"sentiment": "neutral"}},
                {"example_id": "r1:c1", "labels": {"sentiment": "positive"}},
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

            self.assertEqual(latest_annotations(path)["r1:c1"]["sentiment"], "positive")

    def test_applies_labels_and_requires_all_three_fields_for_training(self):
        examples = [{"example_id": "r1:c1", "labels": {
            "sentiment": None, "intent": None, "sarcasm": None
        }}]
        annotations = {"r1:c1": {
            "sentiment": "positive", "intent": "praise", "sarcasm": "no"
        }}

        merged = apply_annotations(examples, annotations)

        self.assertTrue(has_complete_labels(merged[0]))
        self.assertFalse(has_complete_labels(examples[0]))


    def test_rejects_unknown_label_values(self):
        example = {"labels": {
            "sentiment": "great", "intent": "praise", "sarcasm": "no"
        }}
        self.assertFalse(has_complete_labels(example))

    def test_invalid_jsonl_is_reported_with_line_number(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text("{}\n{broken\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "line 2"):
                read_jsonl(path)


if __name__ == "__main__":
    unittest.main()
