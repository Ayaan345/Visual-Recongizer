import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from training.run_laya_training import (
    BundleError,
    build_commands,
    validate_laya_bundle,
)


QUESTIONS = {
    "sentiment": {
        "type": "choice",
        "instructions": "What sentiment is expressed?",
        "criteria": {
            "positive": "Favorable",
            "negative": "Unfavorable",
            "neutral": "Neither",
            "mixed": "Both",
        },
    },
    "intent": {
        "type": "choice",
        "instructions": "What is the intent?",
        "criteria": {
            "praise": "Compliment",
            "complaint": "Complaint",
            "question": "Question",
            "purchase_intent": "Purchase",
            "spam": "Spam",
            "other": "Other",
        },
    },
    "sarcasm": {
        "type": "choice",
        "instructions": "Is this sarcastic?",
        "criteria": {"yes": "Sarcastic", "no": "Literal", "uncertain": "Unclear"},
    },
}


def make_row(example_id, split, group_id):
    return {
        "state": "Platform: instagram\nPost: New burger\nComment: Amazing price 🙄",
        "questions": QUESTIONS,
        "expected": {
            "sentiment": "negative",
            "intent": "complaint",
            "sarcasm": "yes",
        },
        "_meta": {
            "example_id": example_id,
            "platform": "instagram",
            "post_group_id": group_id,
            "split": split,
        },
    }


def write_bundle(path, rows_by_split):
    partitions = {name: len(rows) for name, rows in rows_by_split.items()}
    manifest = {
        "model": "laya",
        "examples": sum(partitions.values()),
        "partitions": partitions,
        "max_state_chars": 1300,
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for split, rows in rows_by_split.items():
            archive.writestr(
                f"{split}.jsonl",
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            )


class LayaTrainingRunnerTests(unittest.TestCase):
    def rows(self):
        return {
            "train": [make_row("train-1", "train", "post-1")],
            "validation": [make_row("validation-1", "validation", "post-2")],
            "test": [make_row("test-1", "test", "post-3")],
        }

    def test_validates_bundle_and_returns_three_post_level_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "laya.zip"
            write_bundle(bundle, self.rows())

            result = validate_laya_bundle(bundle)

            self.assertEqual(result["counts"], {
                "train": 1, "validation": 1, "test": 1
            })
            self.assertIn(b'"expected"', result["rows"]["test"])

    def test_rejects_empty_fold_and_inconsistent_manifest_count(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "laya.zip"
            rows = self.rows()
            rows["test"] = []
            write_bundle(bundle, rows)

            with self.assertRaisesRegex(BundleError, "test.jsonl is empty"):
                validate_laya_bundle(bundle)

    def test_rejects_post_group_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "laya.zip"
            rows = self.rows()
            rows["validation"] = [make_row("validation-1", "validation", "post-1")]
            write_bundle(bundle, rows)

            with self.assertRaisesRegex(BundleError, "appears in both train and validation"):
                validate_laya_bundle(bundle)

    def test_rejects_wrong_partition_metadata_and_invalid_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "laya.zip"
            rows = self.rows()
            rows["validation"][0]["_meta"]["split"] = "test"
            write_bundle(bundle, rows)

            with self.assertRaisesRegex(BundleError, "metadata split"):
                validate_laya_bundle(bundle)

            rows = self.rows()
            rows["train"][0]["expected"]["sarcasm"] = "maybe"
            write_bundle(bundle, rows)

            with self.assertRaisesRegex(BundleError, "invalid sarcasm"):
                validate_laya_bundle(bundle)

    def test_rejects_duplicate_example_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "laya.zip"
            rows = self.rows()
            rows["test"][0]["_meta"]["example_id"] = "train-1"
            write_bundle(bundle, rows)

            with self.assertRaisesRegex(BundleError, "Duplicate example ID"):
                validate_laya_bundle(bundle)

    def test_builds_train_validation_and_untouched_test_commands(self):
        data_dir = Path("/tmp/laya-data")
        checkpoint_dir = Path("/tmp/laya-run/checkpoint")
        train, evaluate = build_commands(
            data_dir, checkpoint_dir, "multilingual", "cuda", 4, 2, 8
        )

        self.assertEqual(train[train.index("--data") + 1], str(data_dir / "train.jsonl"))
        self.assertEqual(train[train.index("--eval-data") + 1], str(data_dir / "validation.jsonl"))
        self.assertIn(str(data_dir / "test.jsonl"), evaluate)
        self.assertIn("laya.train_cli", train)
        self.assertIn("laya.evals_cli", evaluate)
        self.assertEqual(train[train.index("--base") + 1], "multilingual")
        self.assertEqual(train[train.index("--device") + 1], "cuda")


if __name__ == "__main__":
    unittest.main()
