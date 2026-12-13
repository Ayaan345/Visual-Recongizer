import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from subprocess import CompletedProcess

from training.laya_runner import train_laya, validate_laya_partitions


QUESTIONS = {
    "sentiment": {
        "type": "choice",
        "instructions": "What is the sentiment?",
        "criteria": {
            "positive": "Favorable.",
            "negative": "Unfavorable.",
            "neutral": "Neither.",
            "mixed": "Both.",
        },
    },
    "intent": {
        "type": "choice",
        "instructions": "What is the intent?",
        "criteria": {
            "praise": "Praise.",
            "complaint": "Complaint.",
            "question": "Question.",
            "purchase_intent": "Purchase.",
            "spam": "Spam.",
            "other": "Other.",
        },
    },
    "sarcasm": {
        "type": "choice",
        "instructions": "Is it sarcastic?",
        "criteria": {
            "yes": "Sarcastic.",
            "no": "Not sarcastic.",
            "uncertain": "Insufficient context.",
        },
    },
}


def record(label="positive", state="Post: New menu.\nComment: Looks good!"):
    return {
        "state": state,
        "questions": QUESTIONS,
        "expected": {
            "sentiment": label,
            "intent": "praise",
            "sarcasm": "uncertain",
        },
    }


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class LayaRunnerTests(unittest.TestCase):
    def test_validates_train_and_validation_and_counts_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / "train.jsonl", [record(), record("negative")])
            write_jsonl(root / "validation.jsonl", [record()])
            write_jsonl(root / "test.jsonl", [record("mixed")])

            report = validate_laya_partitions(root)

            self.assertEqual(report["train_examples"], 2)
            self.assertEqual(report["evaluation_examples"], 1)
            self.assertEqual(report["evaluation_split"], "validation")
            self.assertEqual(report["label_counts"]["sentiment"], {
                "positive": 2, "negative": 1
            })

    def test_rejects_empty_evaluation_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / "train.jsonl", [record()])
            write_jsonl(root / "validation.jsonl", [])

            with self.assertRaisesRegex(ValueError, "validation.jsonl is empty"):
                validate_laya_partitions(root)

    def test_rejects_state_over_limit_and_invalid_expected_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / "train.jsonl", [record(state="x" * 1301)])
            write_jsonl(root / "validation.jsonl", [record()])
            with self.assertRaisesRegex(ValueError, "exceeds 1300"):
                validate_laya_partitions(root)

            write_jsonl(root / "train.jsonl", [record(label="sarcastic")])
            with self.assertRaisesRegex(ValueError, "is not an option"):
                validate_laya_partitions(root)

    def test_calls_official_cli_with_post_level_validation_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / "train.jsonl", [record()])
            write_jsonl(root / "validation.jsonl", [record("negative")])

            with (
                patch("training.laya_runner.shutil.which", return_value="/usr/bin/laya-train"),
                patch(
                    "training.laya_runner.subprocess.run",
                    return_value=CompletedProcess([], 0),
                ) as run,
            ):
                report = train_laya(
                    root,
                    root / "checkpoint",
                    base="multilingual",
                    eval_split="validation",
                    epochs=3,
                    device="cpu",
                    dry_run=True,
                )

            command = run.call_args.args[0]
            self.assertEqual(command[0], "/usr/bin/laya-train")
            self.assertTrue(any(argument.endswith("validation.jsonl") for argument in command))
            self.assertIn("--dry-run", command)
            self.assertIn("3", command)
            self.assertEqual(report["returncode"], 0)
            self.assertEqual(report["mode"], "dry_run")
            self.assertNotIn("experiment_manifest", report)


    def test_completed_training_writes_reproducible_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / "train.jsonl", [record()])
            write_jsonl(root / "validation.jsonl", [record("negative")])
            write_jsonl(root / "test.jsonl", [record("mixed")])

            with (
                patch("training.laya_runner.shutil.which", return_value="/usr/bin/laya-train"),
                patch(
                    "training.laya_runner.subprocess.run",
                    return_value=CompletedProcess([], 0),
                ),
            ):
                report = train_laya(
                    root,
                    root / "checkpoint",
                    base="multilingual",
                    eval_split="validation",
                    epochs=2,
                    device="cpu",
                    dry_run=False,
                )

            manifest_path = Path(report["experiment_manifest"])
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["model"], "laya")
            self.assertEqual(manifest["inputs"]["train"]["records"], 1)
            self.assertEqual(manifest["config"]["epochs"], 2)
            self.assertEqual(Path(manifest["evaluations"]["validation"]["file"]), (root / "validation.jsonl").resolve())

    def test_gives_clear_error_when_laya_cli_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / "train.jsonl", [record()])
            write_jsonl(root / "validation.jsonl", [record()])
            with patch("training.laya_runner.shutil.which", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "laya-train was not found"):
                    train_laya(root, root / "checkpoint")


if __name__ == "__main__":
    unittest.main()
