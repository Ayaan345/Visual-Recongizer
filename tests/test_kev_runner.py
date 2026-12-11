import json
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from training.kev_runner import train_kev, validate_kev_partitions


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
        "label": "positive",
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
        "label": "praise",
    },
    "sarcasm": {
        "type": "choice",
        "instructions": "Is it sarcastic?",
        "criteria": {
            "yes": "Sarcastic.",
            "no": "Not sarcastic.",
            "uncertain": "Insufficient context.",
        },
        "label": "uncertain",
    },
}


def record(group_id, split):
    return {
        "state": "Platform: instagram\nPost: New menu\nComment: Looks good!",
        "questions": json.loads(json.dumps(QUESTIONS)),
        "_meta": {
            "example_id": f"{group_id}-example",
            "post_group_id": group_id,
            "split": split,
        },
    }


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class KevRunnerTests(unittest.TestCase):
    def prepare(self, root):
        data = root / "data"
        data.mkdir()
        write_jsonl(data / "train.jsonl", [record("post-1", "train")])
        write_jsonl(data / "calibration.jsonl", [record("post-2", "calibration")])
        write_jsonl(data / "development.jsonl", [record("post-3", "development")])

        kev_repo = root / "kev"
        (kev_repo / "kev").mkdir(parents=True)
        (kev_repo / "kev" / "train.py").write_text("# local Kev source", encoding="utf-8")
        (kev_repo / "pyproject.toml").write_text("[project]\nname='kev'\n", encoding="utf-8")
        return kev_repo, data

    def test_validates_partitions_labels_and_three_way_sarcasm(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kev_repo, data = self.prepare(root)

            report = validate_kev_partitions(data)

            self.assertEqual(report["partitions"], {
                "train": 1, "calibration": 1, "development": 1
            })
            self.assertEqual(report["base_revision"], "dc7cdfe2")
            self.assertEqual(report["label_counts"]["sarcasm"], {"uncertain": 3})

    def test_rejects_question_label_that_is_not_an_option(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _kev_repo, data = self.prepare(root)
            bad = record("post-1", "train")
            bad["questions"]["sarcasm"]["label"] = "maybe"
            write_jsonl(data / "train.jsonl", [bad])

            with self.assertRaisesRegex(ValueError, "is not an option"):
                validate_kev_partitions(data)

    def test_rejects_post_group_split_across_partitions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _kev_repo, data = self.prepare(root)
            write_jsonl(data / "calibration.jsonl", [record("post-1", "calibration")])

            with self.assertRaisesRegex(ValueError, "appears in both"):
                validate_kev_partitions(data)


    def test_rejects_partition_metadata_that_does_not_match_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _kev_repo, data = self.prepare(root)
            write_jsonl(data / "calibration.jsonl", [record("post-2", "train")])

            with self.assertRaisesRegex(ValueError, "declares split"):
                validate_kev_partitions(data)

    def test_rejects_missing_required_decision_question(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _kev_repo, data = self.prepare(root)
            bad = record("post-1", "train")
            bad["questions"].pop("sarcasm")
            write_jsonl(data / "train.jsonl", [bad])

            with self.assertRaisesRegex(ValueError, "expected sentiment"):
                validate_kev_partitions(data)

    def test_dry_run_builds_local_command_and_never_passes_holdout_data_to_train(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kev_repo, data = self.prepare(root)
            output = root / "runs" / "kev-model"

            with patch("training.kev_runner.shutil.which", return_value="/usr/bin/uv"):
                report = train_kev(
                    kev_repo=kev_repo,
                    data_dir=data,
                    output_dir=output,
                    epochs=2,
                    learning_rate=1e-5,
                    batch_size=1,
                    accumulation=8,
                    device="cuda",
                    precision="fp32",
                    dry_run=True,
                )

            command = report["command"]
            self.assertEqual(command[:4], ["/usr/bin/uv", "run", "python", "-m"])
            self.assertIn("kev.train", command)
            data_index = command.index("--data")
            self.assertTrue(command[data_index + 1].endswith("train.jsonl"))
            self.assertIn("--base_revision", command)
            self.assertIn("dc7cdfe2", command)
            self.assertIn("jaredpalmer/kev-0.8b", command)
            self.assertNotIn("--holdout", command)
            self.assertEqual(report["mode"], "dry_run")
            self.assertFalse(output.exists())

    def test_runs_command_from_official_repo_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kev_repo, data = self.prepare(root)
            output = root / "runs" / "kev-model"

            with (
                patch("training.kev_runner.shutil.which", return_value="/usr/bin/uv"),
                patch(
                    "training.kev_runner.subprocess.run",
                    return_value=CompletedProcess([], 0),
                ) as run,
            ):
                report = train_kev(
                    kev_repo=kev_repo,
                    data_dir=data,
                    output_dir=output,
                    device="cuda",
                )

            self.assertEqual(run.call_count, 3)
            self.assertEqual(run.call_args.kwargs["cwd"], kev_repo.resolve())
            self.assertEqual(report["returncode"], 0)
            self.assertTrue(Path(report["experiment_manifest"]).is_file())
            self.assertEqual(set(report["evaluations"]), {"calibration", "development"})
            self.assertIn("kev.benchmark", report["evaluation_commands"]["development"])
            self.assertTrue(report["evaluation_commands"]["development"][
                report["evaluation_commands"]["development"].index("--data") + 1
            ].endswith("development.jsonl"))
            for command in report["evaluation_commands"].values():
                data_path = command[command.index("--data") + 1]
                self.assertNotEqual(data_path, str(data / "train.jsonl"))

    def test_refuses_bf16_with_auto_device_and_nonempty_output_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kev_repo, data = self.prepare(root)

            with self.assertRaisesRegex(ValueError, "BF16 requires"):
                train_kev(kev_repo, data, root / "runs", device="auto", precision="bf16")

            output = root / "occupied"
            output.mkdir()
            (output / "old.txt").write_text("existing", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "already contains a run"):
                train_kev(kev_repo, data, output, dry_run=True)


if __name__ == "__main__":
    unittest.main()
