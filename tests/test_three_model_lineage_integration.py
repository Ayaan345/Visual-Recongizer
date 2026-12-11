import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from app.model_exports import QUESTIONS
from training.compare_classifiers import compare_reports
from training.evaluate_classifier import load_bundle_fingerprints, load_held_out_examples
from training.evaluation import evaluate_predictions, fingerprint_example_ids
from training.train_baseline import train_baseline


TASKS = ("sentiment", "intent", "sarcasm")


def labels_for(index):
    sentiment = ("positive", "negative", "neutral", "mixed")
    intent = ("praise", "complaint", "question", "purchase_intent", "spam", "other")
    sarcasm = ("yes", "no", "uncertain")
    return {
        "sentiment": sentiment[index % len(sentiment)],
        "intent": intent[index % len(intent)],
        "sarcasm": sarcasm[index % len(sarcasm)],
    }


def create_matching_bundle(path: Path, model: str) -> None:
    if model == "laya":
        partitions = {
            "train": ("train", 12, 0),
            "validation": ("validation", 4, 20),
            "test": ("test", 6, 40),
        }
    else:
        partitions = {
            "train": ("train", 12, 0),
            "calibration": ("calibration", 4, 20),
            "development": ("development", 6, 40),
        }

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps({"model": model}))
        archive.writestr("questions.json", json.dumps(QUESTIONS))
        for archive_partition, (logical_name, count, offset) in partitions.items():
            records = []
            indexes = []
            for row in range(count):
                global_index = offset + row
                labels = labels_for(global_index)
                state = (
                    f"Platform: instagram\n"
                    f"Post: Shared dataset post {logical_name} {row}\n"
                    f"Comment: {labels['sentiment']} {labels['intent']} {labels['sarcasm']}"
                )
                if model == "laya":
                    record = {
                        "state": state,
                        "questions": QUESTIONS,
                        "expected": labels,
                    }
                else:
                    record = {
                        "state": state,
                        "questions": {
                            task: {**QUESTIONS[task], "label": labels[task]}
                            for task in TASKS
                        },
                    }
                example_id = f"shared-{logical_name}-{row}:comment"
                post_group_id = f"shared-post-{logical_name}-{row}"
                records.append(record)
                indexes.append({
                    "row": row + 1,
                    "example_id": example_id,
                    "post_group_id": post_group_id,
                })

            archive.writestr(
                f"{archive_partition}.jsonl",
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
            )
            archive.writestr(
                f"index_{archive_partition}.jsonl",
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in indexes),
            )


def perfect_report(bundle: Path, model: str) -> dict:
    examples, partition = load_held_out_examples(bundle, model)
    predictions = {}
    for example in examples:
        if model == "laya":
            gold = example["expected"]
        else:
            gold = {
                task: question["label"]
                for task, question in example["questions"].items()
            }
        predictions[example["example_id"]] = {
            "predictions": {
                task: {"label": gold[task]}
                for task in TASKS
            }
        }

    report = evaluate_predictions(examples, predictions, model)
    report["engine"] = f"test-{model}-oracle"
    report["held_out_partition"] = partition
    report["held_out_ids_sha256"] = fingerprint_example_ids(
        [example["example_id"] for example in examples]
    )
    report["dataset_fingerprints"] = load_bundle_fingerprints(bundle, model)
    return report


class ThreeModelDatasetLineageTests(unittest.TestCase):
    def test_laya_kev_and_cpu_baseline_share_same_held_out_index_lineage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            laya_bundle = root / "laya.zip"
            kev_bundle = root / "kev.zip"
            output = root / "baseline-run"
            create_matching_bundle(laya_bundle, "laya")
            create_matching_bundle(kev_bundle, "kev")

            baseline_run = train_baseline(
                laya_bundle,
                output,
                hash_buckets=4096,
            )
            laya_report = perfect_report(laya_bundle, "laya")
            kev_report = perfect_report(kev_bundle, "kev")
            baseline_report = json.loads(
                (output / "held-out-report.json").read_text(encoding="utf-8")
            )

        result = compare_reports(laya_report, kev_report, baseline_report)

        self.assertTrue(result["same_held_out_examples"])
        self.assertTrue(result["dataset_fingerprints"]["shared_index_verified"])
        self.assertEqual(
            result["dataset_fingerprints"]["shared_held_out_index_sha256"],
            laya_report["dataset_fingerprints"]["held_out_index_sha256"],
        )
        self.assertEqual(
            laya_report["dataset_fingerprints"]["held_out_index_sha256"],
            kev_report["dataset_fingerprints"]["held_out_index_sha256"],
        )
        self.assertEqual(
            baseline_report["dataset_fingerprints"]["held_out_index_sha256"],
            laya_report["dataset_fingerprints"]["held_out_index_sha256"],
        )
        self.assertEqual(baseline_run["held_out_examples"], 6)
        self.assertEqual(result["engines"]["baseline"], "hashed_multinomial_naive_bayes")
        self.assertEqual(result["tasks"]["sentiment"]["baseline"]["macro_f1"], baseline_report["tasks"]["sentiment"]["macro_f1"])


if __name__ == "__main__":
    unittest.main()
