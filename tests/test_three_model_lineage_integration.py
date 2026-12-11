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
            "calibration": ("validation", 4, 20),
            "development": ("test", 6, 40),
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



    def test_benchmark_builds_paired_post_cluster_intervals_for_three_models(self):
        from training.benchmark_classifiers import build_benchmark

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            laya_bundle = root / "laya.zip"
            kev_bundle = root / "kev.zip"
            baseline_output = root / "baseline"
            baseline_output.mkdir()
            create_matching_bundle(laya_bundle, "laya")
            create_matching_bundle(kev_bundle, "kev")
            train_baseline(laya_bundle, baseline_output, hash_buckets=4096)

            laya_examples, _ = load_held_out_examples(laya_bundle, "laya")
            kev_examples, _ = load_held_out_examples(kev_bundle, "kev")

            def oracle_rows(examples, model):
                rows = []
                for example in examples:
                    if model == "laya":
                        labels = example["expected"]
                    else:
                        labels = {
                            task: question["label"]
                            for task, question in example["questions"].items()
                        }
                    rows.append({
                        "example_id": example["example_id"],
                        "predictions": {
                            task: {"label": labels[task]}
                            for task in TASKS
                        },
                    })
                return rows

            laya_predictions = root / "laya-predictions.jsonl"
            kev_predictions = root / "kev-predictions.jsonl"
            laya_predictions.write_text(
                "".join(json.dumps(row) + "\n" for row in oracle_rows(laya_examples, "laya")),
                encoding="utf-8",
            )
            kev_predictions.write_text(
                "".join(json.dumps(row) + "\n" for row in oracle_rows(kev_examples, "kev")),
                encoding="utf-8",
            )

            report = build_benchmark(
                laya_bundle,
                kev_bundle,
                laya_predictions,
                kev_predictions,
                baseline_output / "baseline-model.json",
                baseline_output / "test-predictions.jsonl",
                bootstrap_samples=150,
                seed=123,
            )

        self.assertTrue(report["lineage_verified"])
        self.assertEqual(report["held_out_examples"], 6)
        self.assertTrue(report["uncertainty"]["available"])
        self.assertEqual(report["uncertainty"]["resampling_unit"], "post_group")
        self.assertEqual(report["uncertainty"]["cluster_count"], 6)
        self.assertTrue(report["model_comparison"]["dataset_fingerprints"]["shared_index_verified"])
        paired = report["uncertainty"]["tasks"]["sentiment"]["paired_differences"]
        self.assertIn("laya_minus_kev", paired)
        self.assertEqual(paired["laya_minus_kev"]["accuracy"]["lower_95"], 0.0)
        self.assertEqual(paired["laya_minus_kev"]["accuracy"]["upper_95"], 0.0)
        self.assertEqual(set(report["point_estimates"]), {"laya", "kev", "baseline"})

    def test_benchmark_rejects_partial_predictions_and_unmatched_baseline_arguments(self):
        from training.benchmark_classifiers import build_benchmark

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            laya_bundle = root / "laya.zip"
            kev_bundle = root / "kev.zip"
            predictions = root / "predictions.jsonl"
            create_matching_bundle(laya_bundle, "laya")
            create_matching_bundle(kev_bundle, "kev")
            predictions.write_text(
                json.dumps({"example_id": "unknown", "predictions": {}}) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Provide both"):
                build_benchmark(
                    laya_bundle,
                    kev_bundle,
                    predictions,
                    predictions,
                    baseline_model_path=predictions,
                )

            with self.assertRaisesRegex(ValueError, "missing or incomplete"):
                build_benchmark(
                    laya_bundle,
                    kev_bundle,
                    predictions,
                    predictions,
                    bootstrap_samples=100,
                )

    def test_post_cluster_bootstrap_resamples_all_examples_in_each_post_together(self):
        from training.benchmark_classifiers import post_cluster_bootstrap

        examples = [
            {"example_id": "a-1", "expected": {"sentiment": "positive", "intent": "praise", "sarcasm": "no"}},
            {"example_id": "a-2", "expected": {"sentiment": "negative", "intent": "complaint", "sarcasm": "yes"}},
            {"example_id": "b-1", "expected": {"sentiment": "positive", "intent": "question", "sarcasm": "no"}},
        ]
        predictions = {
            "laya": {
                row["example_id"]: {
                    "predictions": {
                        task: {"label": row["expected"][task]}
                        for task in TASKS
                    }
                }
                for row in examples
            }
        }
        report = post_cluster_bootstrap(
            examples,
            predictions,
            {"a-1": "post-a", "a-2": "post-a", "b-1": "post-b"},
            "laya",
            {
                "sentiment": ["positive", "negative"],
                "intent": ["praise", "complaint", "question"],
                "sarcasm": ["yes", "no"],
            },
            samples=150,
            seed=77,
        )

        self.assertTrue(report["available"])
        self.assertEqual(report["cluster_count"], 2)
        self.assertEqual(report["example_count"], 3)
        self.assertEqual(report["tasks"]["sentiment"]["models"]["laya"]["accuracy"]["lower_95"], 1.0)

    def test_post_cluster_bootstrap_marks_single_post_uncertainty_unavailable(self):
        from training.benchmark_classifiers import post_cluster_bootstrap

        example = {
            "example_id": "only-one",
            "expected": {"sentiment": "positive", "intent": "praise", "sarcasm": "no"},
        }
        predictions = {
            "laya": {
                "only-one": {
                    "predictions": {
                        task: {"label": example["expected"][task]}
                        for task in TASKS
                    }
                }
            }
        }
        report = post_cluster_bootstrap(
            [example],
            predictions,
            {"only-one": "one-post"},
            "laya",
            {
                "sentiment": ["positive", "negative"],
                "intent": ["praise", "complaint"],
                "sarcasm": ["yes", "no"],
            },
            samples=100,
        )

        self.assertFalse(report["available"])
        self.assertEqual(report["cluster_count"], 1)
        self.assertIn("At least two", report["reason"])


if __name__ == "__main__":
    unittest.main()
