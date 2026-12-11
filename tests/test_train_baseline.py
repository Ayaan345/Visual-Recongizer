import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from app import baseline_predictor

from training.train_baseline import (
    extract_features,
    fit_temperature,
    fit_validation_temperatures,
    load_bundle,
    predict_task,
    predict_example,
    fit_task,
    summarize_training_class_support,
    train_baseline,
    _evaluate_partition,
)


QUESTIONS = {
    "sentiment": {
        "criteria": {
            "positive": "positive",
            "negative": "negative",
            "neutral": "neutral",
            "mixed": "mixed",
        }
    },
    "intent": {
        "criteria": {
            "praise": "praise",
            "complaint": "complaint",
            "question": "question",
            "purchase_intent": "purchase",
            "spam": "spam",
            "other": "other",
        }
    },
    "sarcasm": {
        "criteria": {
            "yes": "yes",
            "no": "no",
            "uncertain": "uncertain",
        }
    },
}


def labels_for(index):
    sentiments = ["positive", "negative", "neutral", "mixed"]
    intents = ["praise", "complaint", "question", "purchase_intent", "spam", "other"]
    sarcasm = ["yes", "no", "uncertain"]
    return {
        "sentiment": sentiments[index % len(sentiments)],
        "intent": intents[index % len(intents)],
        "sarcasm": sarcasm[index % len(sarcasm)],
    }


def make_record(index, split, bundle_model, private_token=""):
    labels = labels_for(index)
    state = f"Platform: instagram\nPost: {split} post {index}\nComment: {labels['sentiment']} {labels['intent']} {labels['sarcasm']} {private_token}"
    if bundle_model == "laya":
        return {"state": state, "questions": QUESTIONS, "expected": labels}
    questions = {
        task: {**question, "label": labels[task]}
        for task, question in QUESTIONS.items()
    }
    return {"state": state, "questions": questions}


def create_bundle(path, bundle_model="laya", cross_split_group=False):
    if bundle_model == "laya":
        partition_names = {
            "train": "train",
            "validation": "validation",
            "held_out": "test",
        }
    else:
        partition_names = {
            "train": "train",
            "validation": "calibration",
            "held_out": "development",
        }

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps({"model": bundle_model}))
        archive.writestr("questions.json", json.dumps(QUESTIONS))
        for logical_name, archive_name in partition_names.items():
            count = {"train": 12, "validation": 3, "held_out": 3}[logical_name]
            rows = []
            indexes = []
            for row in range(count):
                index = row if logical_name == "train" else 20 + (row if logical_name == "validation" else 10 + row)
                group_id = f"group-{logical_name}-{row}"
                if cross_split_group and logical_name == "held_out" and row == 0:
                    group_id = "group-train-0"
                rows.append(make_record(
                    index,
                    logical_name,
                    bundle_model,
                    private_token="privatephrase-do-not-save" if logical_name == "train" else "",
                ))
                indexes.append({
                    "row": row + 1,
                    "example_id": f"{logical_name}-{row}",
                    "post_group_id": group_id,
                })
            archive.writestr(
                f"{archive_name}.jsonl",
                "".join(json.dumps(row) + "\n" for row in rows),
            )
            archive.writestr(
                f"index_{archive_name}.jsonl",
                "".join(json.dumps(row) + "\n" for row in indexes),
            )


class HashedNgramBaselineTests(unittest.TestCase):
    def test_feature_hashing_is_deterministic_and_handles_hinglish_emoji(self):
        first = extract_features("Bhai this is not good 😂", hash_buckets=4096)
        second = extract_features("Bhai this is not good 😂", hash_buckets=4096)
        positive = extract_features("Bhai this is good 😂", hash_buckets=4096)

        self.assertEqual(first, second)
        self.assertNotEqual(first, positive)
        self.assertTrue(all(0 <= bucket < 4096 for bucket in first))
        with self.assertRaisesRegex(ValueError, "at least 1024"):
            extract_features("hello", hash_buckets=100)

    def test_unicode_normalization_unifies_urdu_character_variants_and_marks(self):
        from training.train_baseline import FEATURE_NORMALIZATION_LEGACY, _bucket

        canonical = extract_features("کیا اچھا", hash_buckets=4096)
        arabic_variants = extract_features("كيا اَچّھـا", hash_buckets=4096)
        fullwidth_latin = extract_features("Ｂｈａｉ", hash_buckets=4096)
        plain_latin = extract_features("bhai", hash_buckets=4096)

        self.assertEqual(canonical, arabic_variants)
        self.assertEqual(fullwidth_latin, plain_latin)

        legacy = extract_features(
            "Straße",
            hash_buckets=4096,
            normalization_profile=FEATURE_NORMALIZATION_LEGACY,
        )
        self.assertIn(_bucket("w:straße", 4096), legacy)
        self.assertNotIn(_bucket("w:strasse", 4096), legacy)

    def test_unicode_only_profile_normalizes_script_without_repeat_features(self):
        from training.train_baseline import (
            FEATURE_NORMALIZATION_UNICODE_URDU_BASE,
            _bucket,
        )

        normalized = extract_features(
            "كيا",
            hash_buckets=4096,
            normalization_profile=FEATURE_NORMALIZATION_UNICODE_URDU_BASE,
        )
        expected = extract_features(
            "کیا",
            hash_buckets=4096,
            normalization_profile=FEATURE_NORMALIZATION_UNICODE_URDU_BASE,
        )
        self.assertEqual(normalized, expected)
        self.assertNotIn(_bucket("r:acha", 4096), extract_features(
            "achha",
            hash_buckets=4096,
            normalization_profile=FEATURE_NORMALIZATION_UNICODE_URDU_BASE,
        ))

    def test_repeated_character_features_link_roman_urdu_spellings(self):
        from training.train_baseline import _bucket

        shared_bucket = _bucket("r:acha", 4096)
        for spelling in ("acha", "achha", "accha"):
            features = extract_features(spelling, hash_buckets=4096)
            self.assertIn(shared_bucket, features)
            self.assertAlmostEqual(features[shared_bucket], 0.2)

        raw_spellings = [
            extract_features(spelling, hash_buckets=4096)
            for spelling in ("acha", "achha", "accha")
        ]
        self.assertNotEqual(raw_spellings[0], raw_spellings[1])
        self.assertNotEqual(raw_spellings[0], raw_spellings[2])

    def test_probability_output_is_normalized_and_covers_all_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "dataset.zip"
            create_bundle(bundle, "laya")
            data = load_bundle(bundle)
            from training.train_baseline import fit_task

            model = fit_task(
                data["partitions"]["train"],
                "sentiment",
                data["classes"]["sentiment"],
                "laya",
                hash_buckets=4096,
            )
            result = predict_task(model, "Comment: a positive praise yes", hash_buckets=4096)

        self.assertIn(result["label"], QUESTIONS["sentiment"]["criteria"])
        self.assertEqual(set(result["probabilities"]), set(QUESTIONS["sentiment"]["criteria"]))
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=6)

    def test_predict_example_extracts_one_shared_feature_vector_for_three_heads(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "laya.zip"
            create_bundle(bundle, "laya")
            data = load_bundle(bundle)
            task_models = {
                task: fit_task(
                    data["partitions"]["train"],
                    task,
                    data["classes"][task],
                    "laya",
                    hash_buckets=4096,
                )
                for task in ("sentiment", "intent", "sarcasm")
            }
            example = data["partitions"]["validation"][0]

            from unittest.mock import patch
            import training.train_baseline as baseline_module

            with patch.object(
                baseline_module,
                "extract_features",
                wraps=baseline_module.extract_features,
            ) as extract:
                result = predict_example(example, task_models, 4096)

        self.assertEqual(extract.call_count, 1)
        self.assertEqual(set(result["predictions"]), {"sentiment", "intent", "sarcasm"})

    def test_reports_training_class_support_and_low_sample_warnings(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "laya.zip"
            output = Path(directory) / "run"
            create_bundle(bundle, "laya")
            summary = train_baseline(bundle, output, hash_buckets=4096)
            model = json.loads(
                (output / "baseline-model.json").read_text(encoding="utf-8")
            )

        self.assertEqual(
            summary["training_class_support"],
            {
                "sentiment": {"positive": 3, "negative": 3, "neutral": 3, "mixed": 3},
                "intent": {
                    "praise": 2, "complaint": 2, "question": 2,
                    "purchase_intent": 2, "spam": 2, "other": 2,
                },
                "sarcasm": {"yes": 4, "no": 4, "uncertain": 4},
            },
        )
        self.assertEqual(model["training_class_support"], summary["training_class_support"])
        self.assertEqual(model["max_state_chars"], 1300)
        self.assertEqual(summary["max_state_chars"], 1300)
        self.assertEqual(summary["minimum_training_examples_per_label"], 5)
        self.assertEqual(len(summary["training_warnings"]), 3)
        self.assertTrue(all(
            "fewer than 5 training examples" in warning
            for warning in summary["training_warnings"]
        ))

    def test_reports_missing_training_classes_without_using_held_out_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "laya.zip"
            create_bundle(bundle, "laya")
            with zipfile.ZipFile(bundle) as source:
                files = {name: source.read(name) for name in source.namelist()}

            rows = [
                json.loads(line)
                for line in files["train.jsonl"].decode("utf-8").splitlines()
            ]
            for row in rows:
                row["expected"]["sentiment"] = "positive"
            files["train.jsonl"] = (
                "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
            )
            altered = Path(directory) / "altered.zip"
            with zipfile.ZipFile(altered, "w") as archive:
                for name, content in files.items():
                    archive.writestr(name, content)

            summary = train_baseline(
                altered,
                Path(directory) / "run",
                hash_buckets=4096,
            )

        self.assertEqual(
            summary["training_class_support"]["sentiment"],
            {"positive": 12, "negative": 0, "neutral": 0, "mixed": 0},
        )
        missing_warning = next(
            warning for warning in summary["training_warnings"]
            if "no training examples" in warning
        )
        self.assertIn("negative", missing_warning)
        self.assertIn("mixed", missing_warning)

    def test_temperature_scaling_improves_nll_with_enough_validation_examples(self):
        rows = [
            {"positive": 0.6, "negative": 0.4}
            for _ in range(30)
        ]
        labels = ["positive"] * 15 + ["negative"] * 15

        result = fit_temperature(
            rows,
            labels,
            ["positive", "negative"],
        )

        self.assertTrue(result["applied"])
        self.assertGreater(result["temperature"], 1.0)
        self.assertLess(result["nll_after"], result["nll_before"])
        self.assertEqual(result["validation_examples"], 30)

    def test_validation_calibration_coordinator_fits_each_task_and_fingerprints_ids(self):
        classes = {
            "sentiment": ["positive", "negative", "neutral", "mixed"],
            "intent": ["praise", "complaint", "question", "purchase_intent", "spam", "other"],
            "sarcasm": ["yes", "no", "uncertain"],
        }
        gold_pairs = {
            "sentiment": ("positive", "negative"),
            "intent": ("praise", "complaint"),
            "sarcasm": ("yes", "no"),
        }
        probability_pairs = {}
        for task, labels in gold_pairs.items():
            probabilities = {label: 0.0 for label in classes[task]}
            probabilities[labels[0]] = 0.6
            probabilities[labels[1]] = 0.4
            probability_pairs[task] = probabilities

        rows = [
            {
                "example_id": f"validation-{index}",
                "state": f"example {index}",
                "expected": {
                    task: gold_pairs[task][index % 2]
                    for task in ("sentiment", "intent", "sarcasm")
                },
            }
            for index in range(20)
        ]
        task_models = {
            task: {"task": task}
            for task in ("sentiment", "intent", "sarcasm")
        }

        from unittest.mock import patch
        with (
            patch(
                "training.train_baseline.extract_features",
                return_value={1: 1.0},
            ) as extract,
            patch(
                "training.train_baseline.predict_task_features",
                side_effect=lambda model, features: {
                    "probabilities": probability_pairs[model["task"]]
                },
            ) as predict,
        ):
            result = fit_validation_temperatures(
                task_models,
                rows,
                classes,
                "laya",
                4096,
                "validation",
            )

        self.assertEqual(extract.call_count, 20)
        self.assertEqual(predict.call_count, 60)
        expected_digest = __import__("hashlib").sha256(
            "\n".join(row["example_id"] for row in rows).encode("utf-8")
        ).hexdigest()
        for task in ("sentiment", "intent", "sarcasm"):
            self.assertTrue(result[task]["applied"])
            self.assertGreater(result[task]["temperature"], 1.0)
            self.assertEqual(task_models[task]["temperature"], result[task]["temperature"])
            self.assertEqual(result[task]["validation_ids_sha256"], expected_digest)
            self.assertEqual(result[task]["validation_partition"], "validation")

    def test_temperature_scaling_skips_small_or_single_class_validation_folds(self):
        probabilities = [{"positive": 0.8, "negative": 0.2}] * 12
        small = fit_temperature(
            probabilities,
            ["positive"] * 12,
            ["positive", "negative"],
        )
        one_class = fit_temperature(
            [{"positive": 0.8, "negative": 0.2}] * 20,
            ["positive"] * 20,
            ["positive", "negative"],
        )

        self.assertFalse(small["applied"])
        self.assertIn("at least 20", small["reason"])
        self.assertFalse(one_class["applied"])
        self.assertIn("observed validation classes", one_class["reason"])

    def test_trainer_keeps_small_validation_fold_uncalibrated_and_does_not_use_test(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "laya.zip"
            output = Path(directory) / "run"
            create_bundle(bundle, "laya")

            summary = train_baseline(bundle, output, hash_buckets=4096)
            model = json.loads(
                (output / "baseline-model.json").read_text(encoding="utf-8")
            )

        self.assertEqual(summary["validation_examples"], 3)
        for task in ("sentiment", "intent", "sarcasm"):
            calibration = model["tasks"][task]["calibration"]
            self.assertFalse(calibration["applied"])
            self.assertEqual(model["tasks"][task]["temperature"], 1.0)
            self.assertIn("Requires at least 20 validation examples", calibration["reason"])
            self.assertEqual(calibration["validation_partition"], "validation")
            self.assertEqual(len(calibration["validation_ids_sha256"]), 64)
        self.assertEqual(len(summary["calibration_warnings"]), 3)
        self.assertEqual(summary["held_out_examples"], 3)

    def test_baseline_held_out_fingerprint_uses_shared_evaluator_contract(self):
        from training.evaluation import fingerprint_example_ids

        examples = [
            {"example_id": "example-a", "questions": QUESTIONS},
            {"example_id": "example-b", "questions": QUESTIONS},
        ]
        report = _evaluate_partition(
            examples,
            [],
            "laya",
            "test",
            "hashed_multinomial_naive_bayes",
        )

        self.assertEqual(
            report["held_out_ids_sha256"],
            fingerprint_example_ids(["example-a", "example-b"]),
        )

    def test_trains_laya_bundle_on_train_only_and_writes_compatible_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "laya.zip"
            output = root / "run"
            create_bundle(bundle, "laya")

            summary = train_baseline(bundle, output, hash_buckets=4096)

            model = json.loads((output / "baseline-model.json").read_text(encoding="utf-8"))
            run = json.loads((output / "run.json").read_text(encoding="utf-8"))
            held_out = json.loads((output / "held-out-report.json").read_text(encoding="utf-8"))
            validation = json.loads((output / "validation-report.json").read_text(encoding="utf-8"))
            predictions = [
                json.loads(line)
                for line in (output / "test-predictions.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            model_text = (output / "baseline-model.json").read_text(encoding="utf-8")

        self.assertEqual(summary["training_examples"], 12)
        self.assertEqual(summary["validation_examples"], 3)
        self.assertEqual(summary["held_out_examples"], 3)
        self.assertFalse(summary["validation_metrics_are_in_sample_for_temperature_fitting"])
        self.assertIn("Never used for Naive Bayes fitting", summary["partition_usage"]["held_out"])
        self.assertFalse(held_out["used_for_model_fitting_or_calibration"])
        self.assertEqual(held_out["temperature_calibration_fit_partition"], "validation")
        self.assertFalse(validation["metrics_are_in_sample_for_temperature_fitting"])
        self.assertEqual(model["tasks"]["sentiment"]["documents"], 12)
        self.assertEqual(
            model["feature_spec"]["normalization"],
            "unicode_urdu_casefold_repeat_v1",
        )
        self.assertEqual(run["feature_spec"], model["feature_spec"])
        fingerprints = summary["dataset_fingerprints"]
        self.assertEqual(model["dataset_fingerprints"], fingerprints)
        self.assertEqual(run["dataset_fingerprints"], fingerprints)
        self.assertEqual(len(fingerprints["manifest_sha256"]), 64)
        self.assertEqual(len(fingerprints["questions_sha256"]), 64)
        self.assertEqual(
            set(fingerprints["partitions"]),
            {"train", "validation", "held_out"},
        )
        for partition in fingerprints["partitions"].values():
            self.assertEqual(len(partition["records_sha256"]), 64)
            self.assertEqual(len(partition["index_sha256"]), 64)
        self.assertEqual(
            fingerprints["partitions"]["held_out"]["records_file"],
            "test.jsonl",
        )
        self.assertEqual(
            held_out["dataset_fingerprints"]["held_out_index_sha256"],
            fingerprints["partitions"]["held_out"]["index_sha256"],
        )
        self.assertEqual(
            held_out["dataset_fingerprints"]["held_out_records_sha256"],
            fingerprints["partitions"]["held_out"]["records_sha256"],
        )
        self.assertEqual(held_out["model"], "laya")
        self.assertEqual(held_out["engine"], "hashed_multinomial_naive_bayes")
        self.assertEqual(held_out["held_out_examples"], 3)
        self.assertEqual(len(predictions), 3)
        self.assertNotIn("privatephrase-do-not-save", model_text)

    def test_trains_kev_bundle_using_kev_partition_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "kev.zip"
            output = root / "run"
            create_bundle(bundle, "kev")

            summary = train_baseline(bundle, output, hash_buckets=4096)

            self.assertEqual(summary["validation_partition"], "calibration")
            self.assertEqual(summary["held_out_partition"], "development")
            self.assertTrue((output / "calibration-predictions.jsonl").is_file())
            report = json.loads((output / "held-out-report.json").read_text(encoding="utf-8"))

        self.assertEqual(report["model"], "kev")
        self.assertEqual(report["held_out_partition"], "development")
        self.assertEqual(report["held_out_examples"], 3)

    def test_optional_feature_profile_ablation_uses_train_and_validation_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "laya.zip"
            output = root / "run"
            create_bundle(bundle, "laya")

            summary = train_baseline(
                bundle,
                output,
                hash_buckets=4096,
                compare_feature_profiles=True,
            )
            report = json.loads(
                (output / "feature-ablation.json").read_text(encoding="utf-8")
            )

        from training.train_baseline import SUPPORTED_FEATURE_NORMALIZATIONS
        self.assertEqual(set(report["profiles"]), set(SUPPORTED_FEATURE_NORMALIZATIONS))
        self.assertEqual(report["training_partition"], "train")
        self.assertEqual(report["comparison_partition"], "validation")
        self.assertFalse(report["held_out_partition_used"])
        self.assertFalse(report["temperature_scaling_applied"])
        self.assertEqual(report["training_examples"], 12)
        self.assertEqual(report["validation_examples"], 3)
        self.assertEqual(
            summary["files"]["feature_ablation"],
            "feature-ablation.json",
        )
        self.assertTrue(summary["feature_ablation_enabled"])
        self.assertFalse(summary["feature_ablation_held_out_used"])
        for profile in report["profiles"].values():
            self.assertEqual(set(profile["tasks"]), {"sentiment", "intent", "sarcasm"})
            for task_metrics in profile["tasks"].values():
                self.assertIn("macro_f1", task_metrics)
                self.assertIn("per_class", task_metrics)

    def test_trained_artifact_loads_in_the_app_baseline_predictor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "laya.zip"
            output = root / "baseline-run"
            create_bundle(bundle, "laya")
            train_baseline(bundle, output, hash_buckets=4096)
            example = {
                "source": {"platform": "instagram"},
                "post": {"caption": "Fresh burger"},
                "conversation": {"ancestors": [], "parent_comment": None},
                "comment": {"text": "Bhai this is not good 😂"},
            }

            with patch.dict(os.environ, {
                baseline_predictor.MODEL_ENV: str(output / "baseline-model.json")
            }):
                baseline_predictor._MODEL = None
                baseline_predictor._MODEL_PATH = None
                baseline_predictor._MODEL_REVISION = None
                prediction = baseline_predictor.suggest_baseline_labels(example)

            self.assertEqual(prediction["model"], baseline_predictor.MODEL_NAME)
            self.assertEqual(set(prediction["suggestions"]), {"sentiment", "intent", "sarcasm"})
            self.assertEqual(len(prediction["model_revision"]), 64)
            for item in prediction["suggestions"].values():
                self.assertAlmostEqual(sum(item["probabilities"].values()), 1.0, places=6)

    def test_rejects_post_group_leakage_between_partitions(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "leaking.zip"
            create_bundle(bundle, "laya", cross_split_group=True)

            with self.assertRaisesRegex(ValueError, "crosses dataset partitions"):
                load_bundle(bundle)


if __name__ == "__main__":
    unittest.main()
