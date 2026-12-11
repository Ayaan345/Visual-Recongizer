import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from app.model_exports import (
    MAX_STATE_CHARS,
    build_model_state,
    export_decision_dataset,
    to_kev_record,
    to_laya_record,
)


def make_example(example_id, split="train", group="post-a", sarcasm="uncertain"):
    return {
        "example_id": example_id,
        "split": split,
        "post_group_id": group,
        "source": {"platform": "instagram", "record_id": "r1"},
        "post": {
            "caption": "Our new menu is available today.",
            "hashtags": ["#food", "#karachi"],
        },
        "conversation": {
            "kind": "reply",
            "parent_comment": {"id": "c1", "text": "How much does it cost?"},
            "ancestors": [{"id": "c1", "text": "How much does it cost?"}],
        },
        "comment": {
            "id": example_id,
            "text": "Bhai bohat acha hai 😂",
            "likes": 12,
            "reply_count": 2,
        },
        "labels": {
            "sentiment": "positive",
            "intent": "praise",
            "sarcasm": sarcasm,
        },
    }


class DecisionModelExportTests(unittest.TestCase):
    def test_laya_uses_expected_object_and_shared_question_definitions(self):
        record = to_laya_record(make_example("e1"))

        self.assertIn("state", record)
        self.assertEqual(record["expected"], {
            "sentiment": "positive",
            "intent": "praise",
            "sarcasm": "uncertain",
        })
        self.assertEqual(set(record["questions"]), {"sentiment", "intent", "sarcasm"})
        self.assertNotIn("label", record["questions"]["sentiment"])
        self.assertIn("uncertain", record["questions"]["sarcasm"]["criteria"])

    def test_kev_places_labels_inside_typed_questions(self):
        record = to_kev_record(make_example("e1"))

        self.assertNotIn("expected", record)
        self.assertEqual(record["questions"]["sentiment"]["label"], "positive")
        self.assertEqual(record["questions"]["intent"]["label"], "praise")
        self.assertEqual(record["questions"]["sarcasm"]["label"], "uncertain")
        self.assertEqual(record["questions"]["sarcasm"]["type"], "choice")

    def test_state_preserves_post_thread_and_comment_with_character_bound(self):
        example = make_example("e1")
        state = build_model_state(example)

        self.assertIn("Platform: instagram", state)
        self.assertIn("Post: Our new menu", state)
        self.assertIn("Thread: How much does it cost?", state)
        self.assertIn("Comment: Bhai bohat acha hai", state)
        self.assertLessEqual(len(state), MAX_STATE_CHARS)

        huge = make_example("e2")
        huge["post"]["caption"] = "long post " * 1000
        huge["comment"]["text"] = "important comment " * 300
        self.assertLessEqual(len(build_model_state(huge)), MAX_STATE_CHARS)

    def test_laya_zip_uses_train_validation_test_partitions(self):
        examples = [
            make_example("e1", "train", "p1"),
            make_example("e2", "validation", "p2"),
            make_example("e3", "test", "p3"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "laya.zip"
            manifest = export_decision_dataset(examples, "laya", output)

            self.assertEqual(manifest["partitions"], {
                "train": 1, "validation": 1, "test": 1
            })
            with zipfile.ZipFile(output) as archive:
                train = json.loads(archive.read("train.jsonl").decode().splitlines()[0])
                self.assertEqual(train["expected"]["sentiment"], "positive")
                self.assertIn("validation.jsonl", archive.namelist())
                self.assertIn("test.jsonl", archive.namelist())

    def test_kev_zip_maps_validation_and_test_to_calibration_and_development(self):
        examples = [
            make_example("e1", "train", "p1"),
            make_example("e2", "validation", "p2"),
            make_example("e3", "test", "p3"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "kev.zip"
            manifest = export_decision_dataset(examples, "kev", output)

            self.assertEqual(manifest["partitions"], {
                "train": 1, "calibration": 1, "development": 1
            })
            with zipfile.ZipFile(output) as archive:
                calibration = json.loads(
                    archive.read("calibration.jsonl").decode().splitlines()[0]
                )
                self.assertEqual(calibration["questions"]["sarcasm"]["label"], "uncertain")
                self.assertEqual(calibration["_meta"]["split"], "calibration")
                development = json.loads(
                    archive.read("development.jsonl").decode().splitlines()[0]
                )
                self.assertEqual(development["_meta"]["split"], "development")

    def test_rejects_one_post_group_appearing_in_multiple_splits(self):
        examples = [
            make_example("e1", "train", "same-post"),
            make_example("e2", "test", "same-post"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "multiple splits"):
                export_decision_dataset(examples, "laya", Path(directory) / "bad.zip")



    def test_exports_row_identity_sidecars_for_held_out_evaluation(self):
        examples = [make_example("e1", "test", "post-test")]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "laya.zip"
            export_decision_dataset(examples, "laya", output)

            with zipfile.ZipFile(output) as archive:
                index = json.loads(archive.read("index_test.jsonl").decode().splitlines()[0])
                self.assertEqual(index["row"], 1)
                self.assertEqual(index["example_id"], "e1")
                self.assertEqual(index["post_group_id"], "post-test")

    def test_refuses_to_create_an_empty_model_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Label examples first"):
                export_decision_dataset([], "laya", Path(directory) / "empty.zip")

    def test_rejects_invalid_or_missing_labels(self):
        example = make_example("e1")
        example["labels"]["sarcasm"] = "maybe"
        with self.assertRaisesRegex(ValueError, "invalid sarcasm"):
            to_laya_record(example)


    def test_readiness_warns_when_validation_or_test_partitions_are_empty(self):
        from app.model_exports import summarize_training_readiness

        report = summarize_training_readiness([
            make_example("e1", "train", "p1"),
        ])

        self.assertEqual(report["status"], "collect_more_data")
        self.assertEqual(report["missing_splits"], ["validation", "test"])
        self.assertEqual(report["split_counts"]["train"], 1)
        self.assertIn("Some label categories have no reviewed examples.", report["warnings"])

    def test_readiness_passes_structural_checks_for_three_independent_posts(self):
        from app.model_exports import summarize_training_readiness

        report = summarize_training_readiness([
            make_example("e1", "train", "p1"),
            make_example("e2", "validation", "p2"),
            make_example("e3", "test", "p3"),
        ])

        self.assertEqual(report["status"], "ready_for_experiment")
        self.assertEqual(report["missing_splits"], [])
        self.assertEqual(report["post_groups_crossing_splits"], [])
        self.assertEqual(report["unique_post_groups"], {
            "train": 1, "validation": 1, "test": 1
        })

    def test_readiness_reports_per_split_class_coverage(self):
        from app.model_exports import summarize_training_readiness

        examples = [
            make_example("train-1", "train", "p1", sarcasm="no"),
            make_example("train-2", "train", "p2", sarcasm="no"),
            make_example("validation-1", "validation", "p3", sarcasm="yes"),
            make_example("test-1", "test", "p4", sarcasm="uncertain"),
        ]

        report = summarize_training_readiness(examples)

        self.assertEqual(report["label_counts_by_split"]["train"]["sentiment"], {"positive": 2})
        self.assertEqual(report["label_counts_by_split"]["validation"]["sarcasm"], {"yes": 1})
        self.assertEqual(report["label_counts_by_split"]["test"]["sarcasm"], {"uncertain": 1})
        self.assertIn("sentiment", report["missing_training_label_values"])
        self.assertEqual(report["minimum_training_examples_per_label"], 5)

    def test_readiness_warns_for_training_classes_with_fewer_than_five_examples(self):
        from app.model_exports import summarize_training_readiness

        examples = [
            make_example("train-1", "train", "p1", sarcasm="no"),
            make_example("train-2", "train", "p2", sarcasm="no"),
            make_example("train-3", "train", "p3", sarcasm="no"),
            make_example("validation-1", "validation", "p4", sarcasm="yes"),
            make_example("test-1", "test", "p5", sarcasm="uncertain"),
        ]

        report = summarize_training_readiness(examples)

        self.assertEqual(report["status"], "ready_for_experiment")
        self.assertEqual(report["low_training_label_counts"]["sentiment"]["positive"], 3)
        self.assertTrue(any("fewer than 5 examples" in warning for warning in report["warnings"]))

    def test_readiness_blocks_post_level_leakage(self):
        from app.model_exports import summarize_training_readiness

        report = summarize_training_readiness([
            make_example("e1", "train", "same-post"),
            make_example("e2", "validation", "same-post"),
            make_example("e3", "test", "another-post"),
        ])

        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["post_groups_crossing_splits"], ["same-post"])
        self.assertTrue(report["blockers"])


if __name__ == "__main__":
    unittest.main()
