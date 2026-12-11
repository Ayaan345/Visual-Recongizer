import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from app import main
from app.model_exports import export_decision_dataset
from app.splits import assign_split


class EndToEndDatasetPipelineTests(unittest.TestCase):
    def source_url_for_split(self, target):
        for index in range(10000):
            url = f"https://example.com/social-posts/{target}-{index}"
            candidate = {
                "source": {"platform": "instagram", "source_url": url},
                "post": {"caption": f"Post for {target}", "hashtags": []},
            }
            if assign_split(candidate) == target:
                return url
        self.fail(f"Could not find a deterministic URL for the {target} split.")

    def test_record_to_human_labels_to_laya_and_kev_bundles(self):
        labels_by_split = {
            "train": ("positive", "praise", "no"),
            "validation": ("negative", "complaint", "yes"),
            "test": ("neutral", "question", "uncertain"),
        }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records_path = root / "records.jsonl"
            annotations_path = root / "annotations.jsonl"
            predictions_path = root / "model_predictions.jsonl"
            screenshot_dir = root / "screenshots"
            screenshot_dir.mkdir()

            saved_examples = []
            with (
                patch.object(main, "RECORDS_FILE", records_path),
                patch.object(main, "ANNOTATIONS_FILE", annotations_path),
                patch.object(main, "MODEL_PREDICTIONS_FILE", predictions_path),
                patch.object(main, "SCREENSHOT_DIR", screenshot_dir),
            ):
                for split, labels in labels_by_split.items():
                    record = main.RecordPayload(
                        platform="instagram",
                        source_url=self.source_url_for_split(split),
                        post_caption=f"A distinct social post for {split}",
                        hashtags=["#dataset", f"#{split}"],
                        blocks=[
                            main.TextBlock(
                                id=f"comment-{split}",
                                role="comment",
                                text=f"A complete example comment for {split}",
                                confidence=0.98,
                                role_confirmed=True,
                            )
                        ],
                    )
                    saved = main.save_record(record)
                    example_id = f'{saved["record_id"]}:comment-{split}'
                    saved_examples.append(example_id)

                queue = main.labeling_queue(limit=10)
                self.assertEqual(queue["total_examples"], 3)
                self.assertEqual(queue["pending"], 3)
                self.assertEqual(
                    {item["example_id"] for item in queue["items"]},
                    set(saved_examples),
                )

                signatures_by_id = {
                    item["example_id"]: item["context_signature"]
                    for item in queue["items"]
                }
                for split, example_id in zip(labels_by_split, saved_examples):
                    sentiment, intent, sarcasm = labels_by_split[split]
                    result = main.save_annotation(main.AnnotationPayload(
                        example_id=example_id,
                        context_signature=signatures_by_id[example_id],
                        sentiment=sentiment,
                        intent=intent,
                        sarcasm=sarcasm,
                    ))
                    self.assertTrue(result["saved"])

                labeled = main.load_labeled_examples()
                readiness = main.training_readiness()
                self.assertEqual(len(labeled), 3)
                self.assertEqual(readiness["status"], "ready_for_experiment")
                self.assertEqual(
                    readiness["split_counts"],
                    {"train": 1, "validation": 1, "test": 1},
                )
                self.assertEqual(readiness["post_groups_crossing_splits"], [])
                self.assertEqual(
                    {example["example_id"] for example in labeled},
                    set(saved_examples),
                )

                laya_zip = root / "laya.zip"
                kev_zip = root / "kev.zip"
                laya_manifest = export_decision_dataset(labeled, "laya", laya_zip)
                kev_manifest = export_decision_dataset(labeled, "kev", kev_zip)

            self.assertEqual(laya_manifest["examples"], 3)
            self.assertEqual(kev_manifest["examples"], 3)
            self.assertEqual(
                laya_manifest["partitions"],
                {"train": 1, "validation": 1, "test": 1},
            )
            self.assertEqual(
                kev_manifest["partitions"],
                {"train": 1, "calibration": 1, "development": 1},
            )

            with zipfile.ZipFile(laya_zip) as laya_archive, zipfile.ZipFile(kev_zip) as kev_archive:
                laya_index = {
                    partition: [
                        json.loads(line)["example_id"]
                        for line in laya_archive.read(f"index_{partition}.jsonl").decode("utf-8").splitlines()
                    ]
                    for partition in ("train", "validation", "test")
                }
                kev_index = {
                    partition: [
                        json.loads(line)["example_id"]
                        for line in kev_archive.read(f"index_{partition}.jsonl").decode("utf-8").splitlines()
                    ]
                    for partition in ("train", "calibration", "development")
                }
                self.assertEqual(laya_index["train"], kev_index["train"])
                self.assertEqual(laya_index["validation"], kev_index["calibration"])
                self.assertEqual(laya_index["test"], kev_index["development"])

                train_laya = json.loads(
                    laya_archive.read("train.jsonl").decode("utf-8").splitlines()[0]
                )
                train_kev = json.loads(
                    kev_archive.read("train.jsonl").decode("utf-8").splitlines()[0]
                )
                self.assertEqual(train_laya["expected"]["sentiment"], "positive")
                self.assertEqual(
                    train_kev["questions"]["sentiment"]["label"],
                    "positive",
                )


if __name__ == "__main__":
    unittest.main()
