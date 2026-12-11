import tempfile
import unittest
import uuid
import zipfile
from pathlib import Path

from PIL import Image

from app.visual_dataset import export_yolo_dataset, summarize_visual_coverage, yolo_label_rows


class VisualDatasetTests(unittest.TestCase):
    def make_record(self, screenshot_id):
        return {
            "record_id": "record-1",
            "platform": "instagram",
            "source_url": "https://instagram.com/p/abc",
            "screenshot_id": screenshot_id,
            "post_caption": "New launch",
            "hashtags": ["launch"],
            "blocks": [
                {
                    "id": "b1", "role": "comment", "role_confirmed": True,
                    "bbox": {"x": 10, "y": 20, "width": 40, "height": 20},
                },
                {
                    "id": "b2", "role": "reply", "role_confirmed": False,
                    "bbox": {"x": 5, "y": 5, "width": 30, "height": 10},
                },
            ],
        }

    def test_only_confirmed_regions_become_yolo_labels(self):
        record = self.make_record(str(uuid.uuid4()))

        rows = yolo_label_rows(record, 200, 100)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0], "2 0.150000 0.300000 0.200000 0.200000")

    def test_boxes_are_clipped_to_image_bounds(self):
        record = {
            "blocks": [{
                "role": "hashtag",
                "role_confirmed": True,
                "bbox": {"x": -10, "y": 90, "width": 30, "height": 30},
            }]
        }

        rows = yolo_label_rows(record, 100, 100)

        self.assertEqual(rows, ["1 0.100000 0.950000 0.200000 0.100000"])

    def test_exports_images_labels_and_dataset_yaml(self):
        screenshot_id = str(uuid.uuid4())
        record = self.make_record(screenshot_id)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            screenshot_dir = root / "screenshots"
            screenshot_dir.mkdir()
            Image.new("RGB", (200, 100), "white").save(screenshot_dir / f"{screenshot_id}.png")
            output = root / "visual.zip"

            summary = export_yolo_dataset([record], screenshot_dir, output)

            self.assertEqual(summary["images"], 1)
            self.assertEqual(summary["classes"], {"comment": 1})
            with zipfile.ZipFile(output) as archive:
                names = archive.namelist()
                image_path = next(name for name in names if name.startswith("images/"))
                label_path = image_path.replace("images/", "labels/").replace(".png", ".txt")
                self.assertIn(image_path, names)
                self.assertIn(label_path, names)
                self.assertIn("dataset.yaml", names)
                self.assertIn("2 0.150000 0.300000 0.200000 0.200000", archive.read(label_path).decode())
                self.assertIn("2: comment", archive.read("dataset.yaml").decode())


    def test_coverage_counts_only_exportable_confirmed_boxes(self):
        screenshot_id = str(uuid.uuid4())
        record = self.make_record(screenshot_id)
        missing_record = self.make_record(str(uuid.uuid4()))
        with tempfile.TemporaryDirectory() as directory:
            screenshot_dir = Path(directory)
            Image.new("RGB", (200, 100), "white").save(screenshot_dir / f"{screenshot_id}.png")

            summary = summarize_visual_coverage([record, missing_record], screenshot_dir)

            self.assertEqual(summary["images_with_confirmed_regions"], 1)
            self.assertEqual(summary["confirmed_boxes"], 1)
            self.assertEqual(summary["classes"]["comment"], 1)
            self.assertEqual(summary["classes_covered"], 1)
            self.assertEqual(len(summary["missing_classes"]), 5)
            self.assertEqual(summary["unconfirmed_regions"], 2)
            self.assertEqual(sum(summary["images_by_split"].values()), 1)

    def test_empty_confirmed_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            screenshot_dir = root / "screenshots"
            screenshot_dir.mkdir()
            record = self.make_record(str(uuid.uuid4()))
            with self.assertRaisesRegex(ValueError, "No screenshots"):
                export_yolo_dataset([record], screenshot_dir, root / "empty.zip")


if __name__ == "__main__":
    unittest.main()
