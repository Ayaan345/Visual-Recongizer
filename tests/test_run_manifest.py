import json
import tempfile
import unittest
from pathlib import Path

from training.run_manifest import file_sha256, write_run_manifest


class RunManifestTests(unittest.TestCase):
    def test_records_hashes_and_line_counts_without_copying_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            output = root / "run"
            data.mkdir()
            train = data / "train.jsonl"
            train.write_text('{"state":"one"}\n{"state":"two"}\n', encoding="utf-8")
            validation = data / "validation.jsonl"
            validation.write_text('{"state":"three"}\n', encoding="utf-8")

            path = write_run_manifest(
                output_dir=output,
                model="laya",
                data_dir=data,
                partitions=("train", "validation", "test"),
                config={"base": "multilingual", "epochs": 2},
                command=["laya-train", "--data", str(train)],
                evaluations={"validation": {"file": str(validation)}},
            )

            manifest = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema"], "visual-recognizer.experiment.v1")
            self.assertEqual(manifest["inputs"]["train"]["records"], 2)
            self.assertEqual(manifest["inputs"]["train"]["sha256"], file_sha256(train))
            self.assertEqual(manifest["inputs"]["validation"]["records"], 1)
            self.assertNotIn("test", manifest["inputs"])
            self.assertEqual(manifest["evaluations"]["validation"]["file"], str(validation))

    def test_replaces_manifest_atomically_on_repeated_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            (data / "train.jsonl").write_text('{"state":"one"}\n', encoding="utf-8")
            output = root / "run"

            first = write_run_manifest(
                output, "kev", data, ("train",), {"epochs": 1}, ["kev.train"]
            )
            second = write_run_manifest(
                output, "kev", data, ("train",), {"epochs": 2}, ["kev.train"]
            )

            self.assertEqual(first, second)
            manifest = json.loads(second.read_text(encoding="utf-8"))
            self.assertEqual(manifest["config"]["epochs"], 2)
            self.assertFalse((output / "visual-recognizer-run.tmp").exists())


if __name__ == "__main__":
    unittest.main()
