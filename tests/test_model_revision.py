import tempfile
import unittest
from pathlib import Path

from app.model_revision import checkpoint_revision


class CheckpointRevisionTests(unittest.TestCase):
    def test_revision_is_stable_for_same_files_and_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text('{"model":"demo"}', encoding="utf-8")
            first = checkpoint_revision(root, {"device": "cpu"})
            second = checkpoint_revision(root, {"device": "cpu"})
        self.assertEqual(first, second)
        self.assertIsNotNone(first)

    def test_revision_changes_when_checkpoint_inventory_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "weights.bin"
            weights.write_bytes(b"first")
            first = checkpoint_revision(root)
            weights.write_bytes(b"a different size")
            second = checkpoint_revision(root)
        self.assertNotEqual(first, second)

    def test_revision_changes_when_inference_configuration_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "weights.bin").write_bytes(b"weights")
            cpu = checkpoint_revision(root, {"device": "cpu", "max_state": "1024"})
            smaller_context = checkpoint_revision(root, {"device": "cpu", "max_state": "768"})
            manual_override = checkpoint_revision(root, {
                "device": "cpu", "max_state": "768", "manual_revision": "r2"
            })
        self.assertNotEqual(cpu, smaller_context)
        self.assertNotEqual(smaller_context, manual_override)

    def test_returns_none_for_missing_or_empty_checkpoint_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            empty = root / "empty"
            empty.mkdir()
            self.assertIsNone(checkpoint_revision(empty))
            self.assertIsNone(checkpoint_revision(root / "missing"))


if __name__ == "__main__":
    unittest.main()
