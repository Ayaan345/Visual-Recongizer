import json
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from app import main
from app.labeling import latest_annotations


class SavedRecordUpdateTests(unittest.TestCase):
    def test_editing_comment_invalidates_its_previous_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            screenshots = root / "screenshots"
            screenshots.mkdir()
            records_path = root / "records.jsonl"
            annotations_path = root / "annotations.jsonl"
            screenshot_id = str(uuid.uuid4())
            (screenshots / f"{screenshot_id}.png").write_bytes(b"test placeholder")

            original = main.RecordPayload(
                platform="instagram",
                screenshot_id=screenshot_id,
                post_caption="New menu is live",
                blocks=[
                    main.TextBlock(
                        id="c1",
                        role="comment",
                        role_confirmed=True,
                        text="Looks amazing!",
                        confidence=0.99,
                    )
                ],
            )
            record = original.model_dump()
            record.update({"record_id": "record-1", "created_at": "2026-12-11T00:00:00+00:00"})
            records_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            annotations_path.write_text(json.dumps({
                "example_id": "record-1:c1",
                "labels": {"sentiment": "positive", "intent": "praise", "sarcasm": "no"},
            }) + "\n", encoding="utf-8")

            edited = main.RecordPayload(
                platform="instagram",
                screenshot_id=screenshot_id,
                post_caption="New menu is live",
                blocks=[
                    main.TextBlock(
                        id="c1",
                        role="comment",
                        role_confirmed=True,
                        text="Looks terrible!",
                        confidence=0.99,
                    )
                ],
            )

            with (
                patch.object(main, "RECORDS_FILE", records_path),
                patch.object(main, "ANNOTATIONS_FILE", annotations_path),
                patch.object(main, "SCREENSHOT_DIR", screenshots),
                patch.object(main, "WRITE_LOCK"),
            ):
                result = main.update_record("record-1", edited)

            self.assertEqual(result["invalidated_labels"], 1)
            self.assertEqual(latest_annotations(annotations_path)["record-1:c1"], {})
            updated_record = json.loads(records_path.read_text(encoding="utf-8"))
            self.assertEqual(updated_record["blocks"][0]["text"], "Looks terrible!")


if __name__ == "__main__":
    unittest.main()
