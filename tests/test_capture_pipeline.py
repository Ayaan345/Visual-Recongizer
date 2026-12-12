from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from capture.eyes import Eyes, analyze, read_cards
from capture.memory import Recorder, Store, new_run, parse_count, purge_old_frames
from capture.process import process_session, to_visual_records


CONFIG = {
    "layout": {
        "panel": {"x0": 0.56, "y0": 0.0, "x1": 1.0, "y1": 1.0},
        "video": {"x0": 0.0, "y0": 0.0, "x1": 0.56, "y1": 1.0},
        "caption": {"x0": 0.0, "y0": 0.7, "x1": 0.55, "y1": 0.98},
        "panel_input_bar": 52, "header_gap": 8,
    },
    "threads": {"indent_fraction": 0.035},
    "merge": {"clipped_cards": "skip"},
}


def line(text, x, y, width=90, height=16):
    return {"text": text, "bbox": {"x": x, "y": y, "width": width, "height": height}, "confidence": 0.95}


class FakeHands:
    def __init__(self):
        self.image = Image.new("RGB", (400, 300), "white")
    def grab_frame(self): return self.image.copy()
    def click(self, x, y): pass
    def scroll(self, dx, dy, at=None):
        self.image = Image.new("RGB", (400, 300), (min(255, dy), 20, 20))
    def key(self, key): pass
    def goto(self, url): pass


class CapturePipelineTests(unittest.TestCase):
    def test_state_detection_distinguishes_comments_login_and_unknown(self):
        comments = [line("Comments 12", 235, 20), line("@alice", 240, 60), line("Hello", 270, 80)]
        screen = analyze(Image.new("RGB", (400, 300)), comments, CONFIG)
        self.assertEqual(screen["label"], "comments_open")
        self.assertEqual(screen["panel_box"]["x"], 224)
        login = analyze(Image.new("RGB", (400, 300)), [line("Log in to continue", 30, 30)], CONFIG)
        self.assertEqual(login["label"], "login_wall")
        unknown = analyze(Image.new("RGB", (400, 300)), [line("Welcome", 30, 30)], CONFIG)
        self.assertEqual(unknown["label"], "unknown")

    def test_read_cards_groups_text_and_preserves_different_authors(self):
        lines = [
            line("Comments 3", 230, 10),
            line("@alice", 240, 55), line("Same text", 265, 76), line("2h", 240, 96),
            line("@bob", 240, 130), line("Same text", 265, 151), line("1h", 240, 170),
        ]
        panel = {"x": 224, "y": 0, "width": 176, "height": 300}
        cards = read_cards(lines, panel, 10, CONFIG)
        self.assertEqual(len(cards), 2)
        self.assertEqual(cards[0]["text"], "Same text")
        self.assertEqual(cards[0]["handle"], "alice")
        self.assertEqual(cards[1]["handle"], "bob")

    def test_recorder_writes_manifest_incrementally_and_store_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_id, run_dir, _ = new_run(tmp, CONFIG)
            recorder = Recorder(run_dir, run_id)
            recorder.open_session("ABC123456", "https://www.instagram.com/reel/ABC123456/")
            hands = FakeHands()
            record = recorder.shot("comments_step", {"label": "comments_open", "panel_box": {"x": 1, "y": 0, "width": 2, "height": 3}}, hands, 0)
            manifest = next(run_dir.glob("*/manifest.jsonl"))
            self.assertTrue(manifest.exists())
            self.assertEqual(json.loads(manifest.read_text().splitlines()[0])["frame_id"], record["frame_id"])
            recorder.close_session("completed")
            store = Store(run_dir / "store.db")
            store.save_checkpoint({"completed_reels": ["ABC123456"], "last_target_index": 0})
            self.assertEqual(store.load_checkpoint()["completed_reels"], ["ABC123456"])
            store.save_reel("ABC123456", "https://www.instagram.com/reel/ABC123456/", "completed", {})
            self.assertTrue(store.has_completed("ABC123456"))
            store.close()

    def test_offline_processing_and_visual_record_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_id, run_dir, salt = new_run(tmp, CONFIG)
            recorder = Recorder(run_dir, run_id)
            recorder.open_session("ABC123456", "https://www.instagram.com/reel/ABC123456/")
            hands = FakeHands()
            panel = {"x": 224, "y": 0, "width": 176, "height": 300}
            frames = {
                255: [line("Comments 3", 230, 10), line("@alice", 240, 55), line("Great reel", 260, 76), line("2h", 240, 96)],
                254: [line("Comments 3", 230, 10), line("@alice", 240, 55), line("Great reel", 260, 76), line("2h", 240, 96), line("@bob", 240, 130), line("Nice", 260, 151), line("1h", 240, 170)],
            }
            for color in (255, 254):
                hands.image = Image.new("RGB", (400, 300), (color, 0, 0))
                recorder.shot("comments_step", {"label": "comments_open", "panel_box": panel, "caption_text": "A caption"}, hands)
            session_dir = recorder.session["directory"]
            recorder.close_session("completed")
            class FakeEyes:
                def look(self, image):
                    value = image.getpixel((0, 0))[0]
                    return {"lines": frames[value], "panel_box": panel, "header_y": 10}
            result = process_session(session_dir, FakeEyes(), CONFIG, salt)
            self.assertEqual(len(result["comments"]), 2)
            self.assertEqual({item["text"] for item in result["comments"]}, {"Great reel", "Nice"})
            records = to_visual_records([result], CONFIG)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["platform"], "instagram")
            self.assertTrue(all(block["role_confirmed"] is False for block in records[0]["blocks"]))
            self.assertIsNone(records[0]["screenshot_id"])

    def test_count_parsing_and_retention(self):
        self.assertEqual(parse_count("1.2K"), 1200)
        with tempfile.TemporaryDirectory() as tmp:
            run_id, run_dir, _ = new_run(tmp, CONFIG)
            recorder = Recorder(run_dir, run_id)
            recorder.open_session("ABC123456", "https://www.instagram.com/reel/ABC123456/")
            hands = FakeHands()
            recorder.shot("comments_step", {"label": "comments_open"}, hands)
            recorder.close_session()
            frame = next(run_dir.glob("*/*/f*.png"))
            frame.touch()
            import os, time
            os.utime(frame, (time.time() - 4 * 86400, time.time() - 4 * 86400))
            self.assertEqual(purge_old_frames(tmp, 3), 1)
            self.assertFalse(frame.exists())


if __name__ == "__main__":
    unittest.main()
