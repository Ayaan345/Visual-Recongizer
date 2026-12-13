from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from capture.brain import Brain
from capture.memory import Recorder, Store, new_run


CONFIG = {
    "limits": {"max_reels": 1, "max_comments_per_reel": 20, "max_scrolls_per_reel": 5,
               "max_seconds_per_reel": 30, "expand_replies": False,
               "max_replies_per_reel": 10, "max_reply_expansions_per_view": 3},
    "timing": {"settle_timeout_s": 0.05, "poll_interval_s": 0.005, "after_action_s": 0},
    "scroll": {"comment_step_fraction": 0.4, "after_expansion_fraction": 0.2, "moved_threshold": 0.01},
    "safety": {"kill_file": "/path/that/does/not/exist/visual-recognizer-stop"},
    "layout": {"panel": {"x0": 0.56, "y0": 0, "x1": 1, "y1": 1},
               "video": {"x0": 0, "y0": 0, "x1": 0.56, "y1": 1},
               "caption": {"x0": 0, "y0": 0.7, "x1": 0.55, "y1": 1}},
    "threads": {"indent_fraction": 0.035},
}


class FakeHands:
    def __init__(self):
        self.image = Image.new("RGB", (400, 300), (20, 20, 20))
        self.opened = False
        self.scrolls = 0
    def grab_frame(self):
        return self.image.copy()
    def click(self, x, y):
        pass
    def scroll(self, dx, dy, at=None):
        self.scrolls += 1
        self.image = Image.new("RGB", (400, 300), (20 + self.scrolls * 30, 20, 20))
    def key(self, key):
        pass
    def goto(self, url):
        pass


class FakeEyes:
    def __init__(self, hands):
        self.hands = hands
    def look(self, image):
        if not self.hands.opened:
            return {"label": "reels_feed", "size": image.size, "is_ad": False,
                    "caption_text": "sample caption", "panel_box": {"x": 224, "y": 0, "width": 176, "height": 300}}
        return {"label": "comments_open", "size": image.size, "is_ad": False,
                "caption_text": "sample caption", "comments_off": False,
                "end_marker": self.hands.scrolls >= 1,
                "panel_box": {"x": 224, "y": 0, "width": 176, "height": 300},
                "header_y": 10, "expand_buttons": [],
                "lines": [{"text": "Comments 2", "bbox": {"x": 230, "y": 10, "width": 90, "height": 16}, "confidence": .95},
                          {"text": "@alice", "bbox": {"x": 240, "y": 55, "width": 60, "height": 16}, "confidence": .95},
                          {"text": "Great post", "bbox": {"x": 260, "y": 76, "width": 90, "height": 16}, "confidence": .95}]}


class CaptureBrainTests(unittest.TestCase):
    def test_manual_open_then_verified_scroll_captures_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_id, run_dir, _ = new_run(tmp, CONFIG)
            store = Store(run_dir / "store.db")
            recorder = Recorder(run_dir, run_id)
            hands = FakeHands()
            eyes = FakeEyes(hands)

            def confirm(_url):
                hands.opened = True
                return True

            brain = Brain(CONFIG, eyes, hands, recorder, store, sleep=lambda _seconds: None,
                          confirm_comments=confirm, alert=lambda _message: None)
            result = brain.run(["https://www.instagram.com/reel/ABC123456/"])
            completed = store.has_completed("ABC123456")
            captured_frames = len(list(run_dir.glob("*/f*.png")))
            scrolls_verified = brain.counters["scrolls_verified"]
            panels_verified = brain.counters["comment_panels_verified"]
            store.close()
            self.assertEqual(result, "completed_all_targets")
            self.assertTrue(completed)
            self.assertEqual(scrolls_verified, 1)
            self.assertEqual(panels_verified, 1)
            self.assertEqual(captured_frames, 3)

    def test_auto_open_requires_calibrated_coordinate(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_id, run_dir, _ = new_run(tmp, CONFIG)
            store = Store(run_dir / "store.db")
            recorder = Recorder(run_dir, run_id)
            hands = FakeHands()
            brain = Brain(CONFIG, FakeEyes(hands), hands, recorder, store, sleep=lambda _seconds: None)
            with self.assertRaisesRegex(ValueError, "calibrate layout.comment_button"):
                brain.run(["https://www.instagram.com/reel/ABC123456/"], auto_open_comments=True)
            store.close()


if __name__ == "__main__":
    unittest.main()
