"""Verified, bounded browser state machine. Unknown/auth-blocked screens stop capture."""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Callable

from capture.eyes import frame_difference, hash_distance, read_cards
from capture.hands import validate_instagram_url

BLOCKERS = {"login_wall", "action_blocked"}
REEL_PATH = re.compile(r"/reel(?:s)?/([A-Za-z0-9_-]{5,})")


class Brain:
    def __init__(self, config: dict, eyes, hands, recorder, store,
                 sleep: Callable[[float], None] = time.sleep,
                 confirm_comments: Callable[[str], bool] | None = None,
                 alert: Callable[[str], None] | None = None) -> None:
        self.config = config
        self.eyes = eyes
        self.hands = hands
        self.recorder = recorder
        self.store = store
        self.sleep = sleep
        self.confirm_comments = confirm_comments or (lambda _url: False)
        self.alert = alert or (lambda message: print(message))
        self.kill_file = Path(config["safety"]["kill_file"])
        self.counters = {
            "reels_attempted": 0, "reels_completed": 0, "scrolls_attempted": 0,
            "scrolls_verified": 0, "comment_panels_verified": 0,
            "reply_expansions": 0, "stopped_for_safety": 0, "stuck_panels": 0,
        }

    def stopped(self) -> bool:
        return self.kill_file.exists()

    def look(self) -> tuple[object, dict]:
        frame = self.hands.grab_frame()
        return frame, self.eyes.look(frame)

    def settle(self) -> tuple[object, dict, bool]:
        timeout = float(self.config["timing"]["settle_timeout_s"])
        interval = float(self.config["timing"]["poll_interval_s"])
        frame, screen = self.look()
        previous_hash = None
        from capture.eyes import difference_hash
        previous_hash = difference_hash(frame)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.sleep(interval)
            next_frame, next_screen = self.look()
            current_hash = difference_hash(next_frame)
            if hash_distance(previous_hash, current_hash) <= 1:
                return next_frame, next_screen, True
            frame, screen, previous_hash = next_frame, next_screen, current_hash
        return frame, screen, False

    def reel_id(self, url: str) -> str:
        match = REEL_PATH.search(url)
        if not match:
            raise ValueError("Could not identify a Reel shortcode from the target URL.")
        return match.group(1)

    def _manual_or_auto_open(self, url: str, screen: dict, auto_open: bool) -> tuple[bool, dict]:
        if screen["label"] in BLOCKERS:
            return False, screen
        if screen["label"] == "comments_open":
            return not screen.get("comments_off", False), screen

        if auto_open:
            point = self.config["layout"].get("comment_button")
            if not isinstance(point, dict) or not {"x", "y"}.issubset(point):
                raise ValueError("Set layout.comment_button x/y fractions after calibrating your browser layout.")
            width, height = screen["size"]
            x, y = round(float(point["x"]) * width), round(float(point["y"]) * height)
            self.hands.click(x, y)
            self.sleep(float(self.config["timing"]["after_action_s"]))
            _, screen, _ = self.settle()
            return screen["label"] == "comments_open" and not screen["comments_off"], screen

        self.alert("Open this Reel's comments panel in the browser, then return to the terminal.")
        if not self.confirm_comments(url):
            return False, screen
        _, screen, _ = self.settle()
        return screen["label"] == "comments_open" and not screen["comments_off"], screen

    def _expand_visible_replies(self, screen: dict, step: int, expansions: int) -> tuple[dict, int]:
        limits = self.config["limits"]
        if not limits.get("expand_replies", False):
            return screen, expansions
        max_total = int(limits["max_replies_per_reel"])
        max_view = int(limits["max_reply_expansions_per_view"])
        opened_here = 0
        while screen["expand_buttons"] and expansions < max_total and opened_here < max_view and not self.stopped():
            button = screen["expand_buttons"][0]["bbox"]
            self.hands.click(button["x"] + button["width"] // 2, button["y"] + button["height"] // 2)
            self.sleep(float(self.config["timing"]["after_action_s"]))
            _, screen, _ = self.settle()
            if screen["label"] != "comments_open":
                break
            self.recorder.shot(
                "comments_step", screen, self.hands, step_index=step,
                action_before="expand_visible_replies", note={"reply_expansion": True},
            )
            expansions += 1
            opened_here += 1
            self.counters["reply_expansions"] += 1
        return screen, expansions

    def capture_comments(self, screen: dict) -> dict:
        limits = self.config["limits"]
        scroll_config = self.config["scroll"]
        panel = screen["panel_box"]
        step = 0
        expansions = 0
        still_count = 0
        seen_comment_keys: set[str] = set()
        status = "completed"
        while not self.stopped():
            if step >= int(limits["max_scrolls_per_reel"]):
                status = "capped_scroll_limit"
                break
            if time.monotonic() - self._reel_started > int(limits["max_seconds_per_reel"]):
                status = "capped_time_limit"
                break

            frame, current = self.look()
            if current["label"] in BLOCKERS:
                status = "stopped_blocker_" + current["label"]
                self.counters["stopped_for_safety"] += 1
                break
            if current["label"] != "comments_open":
                status = "stopped_unverified_screen"
                break

            cards = read_cards(current["lines"], panel, current["header_y"], self.config)
            for card in cards:
                normalized = " ".join((card.get("text") or "").casefold().split())
                author = (card.get("handle") or "").casefold()
                if normalized:
                    seen_comment_keys.add(author + "|" + normalized)
            self.recorder.shot("comments_step", current, self.hands, step_index=step,
                               action_before="capture_visible_comments")
            if current["end_marker"]:
                break
            if len(seen_comment_keys) >= int(limits["max_comments_per_reel"]):
                status = "capped_comment_limit"
                break

            previous_expansions = expansions
            current, expansions = self._expand_visible_replies(current, step, expansions)
            if current["label"] != "comments_open":
                status = "stopped_unverified_screen_after_reply_expansion"
                break
            before, _ = self.look()
            step_fraction = (scroll_config.get("after_expansion_fraction", scroll_config["comment_step_fraction"])
                             if expansions > previous_expansions else scroll_config["comment_step_fraction"])
            dy = max(60, round(panel["height"] * float(step_fraction)))
            self.counters["scrolls_attempted"] += 1
            self.hands.scroll(0, dy, at=(panel["x"] + panel["width"] // 2, panel["y"] + panel["height"] // 2))
            self.sleep(float(self.config["timing"]["after_action_s"]))
            after, after_screen, settled = self.settle()
            delta = frame_difference(before, after, panel)
            if delta >= float(scroll_config["moved_threshold"]):
                self.counters["scrolls_verified"] += 1
                still_count = 0
            else:
                still_count += 1
            if after_screen["label"] in BLOCKERS:
                status = "stopped_blocker_" + after_screen["label"]
                self.counters["stopped_for_safety"] += 1
                break
            if after_screen["label"] != "comments_open":
                status = "stopped_unverified_screen"
                break
            if after_screen["end_marker"]:
                self.recorder.shot("comments_step", after_screen, self.hands, step_index=step + 1,
                                   action_before="end_of_comments")
                break
            if still_count >= 2:
                self.counters["stuck_panels"] += 1
                status = "partial_stuck_panel"
                break
            step += 1
        if self.stopped():
            status = "stopped_by_kill_file"
        return {"status": status, "scrolls": step, "reply_expansions": expansions}

    def run(self, targets: list[str], auto_open_comments: bool = False) -> str:
        validated = [validate_instagram_url(url) for url in targets]
        if not validated:
            raise ValueError("Provide at least one explicit Reel URL in targets.txt.")
        if auto_open_comments:
            point = self.config["layout"].get("comment_button")
            if not isinstance(point, dict) or not {"x", "y"}.issubset(point):
                raise ValueError("Automatic comment opening is disabled until you calibrate layout.comment_button in capture/config.yaml.")
        maximum = int(self.config["limits"]["max_reels"])
        if len(validated) > maximum:
            raise ValueError(f"Target list contains {len(validated)} Reels, above the configured cap of {maximum}.")
        state = self.store.load_checkpoint() or {"completed_reels": [], "last_target_index": -1}
        completed = set(state.get("completed_reels", []))

        for index, url in enumerate(validated):
            if self.stopped():
                self.store.log("stopped", "STOP file found")
                return "stopped_by_kill_file"
            reel_id = self.reel_id(url)
            if reel_id in completed or self.store.has_completed(reel_id):
                continue
            self.counters["reels_attempted"] += 1
            self.hands.goto(url)
            self.sleep(float(self.config["timing"]["after_action_s"]))
            _, screen, _ = self.settle()
            if screen["label"] in BLOCKERS:
                self.counters["stopped_for_safety"] += 1
                self.store.log("capture_stopped", screen["label"])
                return "stopped_" + screen["label"]
            if screen.get("is_ad"):
                self.store.log("target_is_ad", url)
                continue

            self._reel_started = time.monotonic()
            self.recorder.open_session(reel_id, url)
            self.recorder.shot("feed_settled", screen, self.hands, action_before="open_target_reel")
            opened, comments_screen = self._manual_or_auto_open(url, screen, auto_open_comments)
            if not opened:
                meta = {"status": "comments_not_verified", "scrolls": 0, "reply_expansions": 0}
                self.recorder.close_session(meta["status"])
                self.store.save_reel(reel_id, url, meta["status"], meta)
                self.store.log("comments_not_verified", url)
                # A manual interaction failure must not cascade into another click/target.
                return "stopped_comments_not_verified"

            self.counters["comment_panels_verified"] += 1
            meta = self.capture_comments(comments_screen)
            self.recorder.close_session(meta["status"])
            self.store.save_reel(reel_id, url, meta["status"], meta)
            self.store.log("reel_finished", f"{reel_id}:{meta['status']}")
            if meta["status"] != "completed":
                self.store.save_checkpoint({"completed_reels": sorted(completed), "last_target_index": index})
                return meta["status"]
            completed.add(reel_id)
            self.counters["reels_completed"] += 1
            self.store.save_checkpoint({"completed_reels": sorted(completed), "last_target_index": index})

        return "completed_all_targets"
