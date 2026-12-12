from __future__ import annotations

import unittest

from app.main import RecordPayload, TextBlock, validate_record_payload


class CaptureApiIntegrationTests(unittest.TestCase):
    def test_processed_capture_record_matches_existing_record_api_schema(self):
        payload = RecordPayload(
            platform="instagram",
            source_url="https://www.instagram.com/reel/ABC123456/",
            screenshot_id=None,
            post_caption="A test Reel caption",
            hashtags=["#test"],
            blocks=[
                TextBlock(id="post_caption", role="post_caption", text="A test Reel caption", role_confirmed=False),
                TextBlock(id="comment001", role="comment", text="This is a comment", bbox={"x": 10, "y": 20, "width": 120, "height": 20}, confidence=0.95, role_confirmed=False),
                TextBlock(id="reply001", role="reply", text="This is a reply", bbox={"x": 18, "y": 48, "width": 110, "height": 20}, confidence=0.9, parent_id="comment001", role_confirmed=False, suggested_role="reply", role_confidence=0.7),
            ],
        )
        validate_record_payload(payload)
        self.assertIsNone(payload.screenshot_id)
        self.assertEqual(payload.blocks[2].parent_id, "comment001")


if __name__ == "__main__":
    unittest.main()
