import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from PIL import Image

from app.screenshot import MAX_UPLOAD_BYTES, process_screenshot


class ScreenshotProcessingTests(unittest.TestCase):
    def test_rejects_upload_over_size_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(HTTPException) as raised:
                process_screenshot(b"x" * (MAX_UPLOAD_BYTES + 1), Path(directory))
        self.assertEqual(raised.exception.status_code, 413)

    def test_rejects_non_image_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(HTTPException) as raised:
                process_screenshot(b"not an image", Path(directory))
        self.assertEqual(raised.exception.status_code, 400)

    def test_valid_image_is_persisted_and_returns_dimensions(self):
        image_buffer = io.BytesIO()
        Image.new("RGB", (40, 30), "white").save(image_buffer, format="PNG")

        with tempfile.TemporaryDirectory() as directory:
            with patch("app.screenshot.extract_text_blocks", return_value=[]):
                result = process_screenshot(image_buffer.getvalue(), Path(directory))

            self.assertEqual((result["width"], result["height"]), (40, 30))
            self.assertEqual(result["blocks"], [])
            saved = Path(directory) / f'{result["screenshot_id"]}.png'
            self.assertTrue(saved.is_file())


if __name__ == "__main__":
    unittest.main()
