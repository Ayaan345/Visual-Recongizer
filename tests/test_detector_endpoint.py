import unittest
from unittest.mock import patch

from fastapi import HTTPException

from app.main import DetectorRequest, detect_visual_regions


class DetectorEndpointTests(unittest.TestCase):
    def test_detector_endpoint_reports_when_optional_checkpoint_is_not_configured(self):
        payload = DetectorRequest(screenshot_id="not-used", blocks=[])

        with patch.dict("os.environ", {"VISUAL_RECOGNIZER_DETECTOR_WEIGHTS": ""}):
            with self.assertRaises(HTTPException) as raised:
                detect_visual_regions(payload)

        self.assertEqual(raised.exception.status_code, 503)
        self.assertIn("VISUAL_RECOGNIZER_DETECTOR_WEIGHTS", raised.exception.detail)


if __name__ == "__main__":
    unittest.main()
