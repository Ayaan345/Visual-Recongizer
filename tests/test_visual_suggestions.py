import unittest

from training.predictions import apply_visual_suggestions


class ApplyVisualSuggestionsTests(unittest.TestCase):
    def test_applies_highest_scoring_detection_to_unconfirmed_ocr_block(self):
        blocks = [{
            "id": "b1",
            "role": "other",
            "text": "That is amazing",
            "bbox": {"x": 20, "y": 20, "width": 40, "height": 12},
            "role_confirmed": False,
        }]
        detections = [
            {
                "class_name": "comment",
                "score": 0.84,
                "bbox": {"x": 10, "y": 10, "width": 100, "height": 100},
            },
            {
                "class_name": "reply",
                "score": 0.92,
                "bbox": {"x": 15, "y": 15, "width": 80, "height": 60},
            },
        ]

        result = apply_visual_suggestions(blocks, detections)

        self.assertEqual(result[0]["suggested_role"], "reply")
        self.assertEqual(result[0]["role_confidence"], 0.92)
        self.assertFalse(result[0]["role_confirmed"])
        self.assertIn("review before confirming", result[0]["classification_reason"])

    def test_never_overwrites_a_human_confirmed_role(self):
        blocks = [{
            "id": "b1",
            "role": "comment",
            "suggested_role": "comment",
            "role_confidence": 0.75,
            "role_confirmed": True,
            "text": "Hello",
            "bbox": {"x": 20, "y": 20, "width": 40, "height": 12},
        }]
        detections = [{
            "class_name": "reply",
            "score": 0.99,
            "bbox": {"x": 0, "y": 0, "width": 100, "height": 100},
        }]

        result = apply_visual_suggestions(blocks, detections)

        self.assertEqual(result[0]["role"], "comment")
        self.assertEqual(result[0]["suggested_role"], "comment")
        self.assertTrue(result[0]["role_confirmed"])

    def test_does_not_change_blocks_outside_all_detected_boxes(self):
        blocks = [{
            "id": "b1",
            "role": "other",
            "text": "Unmatched text",
            "bbox": {"x": 250, "y": 250, "width": 40, "height": 12},
            "role_confirmed": False,
        }]
        detections = [{
            "class_name": "comment",
            "score": 0.9,
            "bbox": {"x": 0, "y": 0, "width": 100, "height": 100},
        }]

        result = apply_visual_suggestions(blocks, detections)

        self.assertEqual(result[0]["role"], "other")
        self.assertIsNone(result[0].get("suggested_role"))



    def test_prefers_detection_with_greater_ocr_box_coverage_before_confidence(self):
        blocks = [{
            "id": "b1",
            "role": "other",
            "text": "A long comment line",
            "bbox": {"x": 20, "y": 20, "width": 40, "height": 12},
            "role_confirmed": False,
        }]
        detections = [
            {
                "class_name": "reply",
                "score": 0.99,
                "bbox": {"x": 20, "y": 20, "width": 25, "height": 12},
            },
            {
                "class_name": "comment",
                "score": 0.88,
                "bbox": {"x": 20, "y": 20, "width": 40, "height": 12},
            },
        ]

        result = apply_visual_suggestions(blocks, detections)

        self.assertEqual(result[0]["suggested_role"], "comment")
        self.assertEqual(result[0]["role_match_coverage"], 1.0)
        self.assertIn("100% OCR-box coverage", result[0]["classification_reason"])

    def test_center_inside_region_is_not_enough_when_ocr_box_overlap_is_too_small(self):
        blocks = [{
            "id": "b1",
            "role": "other",
            "text": "A comment line",
            "bbox": {"x": 20, "y": 20, "width": 40, "height": 12},
            "role_confirmed": False,
        }]
        detections = [{
            "class_name": "comment",
            "score": 0.99,
            "bbox": {"x": 38, "y": 20, "width": 4, "height": 12},
        }]

        result = apply_visual_suggestions(blocks, detections)

        self.assertNotIn("suggested_role", result[0])

    def test_rejects_invalid_text_coverage_configuration(self):
        with self.assertRaisesRegex(ValueError, "minimum_text_coverage"):
            apply_visual_suggestions([], [], minimum_text_coverage=0)


if __name__ == "__main__":
    unittest.main()
