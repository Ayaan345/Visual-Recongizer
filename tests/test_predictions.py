import unittest

from training.predictions import format_detections


class PredictionFormattingTests(unittest.TestCase):
    def test_filters_low_scores_and_background_then_maps_foreground_ids(self):
        result = format_detections(
            boxes=[
                [10, 20, 50, 40],
                [5, 5, 30, 30],
                [0, 0, 10, 10],
            ],
            labels=[3, 0, 2],
            scores=[0.91, 0.99, 0.2],
            image_width=100,
            image_height=80,
            class_names=["post_caption", "hashtag", "comment", "reply", "like_count", "reply_count"],
            score_threshold=0.35,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["class_id"], 2)
        self.assertEqual(result[0]["class_name"], "comment")
        self.assertEqual(result[0]["bbox"], {"x": 10.0, "y": 20.0, "width": 40.0, "height": 20.0})

    def test_clips_boxes_to_image_bounds_and_sorts_by_score(self):
        result = format_detections(
            boxes=[[-5, 4, 30, 25], [15, 15, 120, 90]],
            labels=[1, 6],
            scores=[0.7, 0.95],
            image_width=100,
            image_height=80,
            class_names=["post_caption", "hashtag", "comment", "reply", "like_count", "reply_count"],
        )

        self.assertEqual(result[0]["class_name"], "reply_count")
        self.assertEqual(result[1]["bbox"], {"x": 0.0, "y": 4.0, "width": 30.0, "height": 21.0})
        self.assertEqual(result[0]["bbox"]["width"], 85.0)

    def test_rejects_invalid_dimensions_or_mismatched_outputs(self):
        with self.assertRaisesRegex(ValueError, "dimensions"):
            format_detections([], [], [], 0, 10, ["comment"])
        with self.assertRaisesRegex(ValueError, "same length"):
            format_detections([[0, 0, 1, 1]], [], [], 10, 10, ["comment"])


if __name__ == "__main__":
    unittest.main()
