import unittest

from training.predictions import format_detections


class DetectorThresholdFormattingTests(unittest.TestCase):
    def test_class_threshold_is_stricter_than_global_threshold(self):
        detections = format_detections(
            boxes=[[0, 0, 10, 10], [20, 20, 30, 30]],
            labels=[1, 2],
            scores=[0.70, 0.70],
            image_width=100,
            image_height=100,
            class_names=["comment", "reply"],
            score_threshold=0.35,
            class_score_thresholds={"reply": 0.80},
        )
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["class_name"], "comment")
        self.assertEqual(detections[0]["score_threshold"], 0.35)

    def test_invalid_class_thresholds_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "configured class names"):
            format_detections(
                boxes=[[0, 0, 10, 10]],
                labels=[1],
                scores=[0.9],
                image_width=100,
                image_height=100,
                class_names=["comment"],
                class_score_thresholds={"reply": 0.8},
            )
        with self.assertRaisesRegex(ValueError, "Invalid calibrated"):
            format_detections(
                boxes=[[0, 0, 10, 10]],
                labels=[1],
                scores=[0.9],
                image_width=100,
                image_height=100,
                class_names=["comment"],
                class_score_thresholds={"comment": 0.0},
            )


if __name__ == "__main__":
    unittest.main()
