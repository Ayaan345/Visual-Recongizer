import unittest

from training.visual_metrics import DEFAULT_IOU_THRESHOLDS, evaluate_average_precision


class VisualAveragePrecisionTests(unittest.TestCase):
    def test_perfect_predictions_have_unit_ap_and_unsupported_classes_are_excluded(self):
        ground_truth = {
            "image-1": [
                {"class_id": 1, "box": [0, 0, 10, 10]},
                {"class_id": 2, "box": [20, 20, 30, 30]},
            ]
        }
        detections = {
            "image-1": [
                {"class_id": 1, "box": [0, 0, 10, 10], "score": 0.99},
                {"class_id": 2, "box": [20, 20, 30, 30], "score": 0.95},
            ]
        }
        result = evaluate_average_precision(ground_truth, detections, ["comment", "reply", "hashtag"])
        self.assertEqual(result["map_50"], 1.0)
        self.assertEqual(result["map_50_95"], 1.0)
        self.assertEqual(result["classes_in_mean"], 2)
        self.assertEqual(result["per_class"]["comment"]["ap_50"], 1.0)
        self.assertIsNone(result["per_class"]["hashtag"]["ap_50"])
        self.assertEqual(tuple(result["iou_thresholds"]), DEFAULT_IOU_THRESHOLDS)

    def test_high_confidence_false_positive_before_true_positive_reduces_ap(self):
        ground_truth = {
            "actual-image": [{"class_id": 1, "box": [0, 0, 10, 10]}],
            "empty-image": [],
        }
        detections = {
            "empty-image": [{"class_id": 1, "box": [0, 0, 10, 10], "score": 0.99}],
            "actual-image": [{"class_id": 1, "box": [0, 0, 10, 10], "score": 0.90}],
        }
        result = evaluate_average_precision(ground_truth, detections, ["comment"], iou_thresholds=[0.5])
        self.assertEqual(result["map_50"], 0.5)
        self.assertEqual(result["per_class"]["comment"]["prediction_count"], 2)

    def test_iou_threshold_changes_ap(self):
        ground_truth = {"image-1": [{"class_id": 1, "box": [0, 0, 10, 10]}]}
        detections = {
            "image-1": [{"class_id": 1, "box": [1, 0, 11, 10], "score": 0.99}]
        }
        result = evaluate_average_precision(
            ground_truth,
            detections,
            ["comment"],
            iou_thresholds=[0.5, 0.85],
        )
        self.assertEqual(result["per_class"]["comment"]["ap_50"], 1.0)
        self.assertEqual(result["per_class"]["comment"]["ap_by_iou"]["0.85"], 0.0)

    def test_empty_predictions_return_zero_for_supported_classes(self):
        result = evaluate_average_precision(
            {"image-1": [{"class_id": 1, "box": [0, 0, 10, 10]}]},
            {"image-1": []},
            ["comment"],
        )
        self.assertEqual(result["map_50"], 0.0)
        self.assertEqual(result["map_50_95"], 0.0)

    def test_invalid_boxes_scores_and_class_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive width"):
            evaluate_average_precision(
                {"image": [{"class_id": 1, "box": [5, 5, 5, 10]}]},
                {"image": []},
                ["comment"],
            )
        with self.assertRaisesRegex(ValueError, "score"):
            evaluate_average_precision(
                {"image": []},
                {"image": [{"class_id": 1, "box": [0, 0, 1, 1], "score": float("nan")}]},
                ["comment"],
            )
        with self.assertRaisesRegex(ValueError, "class_id"):
            evaluate_average_precision(
                {"image": []},
                {"image": [{"class_id": 2, "box": [0, 0, 1, 1], "score": 0.9}]},
                ["comment"],
            )




    def test_per_class_score_thresholds_require_validation_support_and_fallback_when_sparse(self):
        from training.visual_metrics import calibrate_class_score_thresholds

        ground_truth = {}
        detections = {}
        for index in range(50):
            image_id = f"image-{index}"
            box = [0, 0, 10, 10]
            ground_truth[image_id] = [{"class_id": 1, "box": box}]
            detections[image_id] = [{
                "class_id": 1,
                "box": box if index < 45 else [30, 30, 40, 40],
                "score": 0.95 if index < 45 else 0.40,
            }]

        calibration = calibrate_class_score_thresholds(
            ground_truth,
            detections,
            ["comment", "reply"],
            fallback_score_threshold=0.35,
            target_precision=0.90,
            minimum_accepted_detections=20,
            minimum_ground_truth=10,
        )

        self.assertTrue(calibration["per_class"]["comment"]["enabled"])
        self.assertEqual(calibration["thresholds"]["comment"], 0.95)
        self.assertEqual(
            calibration["per_class"]["comment"]["accepted_validation_detections"],
            45,
        )
        self.assertFalse(calibration["per_class"]["reply"]["enabled"])
        self.assertEqual(calibration["thresholds"]["reply"], 0.35)
        self.assertTrue(calibration["thresholds_use_validation_only"])
        self.assertFalse(calibration["held_out_partition_used"])


if __name__ == "__main__":
    unittest.main()
