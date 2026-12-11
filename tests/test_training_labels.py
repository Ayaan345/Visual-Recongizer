import unittest

from training.labels import box_iou, parse_yolo_label_line


class TrainingLabelTests(unittest.TestCase):
    def test_converts_normalized_yolo_box_to_pixel_coordinates(self):
        class_id, box = parse_yolo_label_line(
            "2 0.150000 0.300000 0.200000 0.200000",
            image_width=200,
            image_height=100,
            class_count=6,
        )

        self.assertEqual(class_id, 2)
        for actual, expected in zip(box, [10.0, 20.0, 50.0, 40.0]):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_rejects_invalid_class_ids_and_non_finite_values(self):
        with self.assertRaisesRegex(ValueError, "Class ID"):
            parse_yolo_label_line("6 0.5 0.5 0.2 0.2", 100, 100, 6)
        with self.assertRaisesRegex(ValueError, "finite"):
            parse_yolo_label_line("1 nan 0.5 0.2 0.2", 100, 100, 6)

    def test_rejects_invalid_dimensions_and_degenerate_boxes(self):
        with self.assertRaisesRegex(ValueError, "normalized coordinates"):
            parse_yolo_label_line("1 0.5 0.5 0 0.2", 100, 100, 6)
        with self.assertRaisesRegex(ValueError, "positive"):
            parse_yolo_label_line("1 0.5 0.5 0.2 0.2", 0, 100, 6)

    def test_iou_for_overlapping_boxes(self):
        self.assertAlmostEqual(
            box_iou([0, 0, 10, 10], [5, 5, 15, 15]),
            1 / 7,
        )
        self.assertEqual(box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)


if __name__ == "__main__":
    unittest.main()
