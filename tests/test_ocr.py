import unittest

from PIL import Image

from app.ocr import group_ocr_tokens, prepare_ocr_image


class GroupOCRTokensTests(unittest.TestCase):
    def test_groups_words_into_lines_and_sorts_by_screen_position(self):
        data = {
            "text": ["Second", "line", "Hello", "world", ""],
            "conf": ["90", "80", "100", "80", "-1"],
            "left": [10, 60, 10, 55, 0],
            "top": [60, 60, 10, 10, 0],
            "width": [40, 25, 35, 30, 0],
            "height": [12, 12, 12, 12, 0],
            "block_num": [1, 1, 1, 1, 1],
            "par_num": [1, 1, 1, 1, 1],
            "line_num": [2, 2, 1, 1, 3],
        }

        result = group_ocr_tokens(data)

        self.assertEqual([line["text"] for line in result], ["Hello world", "Second line"])
        self.assertEqual([line["id"] for line in result], ["b1", "b2"])
        self.assertEqual(result[0]["bbox"], {"x": 10, "y": 10, "width": 75, "height": 12})
        self.assertEqual(result[0]["confidence"], 0.9)


    def test_maps_upscaled_ocr_boxes_back_to_original_coordinates(self):
        data = {
            "text": ["Small", "text"],
            "conf": ["90", "90"],
            "left": [20, 130],
            "top": [40, 40],
            "width": [100, 80],
            "height": [30, 30],
            "block_num": [1, 1],
            "par_num": [1, 1],
            "line_num": [1, 1],
        }

        result = group_ocr_tokens(data, coordinate_scale=2.0)

        self.assertEqual(result[0]["bbox"], {"x": 10, "y": 20, "width": 95, "height": 15})

    def test_preprocessing_upscales_small_images_and_bounds_large_images(self):
        small = Image.new("RGB", (600, 900), "white")
        processed, scale = prepare_ocr_image(small)

        self.assertGreater(scale, 1.0)
        self.assertLessEqual(processed.width * processed.height, 12_000_000)
        self.assertEqual(processed.mode, "L")

        large = Image.new("RGB", (5000, 5000), "white")
        processed_large, large_scale = prepare_ocr_image(large)

        self.assertLess(large_scale, 1.0)
        self.assertLessEqual(processed_large.width * processed_large.height, 12_000_000)

    def test_empty_ocr_result_returns_no_blocks(self):
        self.assertEqual(group_ocr_tokens({"text": []}), [])


if __name__ == "__main__":
    unittest.main()
