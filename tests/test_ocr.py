import unittest

from app.ocr import group_ocr_tokens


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

    def test_empty_ocr_result_returns_no_blocks(self):
        self.assertEqual(group_ocr_tokens({"text": []}), [])


if __name__ == "__main__":
    unittest.main()
