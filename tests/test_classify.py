import unittest

from app.classify import suggest_roles


class SuggestRolesTests(unittest.TestCase):
    def make_block(self, block_id, text, x, y):
        return {
            "id": block_id,
            "text": text,
            "bbox": {"x": x, "y": y, "width": 120, "height": 18},
            "confidence": 0.95,
        }

    def test_detects_hashtags_likes_and_reply_counts(self):
        blocks = [
            self.make_block("b1", "#food #karachi", 30, 20),
            self.make_block("b2", "1.2K likes", 30, 40),
            self.make_block("b3", "View all 4 replies", 30, 60),
        ]

        result = {block["id"]: block for block in suggest_roles(blocks, 400, 800)}

        self.assertEqual(result["b1"]["suggested_role"], "hashtag")
        self.assertEqual(result["b2"]["suggested_role"], "like_count")
        self.assertEqual(result["b3"]["suggested_role"], "reply_count")
        self.assertGreater(result["b1"]["role_confidence"], 0.9)

    def test_uses_comments_heading_and_indentation_for_suggestions(self):
        blocks = [
            self.make_block("b1", "Comments", 30, 100),
            self.make_block("b2", "This is so good", 60, 150),
            self.make_block("b3", "Not really", 95, 190),
            self.make_block("b4", "3 replies", 60, 220),
        ]

        result = {block["id"]: block for block in suggest_roles(blocks, 400, 800)}

        self.assertEqual(result["b2"]["suggested_role"], "comment")
        self.assertEqual(result["b3"]["suggested_role"], "reply")
        self.assertEqual(result["b4"]["suggested_role"], "reply_count")

    def test_does_not_guess_comment_or_caption_without_comments_heading(self):
        blocks = [self.make_block("b1", "This is a lovely post", 20, 700)]

        result = suggest_roles(blocks, 400, 800)

        self.assertEqual(result[0]["suggested_role"], "other")
        self.assertEqual(result[0]["role_confidence"], 0)
        self.assertIn("ambiguous", result[0]["classification_reason"])


if __name__ == "__main__":
    unittest.main()
