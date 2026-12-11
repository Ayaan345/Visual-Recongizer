import unittest

from app.selection import rank_for_review


class ReviewSelectionTests(unittest.TestCase):
    def example(self, example_id, caption, comment, confidence=0.95, kind="comment"):
        return {
            "example_id": example_id,
            "post": {"caption": caption},
            "conversation": {"kind": kind, "parent_comment": None, "ancestors": []},
            "comment": {"text": comment, "ocr_confidence": confidence},
        }

    def test_prioritizes_hinglish_and_uncertain_context(self):
        examples = [
            self.example("simple", "Product launch", "The package arrived today and works well"),
            self.example("hinglish", "Food review", "Bhai bohat acha hai 😂", 0.72, "reply"),
        ]

        ranked = rank_for_review(examples)

        self.assertEqual(ranked[0]["example_id"], "hinglish")
        self.assertTrue(any("Roman Urdu" in reason for reason in ranked[0]["review_reasons"]))
        self.assertTrue(any("Low OCR" in reason for reason in ranked[0]["review_reasons"]))

    def test_flags_same_words_under_different_post_contexts(self):
        examples = [
            self.example("e1", "New phone is available", "Great! 🙄"),
            self.example("e2", "Your order is delayed again", "Great! 🙄"),
        ]

        ranked = rank_for_review(examples)

        self.assertTrue(all(item["contrastive_contexts"] for item in ranked))
        self.assertTrue(all(
            any("different post contexts" in reason for reason in item["review_reasons"])
            for item in ranked
        ))

    def test_routine_comment_is_retained_with_a_low_priority(self):
        ranked = rank_for_review([
            self.example("routine", "New product", "The parcel arrived this morning", 0.99)
        ])

        self.assertEqual(ranked[0]["example_id"], "routine")
        self.assertEqual(ranked[0]["review_priority"], 0)
        self.assertTrue(ranked[0]["review_reasons"])


if __name__ == "__main__":
    unittest.main()
