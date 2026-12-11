import unittest

from app.selection import rank_for_review, select_diverse_batch


class ReviewSelectionTests(unittest.TestCase):
    def example(self, example_id, caption, comment, confidence=0.95, kind="comment"):
        return {
            "example_id": example_id,
            "source": {"platform": "instagram", "record_id": example_id},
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


    def test_prioritizes_laya_kev_disagreement_without_changing_labels(self):
        routine = self.example("routine", "New product", "The parcel arrived this morning")
        disputed = self.example("disputed", "New product", "The parcel arrived this morning")
        disputed["model_suggestions"] = {
            "laya": {"suggestions": {
                "sentiment": {"label": "positive", "probability": 0.91}
            }},
            "kev": {"suggestions": {
                "sentiment": {"label": "negative", "probability": 0.88}
            }},
        }

        ranked = rank_for_review([routine, disputed])

        self.assertEqual(ranked[0]["example_id"], "disputed")
        self.assertGreater(ranked[0]["review_priority"], ranked[1]["review_priority"])
        self.assertEqual(
            ranked[0]["model_review"]["disagreements"],
            [{
                "field": "sentiment",
                "predictions": {"kev": "negative", "laya": "positive"},
            }],
        )
        self.assertTrue(any("Laya and Kev disagree" in reason for reason in ranked[0]["review_reasons"]))
        self.assertNotIn("labels", ranked[0])

    def test_prioritizes_low_confidence_model_suggestions(self):
        example = self.example("uncertain", "New product", "Looks good")
        example["model_suggestions"] = {
            "laya": {"suggestions": {
                "sarcasm": {"label": "yes", "probability": 0.52}
            }}
        }

        ranked = rank_for_review([example])

        self.assertEqual(ranked[0]["model_review"]["disagreements"], [])
        self.assertEqual(ranked[0]["model_review"]["low_confidence"][0]["field"], "sarcasm")
        self.assertTrue(any("below 65%" in reason for reason in ranked[0]["review_reasons"]))
        self.assertGreater(ranked[0]["review_priority"], 0)

    def test_agreement_with_confident_models_does_not_add_disagreement_priority(self):
        example = self.example("agreement", "New product", "The package arrived this morning")
        example["model_suggestions"] = {
            "laya": {"suggestions": {
                "sentiment": {"label": "positive", "probability": 0.92}
            }},
            "kev": {"suggestions": {
                "sentiment": {"label": "positive", "probability": 0.89}
            }},
        }

        ranked = rank_for_review([example])

        self.assertEqual(ranked[0]["model_review"]["disagreements"], [])
        self.assertEqual(ranked[0]["model_review"]["low_confidence"], [])
        self.assertEqual(ranked[0]["review_priority"], 0)

    def test_batch_spreads_first_reviews_across_posts(self):
        examples = [
            self.example("a-top", "Post A", "Bhai bohat amazing 😂"),
            self.example("a-second", "Post A", "Not good"),
            self.example("b-first", "Post B", "The parcel arrived this morning"),
            self.example("c-first", "Post C", "A routine delivery update"),
        ]

        ranked = rank_for_review(examples)
        selected = select_diverse_batch(ranked, limit=3)

        self.assertEqual(
            [item["example_id"] for item in selected],
            ["a-top", "b-first", "c-first"],
        )

    def test_batch_allows_a_second_example_per_post_after_first_pass(self):
        ranked = [
            self.example("a-first", "Post A", "First unique comment"),
            self.example("a-second", "Post A", "Second unique comment"),
            self.example("a-third", "Post A", "Third unique comment"),
            self.example("b-first", "Post B", "First comment on B"),
            self.example("b-second", "Post B", "Second comment on B"),
        ]

        selected = select_diverse_batch(ranked, limit=4)

        self.assertEqual(
            [item["example_id"] for item in selected],
            ["a-first", "b-first", "a-second", "b-second"],
        )

    def test_duplicate_wording_is_deferred_until_batch_fallback(self):
        ranked = [
            self.example("a-original", "Post A", "Same wording here"),
            self.example("a-repeat", "Post A", "SAME WORDING HERE"),
            self.example("b-unique", "Post B", "A different comment"),
        ]

        selected = select_diverse_batch(ranked, limit=3)

        self.assertEqual(
            [item["example_id"] for item in selected],
            ["a-original", "b-unique", "a-repeat"],
        )

    def test_batch_handles_non_positive_limits(self):
        ranked = [self.example("a", "Post A", "A comment")]

        self.assertEqual(select_diverse_batch(ranked, limit=0), [])
        self.assertEqual(select_diverse_batch(ranked, limit=-1), [])
        self.assertEqual(select_diverse_batch([], limit=5), [])


if __name__ == "__main__":
    unittest.main()
