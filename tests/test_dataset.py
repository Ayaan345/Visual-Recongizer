import unittest

from app.dataset import build_training_examples, label_context_signature, parse_count


class TrainingDatasetTests(unittest.TestCase):
    def test_parses_engagement_counts(self):
        self.assertEqual(parse_count("1.2K likes"), 1200)
        self.assertEqual(parse_count("1,234 likes"), 1234)
        self.assertEqual(parse_count("View all 23 replies"), 23)
        self.assertIsNone(parse_count("Liked by Ayaan and 20 others"))

    def test_builds_comment_and_reply_examples_with_post_context(self):
        record = {
            "record_id": "record-1",
            "platform": "instagram",
            "screenshot_id": "screen-1",
            "source_url": "https://example.invalid/post/1",
            "created_at": "2026-12-11T12:00:00+00:00",
            "post_caption": "New spicy burger",
            "hashtags": ["food", "burger"],
            "blocks": [
                {"id": "c1", "role": "comment", "role_confirmed": True, "text": "Looks good!", "confidence": 0.97},
                {"id": "r1", "role": "reply", "role_confirmed": True, "text": "Try it today", "parent_id": "c1", "confidence": 0.91},
                {"id": "l1", "role": "like_count", "text": "1.2K likes", "parent_id": "c1"},
                {"id": "rc1", "role": "reply_count", "text": "View all 4 replies", "parent_id": "c1"},
                {"id": "ui1", "role": "other", "text": "Reply"},
            ],
        }

        examples = build_training_examples(record)

        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0]["post"]["caption"], "New spicy burger")
        self.assertEqual(examples[0]["comment"]["likes"], 1200)
        self.assertEqual(examples[0]["comment"]["reply_count"], 4)
        self.assertEqual(examples[1]["conversation"]["parent_comment"]["text"], "Looks good!")
        self.assertEqual(examples[1]["conversation"]["ancestors"][0]["id"], "c1")
        self.assertIsNone(examples[1]["labels"]["sentiment"])


    def test_uses_caption_and_hashtag_blocks_when_form_fields_are_empty(self):
        record = {
            "blocks": [
                {"id": "cap", "role": "post_caption", "text": "Launch day!"},
                {"id": "tag", "role": "hashtag", "text": "#launch"},
                {"id": "c1", "role": "comment", "role_confirmed": True, "text": "Congrats"},
            ]
        }

        examples = build_training_examples(record)

        self.assertEqual(examples[0]["post"]["caption"], "Launch day!")
        self.assertEqual(examples[0]["post"]["hashtags"], ["#launch"])


    def test_context_signature_changes_when_post_or_parent_context_changes(self):
        example = {
            "source": {"platform": "instagram"},
            "post": {"caption": "New burger", "hashtags": ["food"]},
            "conversation": {"kind": "comment", "parent_comment": None, "ancestors": []},
            "comment": {"text": "Amazing!"},
        }
        changed_post = {
            **example,
            "post": {"caption": "Order delayed", "hashtags": ["food"]},
        }
        self.assertNotEqual(
            label_context_signature(example),
            label_context_signature(changed_post),
        )

    def test_malformed_parent_cycle_does_not_loop(self):
        record = {
            "blocks": [
                {"id": "c1", "role": "comment", "role_confirmed": True, "text": "A", "parent_id": "r1"},
                {"id": "r1", "role": "reply", "role_confirmed": True, "text": "B", "parent_id": "c1"},
            ]
        }

        examples = build_training_examples(record)

        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0]["conversation"]["ancestors"][0]["id"], "r1")


if __name__ == "__main__":
    unittest.main()
