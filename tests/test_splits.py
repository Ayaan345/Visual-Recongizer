import unittest

from app.splits import add_splits, assign_split, normalize_source_url, post_group_key


class DatasetSplitTests(unittest.TestCase):
    def example(self, record_id, caption, source_url=None, screenshot_id=None, platform="instagram"):
        return {
            "source": {
                "platform": platform,
                "record_id": record_id,
                "source_url": source_url,
                "screenshot_id": screenshot_id,
            },
            "post": {"caption": caption, "hashtags": ["#food"]},
        }

    def test_url_normalization_removes_tracking_and_fragment(self):
        self.assertEqual(
            normalize_source_url("HTTPS://Instagram.com/p/ABC/?utm_source=feed#comments"),
            "https://instagram.com/p/ABC",
        )

    def test_examples_from_same_post_share_a_split(self):
        first = self.example("r1", "Same post", "https://instagram.com/p/ABC?utm_source=feed")
        second = self.example("r2", "Different OCR capture", "https://instagram.com/p/ABC#comments")

        self.assertEqual(post_group_key(first), post_group_key(second))
        self.assertEqual(assign_split(first), assign_split(second))

    def test_same_caption_fallback_prevents_capture_level_leakage(self):
        first = self.example("r1", "New spicy burger", screenshot_id="s1")
        second = self.example("r2", "  NEW   SPICY BURGER ", screenshot_id="s2")

        self.assertEqual(post_group_key(first), post_group_key(second))
        self.assertEqual(assign_split(first), assign_split(second))

    def test_splits_are_deterministic_and_have_expected_names(self):
        example = self.example("r1", "Test post", "https://example.com/post/1")
        self.assertEqual(assign_split(example), assign_split(example))
        self.assertIn(assign_split(example), {"train", "validation", "test"})

    def test_add_splits_includes_a_reproducible_group_id(self):
        example = self.example("r1", "Post", "https://example.com/post/1")
        first = add_splits([example])[0]
        second = add_splits([example])[0]
        self.assertEqual(first["split"], second["split"])
        self.assertEqual(first["post_group_id"], second["post_group_id"])
        self.assertEqual(len(first["post_group_id"]), 16)


if __name__ == "__main__":
    unittest.main()
