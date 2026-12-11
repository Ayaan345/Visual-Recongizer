import unittest

from app.quality import summarize_annotation_history, summarize_quality


class DatasetQualityTests(unittest.TestCase):
    def test_counts_label_balance_and_data_quality_signals(self):
        examples = [
            {
                "source": {"platform": "instagram"},
                "post": {"caption": "New product"},
                "conversation": {"kind": "comment"},
                "comment": {"text": "Great!", "ocr_confidence": 0.95},
                "labels": {"sentiment": "positive", "intent": "praise", "sarcasm": "no"},
            },
            {
                "source": {"platform": "tiktok"},
                "post": {"caption": "Order delayed"},
                "conversation": {"kind": "reply", "parent_comment": {"text": "Where is it?"}},
                "comment": {"text": "Great!", "ocr_confidence": 0.6},
                "labels": {"sentiment": "negative", "intent": "complaint", "sarcasm": "yes"},
            },
            {
                "source": {"platform": "instagram"},
                "post": {"caption": "Food review"},
                "conversation": {"kind": "comment"},
                "comment": {"text": "Bhai bohat acha hai", "ocr_confidence": 0.9},
                "labels": {"sentiment": None, "intent": None, "sarcasm": None},
            },
        ]

        result = summarize_quality(examples)

        self.assertEqual(result["total_examples"], 3)
        self.assertEqual(result["labeled_examples"], 2)
        self.assertEqual(result["pending_examples"], 1)
        self.assertEqual(result["sentiment"], {"positive": 1, "negative": 1})
        self.assertEqual(result["platforms"], {"instagram": 2, "tiktok": 1})
        self.assertEqual(result["signals"]["low_ocr_confidence"], 1)
        self.assertEqual(result["signals"]["hinglish_or_roman_urdu_markers"], 1)
        self.assertEqual(result["signals"]["replies_with_context"], 1)
        self.assertEqual(result["signals"]["exact_text_duplicate_groups"], 1)
        self.assertEqual(result["signals"]["same_text_different_post_context_groups"], 1)

    def test_empty_dataset_returns_zero_coverage(self):
        result = summarize_quality([])

        self.assertEqual(result["total_examples"], 0)
        self.assertEqual(result["label_coverage"], 0)

    def test_annotation_history_counts_revisions_and_context_relabeling(self):
        rows = [
            {
                "example_id": "example-a",
                "labels": {"sentiment": "positive", "intent": "praise", "sarcasm": "no"},
            },
            {
                "example_id": "example-a",
                "labels": {"sentiment": "positive", "intent": "praise", "sarcasm": "no"},
            },
            {
                "example_id": "example-a",
                "labels": {"sentiment": "negative", "intent": "complaint", "sarcasm": "yes"},
            },
            {
                "example_id": "example-a",
                "labels": {},
                "invalidated_reason": "Post context changed.",
            },
            {
                "example_id": "example-a",
                "labels": {"sentiment": "mixed", "intent": "other", "sarcasm": "uncertain"},
            },
            {
                "example_id": "example-b",
                "labels": {"sentiment": "great", "intent": "praise"},
            },
        ]

        result = summarize_annotation_history(rows)

        self.assertEqual(result["annotation_events"], 6)
        self.assertEqual(result["unique_examples_with_history"], 2)
        self.assertEqual(result["complete_review_events"], 4)
        self.assertEqual(result["partial_or_invalid_review_events"], 1)
        self.assertEqual(result["examples_with_label_revisions"], 1)
        self.assertEqual(result["label_revision_events"], 1)
        self.assertEqual(
            result["changed_label_fields"],
            {"sentiment": 1, "intent": 1, "sarcasm": 1},
        )
        self.assertEqual(result["context_invalidation_events"], 1)
        self.assertEqual(result["examples_relabelled_after_context_change"], 1)
        self.assertEqual(result["latest_complete_examples"], 1)
        self.assertEqual(result["latest_incomplete_examples"], 1)
        self.assertEqual(result["invalid_label_values"], {"sentiment": 1})

    def test_annotation_history_counts_distinct_revision_transitions_and_unhashable_values(self):
        rows = [
            {"example_id": "example-a", "labels": {
                "sentiment": "neutral", "intent": "other", "sarcasm": "no"
            }},
            {"example_id": "example-a", "labels": {
                "sentiment": "positive", "intent": "other", "sarcasm": "no"
            }},
            {"example_id": "example-a", "labels": {
                "sentiment": "negative", "intent": "complaint", "sarcasm": "yes"
            }},
            {"example_id": "example-b", "labels": {
                "sentiment": ["positive"], "intent": "praise", "sarcasm": "no"
            }},
        ]

        result = summarize_annotation_history(rows)

        self.assertEqual(result["label_revision_events"], 2)
        self.assertEqual(result["examples_with_label_revisions"], 1)
        self.assertEqual(result["invalid_label_values"], {"sentiment": 1})

    def test_annotation_history_handles_empty_and_legacy_rows(self):
        self.assertEqual(summarize_annotation_history([])["annotation_events"], 0)

        result = summarize_annotation_history([{
            "example_id": "legacy",
            "sentiment": "neutral",
            "intent": "question",
            "sarcasm": "uncertain",
        }])

        self.assertEqual(result["complete_review_events"], 1)
        self.assertEqual(result["latest_complete_examples"], 1)


if __name__ == "__main__":
    unittest.main()
