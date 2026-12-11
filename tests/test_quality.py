import unittest

from app.quality import summarize_quality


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


if __name__ == "__main__":
    unittest.main()
