import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app import laya_predictor
from app.model_exports import QUESTIONS


def fake_answers():
    return {
        "sentiment": {
            "type": "choice",
            "choice": "negative",
            "probabilities": {
                "positive": 0.05, "negative": 0.82, "neutral": 0.08, "mixed": 0.05
            },
        },
        "intent": {
            "type": "choice",
            "choice": "complaint",
            "probabilities": {
                "praise": 0.02, "complaint": 0.80, "question": 0.05,
                "purchase_intent": 0.03, "spam": 0.02, "other": 0.08
            },
        },
        "sarcasm": {
            "type": "choice",
            "choice": "yes",
            "probabilities": {"yes": 0.61, "no": 0.24, "uncertain": 0.15},
        },
    }


class LayaPredictorTests(unittest.TestCase):
    def setUp(self):
        laya_predictor._AGENT = None
        laya_predictor._AGENT_PATH = None
        laya_predictor._AGENT_QUESTIONS = None

    def tearDown(self):
        laya_predictor._AGENT = None
        laya_predictor._AGENT_PATH = None
        laya_predictor._AGENT_QUESTIONS = None

    def test_reports_disabled_without_a_configured_checkpoint(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(laya_predictor.laya_status()["enabled"])
            with self.assertRaisesRegex(laya_predictor.LayaUnavailableError, "not configured"):
                laya_predictor._load_agent()

    def test_validates_typed_answers_and_returns_probabilities(self):
        suggestions = laya_predictor.format_suggestions(fake_answers())

        self.assertEqual(suggestions["sentiment"]["label"], "negative")
        self.assertAlmostEqual(suggestions["sentiment"]["probability"], 0.82)
        self.assertEqual(suggestions["sarcasm"]["label"], "yes")

    def test_rejects_unknown_labels_and_invalid_probability_distributions(self):
        answers = fake_answers()
        answers["intent"]["choice"] = "buy"
        with self.assertRaisesRegex(laya_predictor.LayaUnavailableError, "unknown intent label"):
            laya_predictor.format_suggestions(answers)

        answers = fake_answers()
        answers["sarcasm"]["probabilities"]["yes"] = 2.0
        with self.assertRaisesRegex(laya_predictor.LayaUnavailableError, "out-of-range"):
            laya_predictor.format_suggestions(answers)

        answers = fake_answers()
        answers["sentiment"]["probabilities"]["positive"] = 0.4
        with self.assertRaisesRegex(laya_predictor.LayaUnavailableError, "invalid probability distribution"):
            laya_predictor.format_suggestions(answers)

    def test_loads_local_checkpoint_once_and_predicts_with_saved_question_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            (checkpoint / "questions.json").write_text(
                json.dumps(QUESTIONS), encoding="utf-8"
            )
            agent = Mock()
            agent.predict.return_value = {"answers": fake_answers()}
            loader = Mock(return_value=agent)
            fake_laya = SimpleNamespace(load=loader)

            example = {
                "source": {"platform": "instagram"},
                "post": {"caption": "New burger"},
                "conversation": {"ancestors": [], "parent_comment": None},
                "comment": {"text": "Amazing price 🙄"},
            }

            with (
                patch.dict(os.environ, {
                    "VISUAL_RECOGNIZER_LAYA_CHECKPOINT": str(checkpoint),
                    "VISUAL_RECOGNIZER_LAYA_DEVICE": "cpu",
                }),
                patch.dict(sys.modules, {"laya": fake_laya}),
            ):
                first = laya_predictor.suggest_labels(example)
                second = laya_predictor.suggest_labels(example)

            self.assertTrue(first["requires_human_review"])
            self.assertEqual(first["suggestions"]["sentiment"]["label"], "negative")
            self.assertEqual(second["suggestions"]["intent"]["label"], "complaint")
            loader.assert_called_once_with(str(checkpoint.resolve()), device="cpu")
            self.assertEqual(agent.predict.call_count, 2)
            state = agent.predict.call_args.args[0]
            self.assertIn("Post: New burger", state)
            self.assertIn("Comment: Amazing price 🙄", state)

    def test_rejects_missing_questions_and_non_local_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "missing"
            checkpoint.mkdir()
            with patch.dict(os.environ, {"VISUAL_RECOGNIZER_LAYA_CHECKPOINT": str(checkpoint)}):
                with self.assertRaisesRegex(laya_predictor.LayaUnavailableError, "missing questions.json"):
                    laya_predictor._load_agent()

        with patch.dict(os.environ, {"VISUAL_RECOGNIZER_LAYA_CHECKPOINT": "/path/that/does/not/exist"}):
            with self.assertRaisesRegex(laya_predictor.LayaUnavailableError, "directory was not found"):
                laya_predictor._load_agent()

    def test_rejects_incompatible_checkpoint_question_definitions(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            questions = json.loads(json.dumps(QUESTIONS))
            questions["sarcasm"]["criteria"] = {"yes": "Yes", "no": "No"}
            (checkpoint / "questions.json").write_text(json.dumps(questions), encoding="utf-8")
            with patch.dict(os.environ, {"VISUAL_RECOGNIZER_LAYA_CHECKPOINT": str(checkpoint)}):
                with self.assertRaisesRegex(laya_predictor.LayaUnavailableError, "incompatible sarcasm"):
                    laya_predictor._load_agent()


if __name__ == "__main__":
    unittest.main()
