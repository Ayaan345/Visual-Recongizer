import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app import kev_predictor


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values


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


class KevPredictorTests(unittest.TestCase):
    def setUp(self):
        kev_predictor._TOKENIZER = None
        kev_predictor._MODEL = None
        kev_predictor._CHECKPOINT_PATH = None
        kev_predictor._DEVICE = None
        kev_predictor._MODEL_REVISION = None

    def tearDown(self):
        kev_predictor._TOKENIZER = None
        kev_predictor._MODEL = None
        kev_predictor._CHECKPOINT_PATH = None
        kev_predictor._DEVICE = None

    def test_reports_disabled_without_a_configured_checkpoint(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(kev_predictor.kev_status()["enabled"])
            with self.assertRaisesRegex(kev_predictor.KevUnavailableError, "not configured"):
                kev_predictor._load_model()

    def test_formats_typed_choice_answers_and_rejects_bad_probabilities(self):
        formatted = kev_predictor._format_answers(fake_answers())

        self.assertEqual(formatted["sentiment"]["label"], "negative")
        self.assertAlmostEqual(formatted["sentiment"]["probability"], 0.82)
        self.assertEqual(formatted["sarcasm"]["label"], "yes")

        answers = fake_answers()
        answers["intent"]["choice"] = "buy"
        with self.assertRaisesRegex(kev_predictor.KevUnavailableError, "invalid intent decision"):
            kev_predictor._format_answers(answers)

        answers = fake_answers()
        answers["sarcasm"]["probabilities"]["yes"] = 2.0
        with self.assertRaisesRegex(kev_predictor.KevUnavailableError, "out-of-range"):
            kev_predictor._format_answers(answers)

    def test_loads_local_checkpoint_once_and_uses_training_context(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory)
            (checkpoint_path / "checkpoint.bin").write_bytes(b"mock checkpoint")
            tokenizer = object()
            encoded = {"ids": [1, 2, 3]}
            model = Mock()
            model.encode.return_value = encoded
            model.forward.return_value = [FakeTensor([1]), FakeTensor([2]), FakeTensor([3])]
            checkpoint = Mock()
            checkpoint.load.return_value = (tokenizer, model)
            checkpoint_class = Mock(return_value=checkpoint)
            torch = SimpleNamespace(
                cuda=SimpleNamespace(is_available=lambda: False),
                backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
                no_grad=lambda: _no_grad(),
                softmax=lambda tensor, dim: {
                    1: FakeTensor([0.05, 0.82, 0.08, 0.05]),
                    2: FakeTensor([0.02, 0.80, 0.05, 0.03, 0.02, 0.08]),
                    3: FakeTensor([0.61, 0.24, 0.15]),
                }[tensor.values[0]],
            )
            kev_model = SimpleNamespace(training_context=Mock(return_value={
                "max_state": 1024, "max_branch": 1664, "max_packed": 2688
            }))
            api = SimpleNamespace(
                SystemOneRequest=Mock(side_effect=lambda **kwargs: kwargs),
                to_record=Mock(return_value=({"state": "example", "questions": []}, ["meta"])),
                to_answers=Mock(return_value=fake_answers()),
            )
            modules = {
                "torch": torch,
                "kev.checkpoint": SimpleNamespace(Checkpoint=checkpoint_class, LoadOptions=Mock()),
                "kev.model": kev_model,
                "kev.api": api,
            }

            def import_module(name):
                return modules[name]

            example = {
                "source": {"platform": "instagram"},
                "post": {"caption": "New burger"},
                "conversation": {"ancestors": [], "parent_comment": None},
                "comment": {"text": "Amazing price 🙄"},
            }

            with (
                patch.dict(os.environ, {
                    "VISUAL_RECOGNIZER_KEV_CHECKPOINT": str(checkpoint_path),
                    "VISUAL_RECOGNIZER_KEV_DEVICE": "cpu",
                }),
                patch("app.kev_predictor.importlib.import_module", side_effect=import_module),
            ):
                first = kev_predictor.suggest_labels(example)
                second = kev_predictor.suggest_labels(example)
                expected_revision = kev_predictor.kev_status()["revision"]

            self.assertTrue(first["requires_human_review"])
            self.assertEqual(first["model"], "local Kev checkpoint")
            self.assertEqual(first["model_revision"], expected_revision)
            self.assertEqual(first["suggestions"]["sentiment"]["label"], "negative")
            self.assertEqual(second["suggestions"]["intent"]["label"], "complaint")
            checkpoint_class.assert_called_once_with(str(checkpoint_path.resolve()))
            checkpoint.load.assert_called_once()
            kev_model.training_context.assert_called_with(max_state=1024)
            self.assertEqual(model.encode.call_count, 2)
            self.assertEqual(model.encode.call_args.kwargs["max_state"], 1024)
            self.assertTrue(model.encode.call_args.kwargs["strict"])
            self.assertEqual(model.forward.call_count, 2)

    def test_prediction_revision_changes_with_runtime_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            (checkpoint / "model.safetensors").write_bytes(b"first")
            with patch.dict(os.environ, {
                "VISUAL_RECOGNIZER_KEV_CHECKPOINT": str(checkpoint),
                "VISUAL_RECOGNIZER_KEV_DEVICE": "cpu",
                "VISUAL_RECOGNIZER_KEV_MAX_STATE": "1024",
                "VISUAL_RECOGNIZER_KEV_REVISION": "weights-v1",
            }):
                first = kev_predictor.kev_status()["revision"]
                os.environ["VISUAL_RECOGNIZER_KEV_MAX_STATE"] = "768"
                second = kev_predictor.kev_status()["revision"]
                os.environ["VISUAL_RECOGNIZER_KEV_REVISION"] = "weights-v2"
                third = kev_predictor.kev_status()["revision"]

            self.assertNotEqual(first, second)
            self.assertNotEqual(second, third)

    def test_rejects_missing_and_non_local_checkpoints(self):
        with patch.dict(os.environ, {"VISUAL_RECOGNIZER_KEV_CHECKPOINT": "/not/a/checkpoint"}):
            with self.assertRaisesRegex(kev_predictor.KevUnavailableError, "directory was not found"):
                kev_predictor._load_model()

    def test_rejects_unsupported_device(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {
                "VISUAL_RECOGNIZER_KEV_CHECKPOINT": directory,
                "VISUAL_RECOGNIZER_KEV_DEVICE": "tpu",
            }):
                with self.assertRaisesRegex(kev_predictor.KevUnavailableError, "must be cpu, cuda, or mps"):
                    kev_predictor._load_model()


@contextmanager
def _no_grad():
    yield


if __name__ == "__main__":
    unittest.main()
