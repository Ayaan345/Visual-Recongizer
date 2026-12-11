import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from app.ocr import OCRUnavailableError, extract_text_blocks, get_tesseract_language
from training.evaluate_ocr import edit_distance, evaluate_ocr_file, evaluate_ocr_rows, normalize_ocr_text


class OcrLanguageTests(unittest.TestCase):
    def test_reads_and_validates_language_code(self):
        with patch.dict("os.environ", {"VISUAL_RECOGNIZER_TESSERACT_LANG": "eng+urd"}):
            self.assertEqual(get_tesseract_language(), "eng+urd")
        with patch.dict("os.environ", {"VISUAL_RECOGNIZER_TESSERACT_LANG": "eng;bad"}):
            with self.assertRaises(OCRUnavailableError):
                get_tesseract_language()

    def test_extraction_uses_language_and_saves_original_hypothesis(self):
        data = {
            "text": ["Fresh", "burger"],
            "conf": ["90", "80"],
            "left": [10, 50],
            "top": [20, 20],
            "width": [30, 40],
            "height": [12, 12],
            "block_num": [1, 1],
            "par_num": [1, 1],
            "line_num": [1, 1],
        }
        with (
            patch.dict("os.environ", {"VISUAL_RECOGNIZER_TESSERACT_LANG": "eng+urd"}),
            patch("pytesseract.image_to_data", return_value=data) as mocked,
        ):
            blocks = extract_text_blocks(Image.new("RGB", (100, 50), "white"))
        self.assertEqual(mocked.call_args.kwargs["lang"], "eng+urd")
        self.assertEqual(blocks[0]["text"], "Fresh burger")
        self.assertEqual(blocks[0]["ocr_text"], "Fresh burger")
        self.assertEqual(blocks[0]["ocr_language"], "eng+urd")


class OcrEvaluationTests(unittest.TestCase):
    def test_edit_distance_and_normalization(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(normalize_ocr_text(" ＢＨＡＩ  "), "bhai")
        self.assertEqual(
            normalize_ocr_text("Urdu Text", "unicode_nfc_case_sensitive_v1"),
            "Urdu Text",
        )

    def test_reports_cer_wer_by_language_and_script(self):
        rows = [
            {"example_id": "en", "language": "eng", "reference": "Bhai this is good", "prediction": "Bhai this is god"},
            {"example_id": "ur", "language": "eng+urd", "reference": "یہ اچھا ہے", "prediction": "یہ اچھا ہ"},
            {"example_id": "mix", "language": "eng+urd", "reference": "Bhai یہ اچھا ہے", "prediction": "Bhai یہ اچھا"},
        ]
        report = evaluate_ocr_rows(rows)
        self.assertEqual(report["examples"], 3)
        self.assertEqual(report["by_reference_script"]["latin_script"]["examples"], 1)
        self.assertEqual(report["by_reference_script"]["arabic_script"]["examples"], 1)
        self.assertEqual(report["by_reference_script"]["mixed_arabic_latin"]["examples"], 1)
        self.assertGreater(report["overall"]["cer"], 0)
        self.assertGreater(report["overall"]["wer"], 0)

    def test_file_report_contains_hashes_not_transcripts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "pairs.jsonl"
            output_path = root / "report.json"
            input_path.write_text(json.dumps({
                "example_id": "line-1",
                "language": "eng",
                "reference": "private reference text",
                "prediction": "private OCR text",
            }) + "\n", encoding="utf-8")
            report = evaluate_ocr_file(input_path, output_path)
            saved = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(report, saved)
        self.assertNotIn("private reference text", json.dumps(saved))
        self.assertNotIn("private OCR text", json.dumps(saved))

    def test_duplicate_ids_and_empty_input_are_rejected(self):
        duplicate = {"example_id": "same", "language": "eng", "reference": "a", "prediction": "b"}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_ocr_rows([duplicate, duplicate])
        with self.assertRaisesRegex(ValueError, "empty"):
            evaluate_ocr_rows([])


if __name__ == "__main__":
    unittest.main()
