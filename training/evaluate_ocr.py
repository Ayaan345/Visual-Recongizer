from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from training.evaluation import fingerprint_example_ids


NORMALIZATIONS = ("unicode_nfkc_casefold_v1", "unicode_nfc_case_sensitive_v1")


def normalize_ocr_text(text: str, normalization: str = NORMALIZATIONS[0]) -> str:
    if normalization not in NORMALIZATIONS:
        raise ValueError("Unsupported OCR normalization profile.")
    if not isinstance(text, str):
        raise ValueError("OCR reference and prediction must be strings.")
    form = "NFKC" if normalization == NORMALIZATIONS[0] else "NFC"
    value = unicodedata.normalize(form, text)
    if normalization == NORMALIZATIONS[0]:
        value = value.casefold()
    return " ".join(value.split())


def edit_distance(reference: Sequence[Any], hypothesis: Sequence[Any]) -> int:
    """Levenshtein distance using O(min(reference, hypothesis)) memory."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for row, reference_item in enumerate(reference, start=1):
        current = [row]
        for column, hypothesis_item in enumerate(hypothesis, start=1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (reference_item != hypothesis_item),
            ))
        previous = current
    return previous[-1]


def script_group(text: str) -> str:
    arabic = False
    latin = False
    for character in text:
        name = unicodedata.name(character, "")
        arabic |= "ARABIC" in name
        latin |= "LATIN" in name
    if arabic and latin:
        return "mixed_arabic_latin"
    if arabic:
        return "arabic_script"
    if latin:
        return "latin_script"
    return "other"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid JSONL.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object.")
            rows.append(row)
    return rows


def _empty_counts() -> dict[str, Any]:
    return {
        "examples": 0,
        "character_edits": 0,
        "reference_characters": 0,
        "word_edits": 0,
        "reference_words": 0,
        "exact_matches": 0,
        "empty_references": 0,
    }


def _add_example(counts: dict[str, Any], reference: str, prediction: str) -> None:
    ref_words = reference.split()
    pred_words = prediction.split()
    counts["examples"] += 1
    counts["character_edits"] += edit_distance(reference, prediction)
    counts["reference_characters"] += len(reference)
    counts["word_edits"] += edit_distance(ref_words, pred_words)
    counts["reference_words"] += len(ref_words)
    counts["exact_matches"] += int(reference == prediction)
    counts["empty_references"] += int(not reference)


def _finalize_counts(counts: dict[str, Any]) -> dict[str, Any]:
    return {
        **counts,
        "cer": round(counts["character_edits"] / max(1, counts["reference_characters"]), 6)
        if counts["examples"] else None,
        "wer": round(counts["word_edits"] / max(1, counts["reference_words"]), 6)
        if counts["examples"] else None,
        "exact_match_rate": round(counts["exact_matches"] / counts["examples"], 6)
        if counts["examples"] else None,
    }


def evaluate_ocr_rows(
    rows: list[dict[str, Any]],
    normalization: str = NORMALIZATIONS[0],
) -> dict[str, Any]:
    if normalization not in NORMALIZATIONS:
        raise ValueError("Unsupported OCR normalization profile.")
    if not rows:
        raise ValueError("OCR evaluation input is empty.")

    overall = _empty_counts()
    by_language: dict[str, dict[str, Any]] = defaultdict(_empty_counts)
    by_script: dict[str, dict[str, Any]] = defaultdict(_empty_counts)
    seen = set()
    ordered_ids = []
    for line_number, row in enumerate(rows, start=1):
        example_id = row.get("example_id")
        reference = row.get("reference")
        prediction = row.get("prediction")
        language = row.get("language") or "unspecified"
        if not isinstance(example_id, str) or not example_id.strip():
            raise ValueError(f"Row {line_number}: example_id is required.")
        if example_id in seen:
            raise ValueError(f"Row {line_number}: duplicate example_id {example_id}.")
        if not isinstance(reference, str) or not isinstance(prediction, str):
            raise ValueError(f"Row {line_number}: reference and prediction must be strings.")
        if not isinstance(language, str) or not language.strip():
            raise ValueError(f"Row {line_number}: language must be a non-empty string.")
        seen.add(example_id)
        ordered_ids.append(example_id)
        ref = normalize_ocr_text(reference, normalization)
        hyp = normalize_ocr_text(prediction, normalization)
        _add_example(overall, ref, hyp)
        _add_example(by_language[language.strip()], ref, hyp)
        _add_example(by_script[script_group(ref)], ref, hyp)

    return {
        "schema": "visual-recognizer.ocr-evaluation.v1",
        "normalization": normalization,
        "examples": len(rows),
        "example_ids_sha256": fingerprint_example_ids(ordered_ids),
        "overall": _finalize_counts(overall),
        "by_language": {key: _finalize_counts(value) for key, value in sorted(by_language.items())},
        "by_reference_script": {key: _finalize_counts(value) for key, value in sorted(by_script.items())},
        "metric_definitions": {
            "cer": "Levenshtein character edits divided by normalized reference code points, including spaces.",
            "wer": "Levenshtein whitespace-token edits divided by normalized reference words.",
            "empty_reference": "Empty references use a denominator of one and are counted separately.",
            "script_group": "Script group is determined from Unicode names in the corrected reference.",
        },
        "notes": [
            "Lower CER and WER are better; results depend on the quality of corrected references.",
            "Normalization profile and whitespace tokenization are part of the evaluation contract.",
            "Script groups are descriptive and are not language identification predictions.",
        ],
    }


def evaluate_ocr_file(
    input_path: Path,
    output_path: Path | None = None,
    normalization: str = NORMALIZATIONS[0],
) -> dict[str, Any]:
    if not input_path.is_file():
        raise FileNotFoundError(f"OCR evaluation input not found: {input_path}")
    raw = input_path.read_bytes()
    report = evaluate_ocr_rows(_read_jsonl(input_path), normalization)
    report["input_file"] = input_path.name
    report["input_sha256"] = hashlib.sha256(raw).hexdigest()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(output_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calculate CER/WER by OCR language and Unicode script.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("ocr-evaluation-report.json"))
    parser.add_argument("--normalization", choices=NORMALIZATIONS, default=NORMALIZATIONS[0])
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"OCR evaluation input not found: {args.input}")
    return args


def main() -> None:
    args = parse_args()
    report = evaluate_ocr_file(args.input, args.output, args.normalization)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"OCR evaluation report saved to {args.output}")


if __name__ == "__main__":
    main()
