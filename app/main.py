from __future__ import annotations

import json
import os
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.dataset import build_training_examples, label_context_signature
from app.labeling import apply_annotations, has_complete_labels, latest_annotations, latest_annotation_records, latest_model_predictions, read_jsonl
from app.independent_reviews import latest_independent_review_records, normalize_reviewer_id, summarize_independent_agreement
from app.screenshot import MAX_UPLOAD_BYTES, process_screenshot
from app.ocr import get_tesseract_language, OCRUnavailableError
from app.splits import add_splits
from app.selection import rank_for_review, select_diverse_batch
from app.quality import summarize_annotation_history, summarize_quality
from app.model_exports import export_decision_dataset, summarize_training_readiness
from app.laya_predictor import LayaUnavailableError, laya_status, suggest_labels
from app.kev_predictor import KevUnavailableError, kev_status, suggest_labels as suggest_kev_labels
from app.baseline_predictor import BaselineUnavailableError, baseline_status, suggest_baseline_labels
from app.selective_policy import apply_selective_policy
from app.suggestion_metrics import summarize_suggestion_agreement
from app.visual_dataset import CLASS_NAMES, export_yolo_dataset, summarize_visual_coverage
from training.predictions import apply_visual_suggestions


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("VISUAL_RECOGNIZER_DATA_DIR", ROOT_DIR / "data")).expanduser()
SCREENSHOT_DIR = DATA_DIR / "screenshots"
RECORDS_FILE = DATA_DIR / "records.jsonl"
TRAINING_EXPORT_FILE = DATA_DIR / "training_examples.jsonl"
OCR_EXPORT_FILE = DATA_DIR / "ocr-evaluation.jsonl"
VISUAL_EXPORT_FILE = DATA_DIR / "visual_detector_dataset.zip"
ANNOTATIONS_FILE = DATA_DIR / "annotations.jsonl"
INDEPENDENT_REVIEWS_FILE = DATA_DIR / "independent_reviews.jsonl"
MODEL_PREDICTIONS_FILE = DATA_DIR / "model_predictions.jsonl"
STATIC_DIR = ROOT_DIR / "app" / "static"

WRITE_LOCK = threading.Lock()

DATA_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Visual Recognizer", version="0.20.0")


class TextBlock(BaseModel):
    id: str = Field(min_length=1, max_length=40)
    role: Literal[
        "post_caption",
        "hashtag",
        "comment",
        "reply",
        "like_count",
        "reply_count",
        "other",
    ] = "other"
    text: str = Field(min_length=1, max_length=5000)
    ocr_text: str | None = Field(default=None, max_length=5000)
    ocr_language: str | None = Field(default=None, max_length=64)
    bbox: dict[str, int] | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    parent_id: str | None = Field(default=None, max_length=40)
    suggested_role: Literal[
        "post_caption", "hashtag", "comment", "reply",
        "like_count", "reply_count", "other",
    ] | None = None
    role_confidence: float | None = Field(default=None, ge=0, le=1)
    classification_reason: str | None = Field(default=None, max_length=300)
    role_confirmed: bool = False


class DetectorRequest(BaseModel):
    screenshot_id: str = Field(min_length=1, max_length=36)
    blocks: list[TextBlock] = Field(default_factory=list, max_length=300)
    score_threshold: float = Field(default=0.35, gt=0, le=1)


class PrelabelRequest(BaseModel):
    example_id: str = Field(min_length=1, max_length=160)


class ModelLabelSuggestion(BaseModel):
    label: str = Field(min_length=1, max_length=40)
    probability: float = Field(ge=0, le=1)
    probabilities: dict[str, float]
    abstained: bool = False
    decision_status: str | None = Field(default=None, max_length=40)
    abstention_reason: str | None = Field(default=None, max_length=300)
    acceptance_threshold: float | None = Field(default=None, ge=0, le=1)
    selective_policy_revision: str | None = Field(default=None, max_length=64)


class ModelSuggestionPayload(BaseModel):
    model: Literal["local Laya checkpoint", "local Kev checkpoint", "local hashed Naive Bayes baseline"]
    revision: str | None = Field(default=None, max_length=128)
    probability_note: str | None = Field(default=None, max_length=300)
    suggestions: dict[str, ModelLabelSuggestion]


class AnnotationPayload(BaseModel):
    example_id: str = Field(min_length=1, max_length=160)
    context_signature: str | None = Field(default=None, min_length=1, max_length=64)
    sentiment: Literal["positive", "negative", "neutral", "mixed"]
    intent: Literal["praise", "complaint", "question", "purchase_intent", "spam", "other"]
    sarcasm: Literal["yes", "no", "uncertain"]
    model_suggestion: ModelSuggestionPayload | None = None
    model_suggestions: dict[Literal["laya", "kev", "baseline"], ModelSuggestionPayload] | None = None


class IndependentReviewPayload(BaseModel):
    example_id: str = Field(min_length=1, max_length=160)
    reviewer_id: str = Field(min_length=3, max_length=40, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{2,39}$")
    context_signature: str = Field(min_length=64, max_length=64)
    sentiment: Literal["positive", "negative", "neutral", "mixed"]
    intent: Literal["praise", "complaint", "question", "purchase_intent", "spam", "other"]
    sarcasm: Literal["yes", "no", "uncertain"]


class RecordPayload(BaseModel):
    platform: Literal["instagram", "tiktok", "reddit", "x", "other"]
    source_url: str | None = Field(default=None, max_length=2048)
    screenshot_id: str | None = Field(default=None, max_length=36)
    post_caption: str = Field(default="", max_length=10000)
    hashtags: list[str] = Field(default_factory=list, max_length=100)
    blocks: list[TextBlock] = Field(default_factory=list, max_length=300)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "visual-recognizer"}


@app.get("/api/ocr/status")
def ocr_status() -> dict[str, str]:
    try:
        language = get_tesseract_language()
    except OCRUnavailableError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "engine": "tesseract",
        "language": language,
        "language_environment_variable": "VISUAL_RECOGNIZER_TESSERACT_LANG",
        "note": "Tesseract and all requested language packs must be installed locally.",
    }


@app.post("/api/detect")
def detect_visual_regions(payload: DetectorRequest) -> dict:
    weights_value = os.getenv("VISUAL_RECOGNIZER_DETECTOR_WEIGHTS", "").strip()
    if not weights_value:
        raise HTTPException(
            status_code=503,
            detail="No visual detector checkpoint configured. Set VISUAL_RECOGNIZER_DETECTOR_WEIGHTS and restart the app.",
        )

    try:
        screenshot_id = str(uuid.UUID(payload.screenshot_id))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid screenshot ID.") from exc

    image_path = SCREENSHOT_DIR / f"{screenshot_id}.png"
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Screenshot not found.")

    try:
        from training.runtime import DetectorUnavailableError, predict_screenshot

        detections = predict_screenshot(
            image_path=image_path,
            checkpoint_path=Path(weights_value).expanduser(),
            score_threshold=payload.score_threshold,
            device=os.getenv("VISUAL_RECOGNIZER_DETECTOR_DEVICE", "auto"),
        )
    except DetectorUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    reviewed_blocks = apply_visual_suggestions(
        [block.model_dump() for block in payload.blocks],
        detections,
    )
    return {"detections": detections, "blocks": reviewed_blocks}


@app.get("/api/stats")
def stats() -> dict[str, int]:
    record_count = 0
    if RECORDS_FILE.exists():
        with RECORDS_FILE.open("r", encoding="utf-8") as records:
            record_count = sum(1 for line in records if line.strip())
    screenshot_count = sum(1 for path in SCREENSHOT_DIR.glob("*.png") if path.is_file())
    return {"records": record_count, "screenshots": screenshot_count}


@app.post("/api/extract")
async def extract(file: UploadFile = File(...)) -> dict:
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    try:
        return process_screenshot(contents, SCREENSHOT_DIR)
    finally:
        await file.close()


@app.post("/api/extract/batch")
async def extract_batch(files: list[UploadFile] = File(...)) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="Choose at least one screenshot.")
    if len(files) > 20:
        raise HTTPException(status_code=413, detail="A batch can contain at most 20 screenshots.")

    items = []
    for upload in files:
        try:
            contents = await upload.read(MAX_UPLOAD_BYTES + 1)
            result = process_screenshot(contents, SCREENSHOT_DIR)
            items.append({"filename": upload.filename or "screenshot", **result})
        except HTTPException as exc:
            if exc.status_code == 503:
                raise
            items.append({
                "filename": upload.filename or "screenshot",
                "error": exc.detail,
            })
        finally:
            await upload.close()

    return {"total": len(files), "items": items}


@app.get("/api/records")
def list_records(limit: int = Query(default=30, ge=1, le=100)) -> dict:
    records = deque(maxlen=limit)
    total = 0
    invalid_lines = 0
    if RECORDS_FILE.exists():
        with RECORDS_FILE.open("r", encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                total += 1
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    invalid_lines += 1

    return {
        "total": total,
        "invalid_lines": invalid_lines,
        "items": list(reversed(records)),
    }


@app.get("/api/export")
def export_records() -> FileResponse:
    RECORDS_FILE.touch(exist_ok=True)
    return FileResponse(
        RECORDS_FILE,
        media_type="application/x-ndjson",
        filename="visual-recognizer.jsonl",
    )


def append_model_predictions(
    example_id: str,
    model_suggestions: dict[str, dict],
    context_signature: str,
) -> None:
    """Persist model outputs for review prioritization, never as training labels."""
    expected_models = {
        "laya": "local Laya checkpoint",
        "kev": "local Kev checkpoint",
        "baseline": "local hashed Naive Bayes baseline",
    }
    valid = {}
    for provider, result in model_suggestions.items():
        if (
            provider not in expected_models
            or not isinstance(result, dict)
            or result.get("model") != expected_models[provider]
            or not isinstance(result.get("suggestions"), dict)
        ):
            continue
        item = {
            "model": expected_models[provider],
            "suggestions": result["suggestions"],
        }
        probability_note = result.get("probability_note")
        if isinstance(probability_note, str) and probability_note:
            item["probability_note"] = probability_note[:300]
        revision = result.get("model_revision")
        if isinstance(revision, str) and revision:
            item["revision"] = revision[:128]
        valid[provider] = item
    if not valid:
        return

    record = {
        "example_id": example_id,
        "model_suggestions": valid,
        "context_signature": context_signature,
        "predicted_at": datetime.now(timezone.utc).isoformat(),
    }
    with WRITE_LOCK:
        with MODEL_PREDICTIONS_FILE.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


@app.get("/api/labeling/queue")
def labeling_queue(limit: int = Query(default=20, ge=1, le=100)) -> dict:
    with WRITE_LOCK:
        try:
            records = read_jsonl(RECORDS_FILE)
            annotations = latest_annotations(ANNOTATIONS_FILE)
            model_predictions = latest_model_predictions(MODEL_PREDICTIONS_FILE)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    examples = [
        example
        for record in records
        for example in build_training_examples(record)
    ]
    merged = apply_annotations(examples, annotations)
    pending_examples = [
        example for example in merged if not has_complete_labels(example)
    ]
    current_revisions = {
        "laya": (laya_status() or {}).get("revision"),
        "kev": (kev_status() or {}).get("revision"),
        "baseline": (baseline_status() or {}).get("revision"),
    }
    for example in pending_examples:
        example["context_signature"] = label_context_signature(example)
        prediction = model_predictions.get(example["example_id"])
        context_matches = (
            prediction is not None
            and prediction.get("context_signature") == example["context_signature"]
        )
        cached_suggestions = prediction.get("model_suggestions", {}) if context_matches else {}
        example["model_suggestions"] = {
            provider: suggestion
            for provider, suggestion in cached_suggestions.items()
            if current_revisions.get(provider)
            and suggestion.get("revision") == current_revisions[provider]
        }
    ranked = rank_for_review(pending_examples)
    selected = select_diverse_batch(ranked, limit)
    return {
        "total_examples": len(examples),
        "labeled": len(examples) - len(ranked),
        "pending": len(ranked),
        "items": selected,
    }




@app.get("/api/labeling/independent-queue")
def independent_review_queue(
    reviewer_id: str = Query(min_length=3, max_length=40, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{2,39}$"),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict:
    """Return blind second-review examples without exposing existing labels."""
    try:
        reviewer = normalize_reviewer_id(reviewer_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    with WRITE_LOCK:
        try:
            records = read_jsonl(RECORDS_FILE)
            annotations = latest_annotation_records(ANNOTATIONS_FILE)
            independent_rows = read_jsonl(INDEPENDENT_REVIEWS_FILE)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    previous = latest_independent_review_records(independent_rows)
    candidates = []
    primary_reviewed = 0
    for record in records:
        for example in build_training_examples(record):
            example_id = example["example_id"]
            signature = label_context_signature(example)
            primary = annotations.get(example_id)
            primary_labels = primary.get("labels") if isinstance(primary, dict) else None
            if not has_complete_labels({"labels": primary_labels}) or primary.get("context_signature") != signature:
                continue
            primary_reviewed += 1
            if (example_id, reviewer, signature) in previous:
                continue
            item = dict(example)
            item["context_signature"] = signature
            # The reviewer receives context only, never primary or prior reviewer labels.
            candidates.append(item)

    ranked = rank_for_review(candidates)
    selected = select_diverse_batch(ranked, limit)
    for item in selected:
        # The shared ranking helper adds empty annotation scaffolding; remove it
        # entirely from the blind-review API response, including model artifacts.
        item.pop("labels", None)
        item.pop("model_suggestions", None)
        item.pop("model_review", None)
    return {
        "reviewer_id": reviewer,
        "primary_reviewed_examples": primary_reviewed,
        "reviewer_completed_examples": primary_reviewed - len(candidates),
        "pending": len(ranked),
        "items": selected,
        "blind": True,
    }


@app.get("/api/labeling/independent-agreement")
def independent_review_agreement() -> dict:
    with WRITE_LOCK:
        try:
            records = read_jsonl(RECORDS_FILE)
            rows = read_jsonl(INDEPENDENT_REVIEWS_FILE)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
    current = {
        example["example_id"]: label_context_signature(example)
        for record in records
        for example in build_training_examples(record)
    }
    return summarize_independent_agreement(rows, current)


@app.post("/api/labels/independent")
def save_independent_review(payload: IndependentReviewPayload) -> dict[str, str | bool | int]:
    try:
        reviewer = normalize_reviewer_id(payload.reviewer_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    with WRITE_LOCK:
        try:
            records = read_jsonl(RECORDS_FILE)
            annotations = latest_annotation_records(ANNOTATIONS_FILE)
            independent_rows = read_jsonl(INDEPENDENT_REVIEWS_FILE)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        example = next(
            (item for record in records for item in build_training_examples(record)
             if item.get("example_id") == payload.example_id),
            None,
        )
        if example is None:
            raise HTTPException(status_code=404, detail="Training example was not found.")
        signature = label_context_signature(example)
        if payload.context_signature != signature:
            raise HTTPException(status_code=409, detail="The post, comment, or thread context changed. Reload the independent-review queue.")
        primary = annotations.get(payload.example_id)
        primary_labels = primary.get("labels") if isinstance(primary, dict) else None
        if not has_complete_labels({"labels": primary_labels}) or primary.get("context_signature") != signature:
            raise HTTPException(status_code=409, detail="A current primary human review is required before an independent second review.")

        previous = latest_independent_review_records(independent_rows)
        key = (payload.example_id, reviewer, signature)
        revision = int(previous[key].get("revision", 1)) + 1 if key in previous else 1
        review = {
            "schema": "visual-recognizer.independent-review.v1",
            "example_id": payload.example_id,
            "reviewer_id": reviewer,
            "context_signature": signature,
            "labels": {
                "sentiment": payload.sentiment,
                "intent": payload.intent,
                "sarcasm": payload.sarcasm,
            },
            "label_source": "independent_human_review",
            "revision": revision,
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
        }
        with INDEPENDENT_REVIEWS_FILE.open("a", encoding="utf-8") as output:
            output.write(json.dumps(review, ensure_ascii=False) + "\n")
    return {"saved": True, "example_id": payload.example_id, "reviewer_id": reviewer, "revision": revision}

@app.get("/api/dataset/quality")
def dataset_quality() -> dict:
    with WRITE_LOCK:
        try:
            records = read_jsonl(RECORDS_FILE)
            annotation_history = read_jsonl(ANNOTATIONS_FILE)
            annotation_records = latest_annotation_records(ANNOTATIONS_FILE)
            independent_rows = read_jsonl(INDEPENDENT_REVIEWS_FILE)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    annotations = {
        example_id: annotation["labels"]
        for example_id, annotation in annotation_records.items()
    }
    examples = [
        example
        for record in records
        for example in build_training_examples(record)
    ]
    summary = summarize_quality(add_splits(apply_annotations(examples, annotations)))
    summary["visual_training"] = summarize_visual_coverage(records, SCREENSHOT_DIR)
    summary["model_suggestions"] = summarize_suggestion_agreement(annotation_records)
    summary["annotation_history"] = summarize_annotation_history(annotation_history)
    current = {example["example_id"]: label_context_signature(example) for example in examples}
    summary["independent_review_agreement"] = summarize_independent_agreement(independent_rows, current)
    return summary


@app.get("/api/laya/status")
def local_laya_status() -> dict:
    return laya_status()


@app.get("/api/decision-models/status")
def decision_models_status() -> dict:
    return {"laya": laya_status(), "kev": kev_status(), "baseline": baseline_status()}


@app.post("/api/labels/compare")
def compare_annotation_models(payload: PrelabelRequest) -> dict:
    statuses = {
        "laya": laya_status(),
        "kev": kev_status(),
        "baseline": baseline_status(),
    }
    if not any(status.get("enabled") for status in statuses.values()):
        return {
            "example_id": payload.example_id,
            "results": {
                "laya": {"error": "Local Laya is not configured."},
                "kev": {"error": "Local Kev is not configured."},
                "baseline": {"error": "Local baseline is not configured. Set VISUAL_RECOGNIZER_BASELINE_MODEL to baseline-model.json."},
            },
            "requires_human_review": True,
        }

    with WRITE_LOCK:
        try:
            records = read_jsonl(RECORDS_FILE)
            annotations = latest_annotations(ANNOTATIONS_FILE)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    example = next(
        (
            item
            for record in records
            for item in build_training_examples(record)
            if item.get("example_id") == payload.example_id
        ),
        None,
    )
    if example is None:
        raise HTTPException(status_code=404, detail="Training example was not found.")
    if has_complete_labels({**example, "labels": annotations.get(payload.example_id)}):
        raise HTTPException(status_code=409, detail="This example is already labeled. Edit or clear its labels before requesting new suggestions.")

    results = {}
    providers = (
        ("laya", laya_status, suggest_labels, LayaUnavailableError),
        ("kev", kev_status, suggest_kev_labels, KevUnavailableError),
        ("baseline", baseline_status, suggest_baseline_labels, BaselineUnavailableError),
    )
    for provider, status_function, predictor, error_type in providers:
        if not status_function()["enabled"]:
            results[provider] = {
                "error": (
                    "Local baseline is not configured. Set VISUAL_RECOGNIZER_BASELINE_MODEL to baseline-model.json."
                    if provider == "baseline"
                    else f"Local {provider.title()} is not configured."
                )
            }
            continue
        try:
            results[provider] = apply_selective_policy(provider, predictor(example))
        except error_type as exc:
            results[provider] = {"error": str(exc)}

    successful_suggestions = {
        provider: result
        for provider, result in results.items()
        if isinstance(result, dict) and "error" not in result
    }
    append_model_predictions(
        payload.example_id,
        successful_suggestions,
        label_context_signature(example),
    )

    return {
        "example_id": payload.example_id,
        "results": results,
        "requires_human_review": True,
    }


@app.post("/api/labels/suggest")
def suggest_annotation(payload: PrelabelRequest) -> dict:
    if not laya_status()["enabled"]:
        raise HTTPException(
            status_code=503,
            detail="Local Laya is not configured. Set VISUAL_RECOGNIZER_LAYA_CHECKPOINT and restart the app.",
        )

    with WRITE_LOCK:
        try:
            records = read_jsonl(RECORDS_FILE)
            annotations = latest_annotations(ANNOTATIONS_FILE)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    example = next(
        (
            item
            for record in records
            for item in build_training_examples(record)
            if item.get("example_id") == payload.example_id
        ),
        None,
    )
    if example is None:
        raise HTTPException(status_code=404, detail="Training example was not found.")
    if has_complete_labels({**example, "labels": annotations.get(payload.example_id)}):
        raise HTTPException(status_code=409, detail="This example is already labeled. Edit or clear its labels before requesting a new suggestion.")

    try:
        result = apply_selective_policy("laya", suggest_labels(example))
        append_model_predictions(
            payload.example_id,
            {"laya": result},
            label_context_signature(example),
        )
        return {
            "example_id": payload.example_id,
            **result,
        }
    except LayaUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/labels")
def save_annotation(payload: AnnotationPayload) -> dict[str, str | bool]:
    with WRITE_LOCK:
        try:
            records = read_jsonl(RECORDS_FILE)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        current_examples = {
            example["example_id"]: example
            for record in records
            for example in build_training_examples(record)
        }
        current_example = current_examples.get(payload.example_id)
        if current_example is None:
            raise HTTPException(status_code=404, detail="Training example was not found.")
        current_signature = label_context_signature(current_example)
        if not payload.context_signature or payload.context_signature != current_signature:
            raise HTTPException(
                status_code=409,
                detail=(
                    "The post, comment, or thread context changed after this example was loaded. "
                    "Reload the labeling queue and review the updated context before saving."
                ),
            )

        suggestion_records = {}
        if payload.model_suggestion is not None and payload.model_suggestions:
            raise HTTPException(status_code=422, detail="Use either model_suggestion or model_suggestions, not both.")
        if payload.model_suggestion is not None:
            provider_by_name = {
                "local Laya checkpoint": "laya",
                "local Kev checkpoint": "kev",
                "local hashed Naive Bayes baseline": "baseline",
            }
            provider = provider_by_name.get(payload.model_suggestion.model)
            if provider is None:
                raise HTTPException(status_code=422, detail="Unknown model suggestion provider.")
            suggestion_records[provider] = payload.model_suggestion
        if payload.model_suggestions:
            suggestion_records.update(payload.model_suggestions)

        expected_models = {
            "laya": "local Laya checkpoint",
            "kev": "local Kev checkpoint",
            "baseline": "local hashed Naive Bayes baseline",
        }
        expected_fields = {"sentiment", "intent", "sarcasm"}
        allowed_values = {
            "sentiment": {"positive", "negative", "neutral", "mixed"},
            "intent": {"praise", "complaint", "question", "purchase_intent", "spam", "other"},
            "sarcasm": {"yes", "no", "uncertain"},
        }
        for provider, model_suggestion in suggestion_records.items():
            if model_suggestion.model != expected_models[provider]:
                raise HTTPException(status_code=422, detail=f"Model provider does not match {provider}.")
            suggestions = model_suggestion.suggestions
            if set(suggestions) != expected_fields:
                raise HTTPException(status_code=422, detail="Model suggestions must include sentiment, intent, and sarcasm.")
            for field, allowed in allowed_values.items():
                prediction = suggestions[field]
                if prediction.label not in allowed or set(prediction.probabilities) != allowed:
                    raise HTTPException(status_code=422, detail=f"Invalid model suggestion schema for {field}.")
                values = prediction.probabilities
                if any(not 0 <= value <= 1 for value in values.values()):
                    raise HTTPException(status_code=422, detail=f"Model probabilities for {field} must be between 0 and 1.")
                total = sum(values.values())
                if abs(total - 1.0) > 0.03 or abs(values[prediction.label] - prediction.probability) > 0.002:
                    raise HTTPException(status_code=422, detail=f"Model probabilities for {field} are inconsistent.")

        annotation = {
            "example_id": payload.example_id,
            "context_signature": current_signature,
            "labels": {
                "sentiment": payload.sentiment,
                "intent": payload.intent,
                "sarcasm": payload.sarcasm,
            },
            "label_source": "human_review",
            "annotated_at": datetime.now(timezone.utc).isoformat(),
        }
        if payload.model_suggestion is not None:
            annotation["model_suggestion"] = payload.model_suggestion.model_dump()
        if suggestion_records:
            annotation["model_suggestions"] = {
                provider: suggestion.model_dump()
                for provider, suggestion in suggestion_records.items()
            }
        with ANNOTATIONS_FILE.open("a", encoding="utf-8") as output:
            output.write(json.dumps(annotation, ensure_ascii=False) + "\n")

    return {"saved": True, "example_id": payload.example_id}


@app.get("/api/export/visual")
def export_visual_dataset_file() -> FileResponse:
    temporary_path = VISUAL_EXPORT_FILE.with_suffix(".tmp")
    with WRITE_LOCK:
        try:
            records = read_jsonl(RECORDS_FILE)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        try:
            summary = export_yolo_dataset(records, SCREENSHOT_DIR, temporary_path)
        except ValueError as exc:
            temporary_path.unlink(missing_ok=True)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise
        os.replace(temporary_path, VISUAL_EXPORT_FILE)

    return FileResponse(
        VISUAL_EXPORT_FILE,
        media_type="application/zip",
        filename="visual-recognizer-yolo-dataset.zip",
        headers={"X-Exported-Images": str(summary["images"])},
    )


def load_labeled_examples() -> list[dict]:
    try:
        records = read_jsonl(RECORDS_FILE)
        annotations = latest_annotations(ANNOTATIONS_FILE)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    examples = [
        example
        for record in records
        for example in build_training_examples(record)
    ]
    merged = add_splits(apply_annotations(examples, annotations))
    return [example for example in merged if has_complete_labels(example)]


@app.get("/api/export/ocr-evaluation")
def export_ocr_evaluation() -> FileResponse:
    """Export original machine OCR text paired with reviewer-corrected text."""
    with WRITE_LOCK:
        try:
            records = read_jsonl(RECORDS_FILE)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    rows = []
    for record in records:
        record_id = record.get("record_id")
        for block in record.get("blocks") or []:
            prediction = block.get("ocr_text")
            reference = block.get("text")
            if (
                not isinstance(prediction, str)
                or not prediction.strip()
                or not isinstance(reference, str)
                or not reference.strip()
            ):
                continue
            rows.append({
                "example_id": f"{record_id}:{block.get('id', len(rows))}",
                "language": block.get("ocr_language") or "unspecified",
                "platform": record.get("platform", "unknown"),
                "reference": reference,
                "prediction": prediction,
            })

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temporary = OCR_EXPORT_FILE.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, OCR_EXPORT_FILE)
    return FileResponse(
        OCR_EXPORT_FILE,
        media_type="application/x-ndjson",
        filename="ocr-evaluation.jsonl",
    )


@app.get("/api/export/training")
def export_training_examples() -> FileResponse:
    temporary_path = TRAINING_EXPORT_FILE.with_suffix(".tmp")
    with WRITE_LOCK:
        examples = load_labeled_examples()
        with temporary_path.open("w", encoding="utf-8") as output:
            for example in examples:
                output.write(json.dumps(example, ensure_ascii=False) + "\n")
        os.replace(temporary_path, TRAINING_EXPORT_FILE)

    return FileResponse(
        TRAINING_EXPORT_FILE,
        media_type="application/x-ndjson",
        filename="visual-recognizer-training.jsonl",
    )


def export_decision_model(model: str) -> FileResponse:
    output_path = DATA_DIR / f"{model}_training_bundle.zip"
    temporary_path = output_path.with_suffix(".tmp")
    with WRITE_LOCK:
        examples = load_labeled_examples()
        try:
            export_decision_dataset(examples, model, temporary_path)
        except ValueError as exc:
            temporary_path.unlink(missing_ok=True)
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise
        os.replace(temporary_path, output_path)

    return FileResponse(
        output_path,
        media_type="application/zip",
        filename=f"visual-recognizer-{model}-training.zip",
    )




@app.get("/api/training/readiness")
def training_readiness() -> dict:
    with WRITE_LOCK:
        examples = load_labeled_examples()
    return summarize_training_readiness(examples)


@app.get("/api/export/laya")
def export_laya_dataset() -> FileResponse:
    return export_decision_model("laya")


@app.get("/api/export/kev")
def export_kev_dataset() -> FileResponse:
    return export_decision_model("kev")


def validate_record_payload(payload: RecordPayload) -> None:
    block_map = {block.id: block for block in payload.blocks}
    if len(block_map) != len(payload.blocks):
        raise HTTPException(status_code=422, detail="Text block IDs must be unique.")

    if payload.screenshot_id:
        try:
            screenshot_id = str(uuid.UUID(payload.screenshot_id))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid screenshot ID.") from exc
        if not (SCREENSHOT_DIR / f"{screenshot_id}.png").is_file():
            raise HTTPException(status_code=404, detail="The referenced screenshot was not found.")

    for block in payload.blocks:
        if block.parent_id is None:
            if block.role == "reply" and block.role_confirmed:
                raise HTTPException(status_code=422, detail=f"Confirmed reply {block.id} needs a parent comment.")
            continue

        parent = block_map.get(block.parent_id)
        if parent is None or parent.id == block.id:
            raise HTTPException(status_code=422, detail=f"Invalid parent for block {block.id}.")
        if block.role == "reply" and parent.role not in {"comment", "reply"}:
            raise HTTPException(status_code=422, detail=f"Reply {block.id} must point to a comment or reply.")


@app.get("/api/screenshots/{screenshot_id}")
def get_screenshot(screenshot_id: str) -> FileResponse:
    try:
        screenshot_id = str(uuid.UUID(screenshot_id))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid screenshot ID.") from exc
    path = SCREENSHOT_DIR / f"{screenshot_id}.png"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Screenshot not found.")
    return FileResponse(path, media_type="image/png")


@app.get("/api/records/{record_id}")
def get_record(record_id: str) -> dict:
    try:
        records = read_jsonl(RECORDS_FILE)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    for record in reversed(records):
        if record.get("record_id") == record_id:
            return record
    raise HTTPException(status_code=404, detail="Record not found.")


@app.post("/api/records")
def save_record(payload: RecordPayload) -> dict[str, str | bool]:
    validate_record_payload(payload)
    record = payload.model_dump()
    record["record_id"] = str(uuid.uuid4())
    record["created_at"] = datetime.now(timezone.utc).isoformat()

    with WRITE_LOCK:
        with RECORDS_FILE.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {"saved": True, "record_id": record["record_id"]}


@app.put("/api/records/{record_id}")
def update_record(record_id: str, payload: RecordPayload) -> dict[str, str | bool | int]:
    validate_record_payload(payload)
    with WRITE_LOCK:
        try:
            records = read_jsonl(RECORDS_FILE)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        existing = next(
            (record for record in records if record.get("record_id") == record_id),
            None,
        )
        if existing is None:
            raise HTTPException(status_code=404, detail="Record not found.")

        updated = payload.model_dump()
        updated["record_id"] = record_id
        updated["created_at"] = existing.get("created_at")

        old_examples = {
            example["example_id"]: example
            for example in build_training_examples(existing)
        }
        new_examples = {
            example["example_id"]: example
            for example in build_training_examples(updated)
        }
        stale_ids = [
            example_id
            for example_id, old_example in old_examples.items()
            if example_id not in new_examples
            or label_context_signature(old_example) != label_context_signature(new_examples[example_id])
        ]

        temporary_path = RECORDS_FILE.with_suffix(".tmp")
        with temporary_path.open("w", encoding="utf-8") as output:
            for record in records:
                output.write(
                    json.dumps(updated if record.get("record_id") == record_id else record, ensure_ascii=False)
                    + "\n"
                )
        os.replace(temporary_path, RECORDS_FILE)

        if stale_ids:
            invalidated_at = datetime.now(timezone.utc).isoformat()
            with ANNOTATIONS_FILE.open("a", encoding="utf-8") as output:
                for example_id in stale_ids:
                    output.write(json.dumps({
                        "example_id": example_id,
                        "labels": {},
                        "annotated_at": invalidated_at,
                        "invalidated_reason": "Comment or post context changed; re-review required.",
                    }, ensure_ascii=False) + "\n")

    return {
        "saved": True,
        "record_id": record_id,
        "invalidated_labels": len(stale_ids),
    }