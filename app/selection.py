from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any

from app.splits import post_group_key


WORDS = re.compile(r"[a-zA-Z']+")
HINGLISH_WORDS = {
    "acha", "achha", "achay", "bhai", "bohat", "bahut", "bakwas", "hai",
    "hain", "kya", "kyun", "kyu", "mujhe", "nahi", "nai", "scene",
    "sahi", "yaar", "zabardast", "mast", "wala", "wali", "bilkul",
}
SARCASM_CUES = {
    "amazing", "brilliant", "fantastic", "great", "love", "perfect",
    "sure", "wow", "wonderful", "yeah",
}
NEGATIONS = {"don't", "isn't", "never", "no", "not", "nahi", "nai", "n't"}
OPINION_WORDS = {
    "amazing", "bad", "best", "boring", "good", "great", "hate", "love",
    "terrible", "worst", "wow",
}


def normalize_text(text: str) -> str:
    text = text.casefold()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def _has_emoji(text: str) -> bool:
    return any(unicodedata.category(char) in {"So", "Sk"} for char in text)


def rank_for_review(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prioritize examples likely to be informative for human review, not label them."""
    captions_by_comment: dict[str, dict[str, str]] = defaultdict(dict)
    for example in examples:
        key = normalize_text(example.get("comment", {}).get("text", ""))
        caption = example.get("post", {}).get("caption", "")
        caption_key = normalize_text(caption)
        if key and caption_key:
            captions_by_comment[key][caption_key] = caption

    ranked = []
    for example in examples:
        item = dict(example)
        comment = example.get("comment", {})
        text = str(comment.get("text", ""))
        normalized = normalize_text(text)
        words = set(word.lower() for word in WORDS.findall(text))
        reasons = []
        score = 0.0

        confidence = comment.get("ocr_confidence")
        if confidence is not None and confidence < 0.80:
            score += 0.20
            reasons.append("Low OCR confidence; verify the extracted wording.")

        if words & HINGLISH_WORDS:
            score += 0.18
            reasons.append("Contains Hinglish or Roman Urdu vocabulary.")

        emoji_count = sum(unicodedata.category(char) in {"So", "Sk"} for char in text)
        if emoji_count:
            score += 0.12
            reasons.append("Emoji may change or reverse the literal meaning.")

        if words & SARCASM_CUES and (_has_emoji(text) or "!" in text or "?" in text):
            score += 0.18
            reasons.append("Possible sarcastic or exaggerated wording; check post context.")

        if words & NEGATIONS and words & OPINION_WORDS:
            score += 0.15
            reasons.append("Negation combined with an opinion word can change sentiment.")

        if len(words) <= 3:
            score += 0.08
            reasons.append("Very short comment; meaning may depend on context.")

        conversation = example.get("conversation", {})
        if conversation.get("kind") == "reply" or conversation.get("parent_comment"):
            score += 0.08
            reasons.append("Reply meaning depends on its parent conversation.")

        variants = captions_by_comment.get(normalized, {})
        current_caption = example.get("post", {}).get("caption", "")
        current_key = normalize_text(current_caption)
        other_contexts = [
            caption for key, caption in variants.items()
            if key != current_key and caption
        ]
        if other_contexts:
            score += 0.25
            reasons.append("The same wording appears under different post contexts.")
            item["contrastive_contexts"] = other_contexts[:3]
        else:
            item["contrastive_contexts"] = []

        model_suggestions = example.get("model_suggestions") or {}
        predictions_by_field: dict[str, dict[str, str]] = defaultdict(dict)
        low_confidence = []
        for provider, model_result in model_suggestions.items():
            if not isinstance(model_result, dict):
                continue
            for field, prediction in (model_result.get("suggestions") or {}).items():
                if not isinstance(prediction, dict):
                    continue
                label = prediction.get("label")
                try:
                    probability = float(prediction.get("probability"))
                except (TypeError, ValueError):
                    continue
                if not isinstance(label, str) or not 0 <= probability <= 1:
                    continue
                predictions_by_field[field][provider] = label
                if probability < 0.65:
                    low_confidence.append({
                        "model": provider,
                        "field": field,
                        "label": label,
                        "probability": round(probability, 3),
                    })

        disagreements = [
            {
                "field": field,
                "predictions": dict(sorted(predictions.items())),
            }
            for field, predictions in sorted(predictions_by_field.items())
            if len(predictions) > 1 and len(set(predictions.values())) > 1
        ]
        if disagreements:
            score += min(0.35, 0.18 + 0.08 * (len(disagreements) - 1))
            reasons.append(
                "Laya and Kev disagree on " +
                ", ".join(item["field"] for item in disagreements) +
                "; human review can resolve the conflict."
            )
        if low_confidence:
            score += min(0.22, 0.10 + 0.04 * (len(low_confidence) - 1))
            reasons.append(
                "One or more model suggestions have confidence below 65%; verify the context and label."
            )

        item["model_review"] = {
            "disagreements": disagreements,
            "low_confidence": low_confidence,
        }
        item["review_priority"] = round(min(score, 1.0), 3)
        item["review_reasons"] = reasons or ["Routine example; retain it for label balance."]
        ranked.append(item)

    ranked.sort(key=lambda item: item["review_priority"], reverse=True)
    return ranked

def select_diverse_batch(
    ranked: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Select a high-priority batch while spreading first reviews across posts.

    Pass one selects at most one example per post. Pass two allows a second
    example per post, and the final fallback fills any remaining slots. Repeated
    identical comments within the same post are deferred until the fallback.
    """
    if limit <= 0 or not ranked:
        return []

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    post_counts: Counter[str] = Counter()
    texts_by_post: dict[str, set[str]] = defaultdict(set)

    def identity(example: dict[str, Any]) -> str:
        return str(example.get("example_id") or f"item-{id(example)}")

    def group(example: dict[str, Any]) -> str:
        return post_group_key(example)

    def text_key(example: dict[str, Any]) -> str:
        return normalize_text(str(example.get("comment", {}).get("text", "")))

    for max_per_post in (1, 2):
        for example in ranked:
            if len(selected) >= limit:
                return selected
            example_id = identity(example)
            if example_id in selected_ids:
                continue
            post_id = group(example)
            comment_key = text_key(example)
            if post_counts[post_id] >= max_per_post:
                continue
            if comment_key and comment_key in texts_by_post[post_id]:
                continue
            selected.append(example)
            selected_ids.add(example_id)
            post_counts[post_id] += 1
            if comment_key:
                texts_by_post[post_id].add(comment_key)

    for example in ranked:
        if len(selected) >= limit:
            break
        example_id = identity(example)
        if example_id not in selected_ids:
            selected.append(example)
            selected_ids.add(example_id)

    return selected
