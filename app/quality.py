from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from app.labeling import has_complete_labels
from app.selection import HINGLISH_WORDS, normalize_text


WORD = re.compile(r"[a-zA-Z']+")


def summarize_quality(examples: list[dict[str, Any]]) -> dict[str, Any]:
    sentiment = Counter()
    intent = Counter()
    sarcasm = Counter()
    platforms = Counter()
    comment_kinds = Counter()
    comment_texts = Counter()
    splits = Counter()
    post_groups = defaultdict(set)
    contexts_by_text: dict[str, set[str]] = defaultdict(set)
    low_ocr = 0
    roman_urdu = 0
    contextual = 0

    for example in examples:
        comment = example.get("comment", {})
        conversation = example.get("conversation", {})
        source = example.get("source", {})
        text = str(comment.get("text", ""))
        normalized = normalize_text(text)
        if normalized:
            comment_texts[normalized] += 1
            caption = normalize_text(example.get("post", {}).get("caption", ""))
            if caption:
                contexts_by_text[normalized].add(caption)

        platforms[source.get("platform", "unknown")] += 1
        comment_kinds[conversation.get("kind", "unknown")] += 1
        splits[example.get("split", "unassigned")] += 1
        if example.get("post_group_id"):
            post_groups[example["post_group_id"]].add(example.get("split", "unassigned"))

        confidence = comment.get("ocr_confidence")
        if confidence is not None and confidence < 0.80:
            low_ocr += 1

        words = {word.lower() for word in WORD.findall(text)}
        if words & HINGLISH_WORDS:
            roman_urdu += 1
        if conversation.get("kind") == "reply" or conversation.get("parent_comment"):
            contextual += 1

        labels = example.get("labels", {})
        if has_complete_labels(example):
            sentiment[labels["sentiment"]] += 1
            intent[labels["intent"]] += 1
            sarcasm[labels["sarcasm"]] += 1

    total = len(examples)
    labeled = sum(sentiment.values())
    duplicate_groups = sum(1 for count in comment_texts.values() if count > 1)
    duplicate_excess = sum(count - 1 for count in comment_texts.values() if count > 1)
    contrastive_groups = sum(1 for contexts in contexts_by_text.values() if len(contexts) > 1)

    return {
        "total_examples": total,
        "labeled_examples": labeled,
        "pending_examples": total - labeled,
        "label_coverage": round(labeled / total, 4) if total else 0,
        "sentiment": dict(sentiment),
        "intent": dict(intent),
        "sarcasm": dict(sarcasm),
        "platforms": dict(platforms),
        "comment_kinds": dict(comment_kinds),
        "splits": dict(splits),
        "post_groups_crossing_splits": sum(1 for group_splits in post_groups.values() if len(group_splits) > 1),
        "signals": {
            "low_ocr_confidence": low_ocr,
            "hinglish_or_roman_urdu_markers": roman_urdu,
            "replies_with_context": contextual,
            "exact_text_duplicate_groups": duplicate_groups,
            "duplicate_examples_beyond_first": duplicate_excess,
            "same_text_different_post_context_groups": contrastive_groups,
        },
    }
