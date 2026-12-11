from __future__ import annotations

import re
from typing import Any


HASHTAG_LINE = re.compile(r"^(?:#[\w.]+\s*)+$", re.UNICODE)
LIKE_COUNT = re.compile(
    r"^(?:[\d,.]+\s*[kmb]?\s+likes?|likes?\s*[:\-]?\s*[\d,.]+\s*[kmb]?|liked by\b.*)$",
    re.IGNORECASE,
)
REPLY_COUNT = re.compile(
    r"^(?:(?:view|see|hide)\s+(?:all\s+)?\d+\s+repl(?:y|ies)|\d+\s+repl(?:y|ies))$",
    re.IGNORECASE,
)
COMMENTS_HEADER = re.compile(r"^comments(?:\s*\(?\d+\)?)?$", re.IGNORECASE)
NON_COMMENT_UI = re.compile(
    r"^(?:reply|like|liked|share|send|follow|following|more|see translation|"
    r"view translation|add a comment|post|done|cancel|most relevant|for you|"
    r"top comments|load more comments|view hidden comments)$",
    re.IGNORECASE,
)
TIMESTAMP = re.compile(r"^(?:\d+\s*(?:s|sec|m|min|h|d|w)|\d+\s*(?:seconds?|minutes?|hours?|days?|weeks?))$",
                       re.IGNORECASE)


def suggest_roles(
    blocks: list[dict[str, Any]],
    image_width: int,
    image_height: int,
) -> list[dict[str, Any]]:
    """Suggest semantic roles using text patterns and comment-panel geometry.

    This is a conservative layout heuristic, not a learned UI detector. Ambiguous
    lines remain visible for human correction rather than being silently discarded.
    """
    results = []
    comments_header_y: int | None = None
    for block in blocks:
        text = str(block.get("text", "")).strip()
        bbox = block.get("bbox") or {}
        y = int(bbox.get("y", 0))
        if COMMENTS_HEADER.fullmatch(text):
            comments_header_y = y if comments_header_y is None else min(comments_header_y, y)

    comment_candidates: list[dict[str, Any]] = []
    if comments_header_y is not None:
        for block in blocks:
            bbox = block.get("bbox") or {}
            text = str(block.get("text", "")).strip()
            y = int(bbox.get("y", 0))
            if y <= comments_header_y or not text:
                continue
            if (
                HASHTAG_LINE.fullmatch(text)
                or LIKE_COUNT.fullmatch(text)
                or REPLY_COUNT.fullmatch(text)
                or NON_COMMENT_UI.fullmatch(text)
                or TIMESTAMP.fullmatch(text)
                or COMMENTS_HEADER.fullmatch(text)
            ):
                continue
            comment_candidates.append(block)

    comment_candidate_ids = {block.get("id") for block in comment_candidates}
    left_edges = [
        int((block.get("bbox") or {}).get("x", 0))
        for block in comment_candidates
    ]
    base_left = min(left_edges) if left_edges else 0
    reply_indent = max(24, round(image_width * 0.035))

    for block in blocks:
        item = dict(block)
        text = str(item.get("text", "")).strip()
        bbox = item.get("bbox") or {}
        y = int(bbox.get("y", 0))
        x = int(bbox.get("x", 0))
        role = "other"
        confidence = 0.0
        reason = "No reliable text/layout pattern; review manually."

        if not text:
            reason = "Empty OCR result."
        elif HASHTAG_LINE.fullmatch(text):
            role, confidence = "hashtag", 0.99
            reason = "Line contains only hashtag tokens."
        elif LIKE_COUNT.fullmatch(text):
            role, confidence = "like_count", 0.96
            reason = "Matches a visible likes/liked-by pattern."
        elif REPLY_COUNT.fullmatch(text):
            role, confidence = "reply_count", 0.96
            reason = "Matches a visible reply-count or view-replies pattern."
        elif comments_header_y is not None and y > comments_header_y:
            if NON_COMMENT_UI.fullmatch(text) or TIMESTAMP.fullmatch(text):
                reason = "Recognized as a comment-panel control or timestamp."
            elif x >= base_left + reply_indent:
                role, confidence = "reply", 0.66
                reason = "Indented text below a Comments heading; may be a reply."
            elif item.get("id") in comment_candidate_ids:
                role, confidence = "comment", 0.72
                reason = "Text below a Comments heading; may be a comment."
        elif comments_header_y is None:
            reason = "No Comments heading found; caption/comment boundary is ambiguous."

        item["suggested_role"] = role
        item["role_confidence"] = round(confidence, 2)
        item["classification_reason"] = reason
        results.append(item)

    return results
