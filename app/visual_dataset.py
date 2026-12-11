from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any
import uuid
import zipfile

from PIL import Image

from app.splits import assign_split


CLASS_NAMES = (
    "post_caption",
    "hashtag",
    "comment",
    "reply",
    "like_count",
    "reply_count",
)
CLASS_IDS = {name: index for index, name in enumerate(CLASS_NAMES)}


def yolo_label_rows(record: dict[str, Any], image_width: int, image_height: int) -> list[str]:
    """Convert only human-confirmed semantic regions into normalized YOLO labels."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")

    rows = []
    for block in record.get("blocks") or []:
        role = block.get("role")
        if not block.get("role_confirmed") or role not in CLASS_IDS:
            continue

        bbox = block.get("bbox") or {}
        try:
            x = float(bbox["x"])
            y = float(bbox["y"])
            width = float(bbox["width"])
            height = float(bbox["height"])
        except (KeyError, TypeError, ValueError):
            continue

        left = min(max(x, 0.0), float(image_width))
        top = min(max(y, 0.0), float(image_height))
        right = min(max(x + width, 0.0), float(image_width))
        bottom = min(max(y + height, 0.0), float(image_height))
        box_width = right - left
        box_height = bottom - top
        if box_width <= 0 or box_height <= 0:
            continue

        center_x = (left + right) / 2 / image_width
        center_y = (top + bottom) / 2 / image_height
        normalized_width = box_width / image_width
        normalized_height = box_height / image_height
        rows.append(
            f"{CLASS_IDS[role]} {center_x:.6f} {center_y:.6f} "
            f"{normalized_width:.6f} {normalized_height:.6f}"
        )

    return rows



def summarize_visual_coverage(
    records: list[dict[str, Any]],
    screenshot_dir: Path,
) -> dict[str, Any]:
    """Count only valid screenshot/box pairs that will appear in the YOLO export."""
    class_counts = Counter()
    split_images = Counter()
    seen_screenshots = set()
    exported_images = 0
    unconfirmed_regions = 0

    for record in records:
        for block in record.get("blocks") or []:
            if block.get("role") in CLASS_IDS and not block.get("role_confirmed"):
                unconfirmed_regions += 1

        raw_id = record.get("screenshot_id")
        if not raw_id:
            continue
        try:
            screenshot_id = str(uuid.UUID(str(raw_id)))
        except ValueError:
            continue
        if screenshot_id in seen_screenshots:
            continue

        screenshot_path = screenshot_dir / f"{screenshot_id}.png"
        if not screenshot_path.is_file():
            continue
        try:
            with Image.open(screenshot_path) as image:
                width, height = image.size
        except (OSError, ValueError):
            continue

        rows = yolo_label_rows(record, width, height)
        if not rows:
            continue

        split_example = {
            "source": {
                "platform": record.get("platform", "unknown"),
                "source_url": record.get("source_url"),
                "screenshot_id": screenshot_id,
                "record_id": record.get("record_id"),
            },
            "post": {
                "caption": record.get("post_caption", ""),
                "hashtags": record.get("hashtags", []),
            },
        }
        split_images[assign_split(split_example)] += 1
        for row in rows:
            class_counts[CLASS_NAMES[int(row.split(" ", 1)[0])]] += 1
        exported_images += 1
        seen_screenshots.add(screenshot_id)

    return {
        "images_with_confirmed_regions": exported_images,
        "confirmed_boxes": sum(class_counts.values()),
        "classes": {name: class_counts[name] for name in CLASS_NAMES},
        "classes_covered": sum(class_counts[name] > 0 for name in CLASS_NAMES),
        "missing_classes": [name for name in CLASS_NAMES if class_counts[name] == 0],
        "images_by_split": {
            name: split_images[name] for name in ("train", "validation", "test")
        },
        "unconfirmed_regions": unconfirmed_regions,
    }


def export_yolo_dataset(
    records: list[dict[str, Any]],
    screenshot_dir: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Write a YOLO-format zip, keeping all screenshots of a post in one split."""
    split_images = Counter()
    class_counts = Counter()
    seen_screenshots = set()
    exported_images = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for record in records:
            raw_id = record.get("screenshot_id")
            if not raw_id:
                continue
            try:
                screenshot_id = str(uuid.UUID(str(raw_id)))
            except ValueError:
                continue
            if screenshot_id in seen_screenshots:
                continue

            screenshot_path = screenshot_dir / f"{screenshot_id}.png"
            if not screenshot_path.is_file():
                continue

            try:
                with Image.open(screenshot_path) as image:
                    width, height = image.size
            except (OSError, ValueError):
                continue

            rows = yolo_label_rows(record, width, height)
            if not rows:
                continue

            split_example = {
                "source": {
                    "platform": record.get("platform", "unknown"),
                    "source_url": record.get("source_url"),
                    "screenshot_id": screenshot_id,
                    "record_id": record.get("record_id"),
                },
                "post": {
                    "caption": record.get("post_caption", ""),
                    "hashtags": record.get("hashtags", []),
                },
            }
            split = assign_split(split_example)
            image_name = f"{screenshot_id}.png"
            archive.write(screenshot_path, f"images/{split}/{image_name}")
            archive.writestr(
                f"labels/{split}/{screenshot_id}.txt",
                "\n".join(rows) + "\n",
            )
            for row in rows:
                class_id = int(row.split(" ", 1)[0])
                class_counts[CLASS_NAMES[class_id]] += 1
            split_images[split] += 1
            exported_images += 1
            seen_screenshots.add(screenshot_id)

        if not exported_images:
            raise ValueError("No screenshots contain confirmed visual regions.")

        names = "\n".join(f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES))
        yaml_text = (
            "path: .\n"
            "train: images/train\n"
            "val: images/validation\n"
            "test: images/test\n"
            f"nc: {len(CLASS_NAMES)}\n"
            "names:\n"
            f"{names}\n"
        )
        archive.writestr("dataset.yaml", yaml_text)
        archive.writestr("classes.txt", "\n".join(CLASS_NAMES) + "\n")

    return {
        "images": exported_images,
        "splits": dict(split_images),
        "classes": dict(class_counts),
    }
