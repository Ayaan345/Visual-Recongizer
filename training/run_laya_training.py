from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any


PARTITIONS = ("train", "validation", "test")
QUESTION_IDS = {"sentiment", "intent", "sarcasm"}
MAX_BUNDLE_BYTES = 512 * 1024 * 1024


class BundleError(ValueError):
    """Raised when a model-training bundle is incomplete or inconsistent."""


def validate_laya_bundle(bundle_path: Path) -> dict[str, Any]:
    """Validate the Laya ZIP without extracting arbitrary archive paths."""
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Dataset bundle not found: {bundle_path}")
    if not zipfile.is_zipfile(bundle_path):
        raise BundleError("The supplied file is not a valid ZIP bundle.")

    required = {"manifest.json", *(f"{name}.jsonl" for name in PARTITIONS)}
    try:
        with zipfile.ZipFile(bundle_path) as archive:
            archive_infos = archive.infolist()
            infos = {info.filename: info for info in archive_infos}
            if len(infos) != len(archive_infos):
                raise BundleError("Bundle contains duplicate archive member names.")
            missing = sorted(required - set(infos))
            if missing:
                raise BundleError("Bundle is missing: " + ", ".join(missing))

            total_bytes = sum(info.file_size for info in infos.values())
            if total_bytes > MAX_BUNDLE_BYTES:
                raise BundleError("Uncompressed bundle exceeds the 512 MB safety limit.")
            if archive.testzip() is not None:
                raise BundleError("Bundle contains a corrupt ZIP member.")

            manifest = json.loads(archive.read("manifest.json"))
            if not isinstance(manifest, dict) or manifest.get("model") != "laya":
                raise BundleError("Expected a Laya dataset bundle.")
            if not isinstance(manifest.get("partitions"), dict):
                raise BundleError("Manifest is missing partition counts.")

            seen_ids: set[str] = set()
            group_splits: dict[str, str] = {}
            counts: Counter[str] = Counter()
            question_schema: str | None = None
            max_state_chars = int(manifest.get("max_state_chars", 1300))

            for split in PARTITIONS:
                raw = archive.read(f"{split}.jsonl")
                if not raw:
                    raise BundleError(f"{split}.jsonl is empty.")
                for line_number, line in enumerate(raw.splitlines(), start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise BundleError(f"{split}.jsonl:{line_number}: invalid JSON.") from exc
                    if not isinstance(row, dict):
                        raise BundleError(f"{split}.jsonl:{line_number}: each line must be a JSON object.")

                    state = row.get("state")
                    questions = row.get("questions")
                    expected = row.get("expected")
                    metadata = row.get("_meta") or {}
                    if not isinstance(metadata, dict):
                        raise BundleError(f"{split}.jsonl:{line_number}: _meta must be an object.")
                    if not isinstance(state, str) or not state.strip():
                        raise BundleError(f"{split}.jsonl:{line_number}: state is empty.")
                    if len(state) > max_state_chars:
                        raise BundleError(f"{split}.jsonl:{line_number}: state exceeds the manifest limit.")
                    if not isinstance(questions, dict) or set(questions) != QUESTION_IDS:
                        raise BundleError(f"{split}.jsonl:{line_number}: question IDs do not match the classifier schema.")
                    if not isinstance(expected, dict) or set(expected) != QUESTION_IDS:
                        raise BundleError(f"{split}.jsonl:{line_number}: expected labels are incomplete.")

                    for question_id, question in questions.items():
                        if not isinstance(question, dict):
                            raise BundleError(f"{split}.jsonl:{line_number}: invalid {question_id} definition.")
                        criteria = question.get("criteria") or {}
                        if question.get("type") != "choice" or not isinstance(criteria, dict):
                            raise BundleError(f"{split}.jsonl:{line_number}: {question_id} must be a choice question.")
                        if not isinstance(expected[question_id], str) or expected[question_id] not in criteria:
                            raise BundleError(f"{split}.jsonl:{line_number}: invalid {question_id} label.")

                    if question_schema is None:
                        question_schema = json.dumps(questions, sort_keys=True, ensure_ascii=False)
                    elif json.dumps(questions, sort_keys=True, ensure_ascii=False) != question_schema:
                        raise BundleError("Question definitions differ between examples.")

                    example_id = str(metadata.get("example_id") or "")
                    group_id = str(metadata.get("post_group_id") or "")
                    if not example_id or not group_id:
                        raise BundleError(f"{split}.jsonl:{line_number}: missing example or post group ID.")
                    if example_id in seen_ids:
                        raise BundleError(f"Duplicate example ID: {example_id}")
                    seen_ids.add(example_id)

                    if metadata.get("split") != split:
                        raise BundleError(
                            f"{split}.jsonl:{line_number}: metadata split does not match its partition."
                        )
                    previous = group_splits.setdefault(group_id, split)
                    if previous != split:
                        raise BundleError(f"Post group {group_id} appears in both {previous} and {split}.")

                    counts[split] += 1

            for split in PARTITIONS:
                expected_count = int(manifest["partitions"].get(split, -1))
                if counts[split] != expected_count:
                    raise BundleError(
                        f"Manifest says {expected_count} {split} examples, found {counts[split]}."
                    )
                if counts[split] == 0:
                    raise BundleError(f"{split} partition is empty; collect more distinct posts.")

            if sum(counts.values()) != int(manifest.get("examples", -1)):
                raise BundleError("Manifest total does not match the number of JSONL examples.")

            return {
                "manifest": manifest,
                "counts": dict(counts),
                "rows": {
                    split: archive.read(f"{split}.jsonl")
                    for split in PARTITIONS
                },
            }
    except (OSError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        raise BundleError(f"Could not read Laya bundle: {exc}") from exc


def build_commands(
    data_dir: Path,
    checkpoint_dir: Path,
    base: str,
    device: str,
    epochs: int,
    micro_batch: int,
    grad_accum: int,
) -> tuple[list[str], list[str]]:
    """Build the documented Laya training and untouched-test evaluation commands."""
    train = [
        sys.executable, "-m", "laya.train_cli",
        "--data", str(data_dir / "train.jsonl"),
        "--eval-data", str(data_dir / "validation.jsonl"),
        "--base", base,
        "--out", str(checkpoint_dir),
        "--device", device,
        "--epochs", str(epochs),
        "--micro-batch", str(micro_batch),
        "--grad-accum", str(grad_accum),
    ]
    evaluate = [
        sys.executable, "-m", "laya.evals_cli", "run",
        str(data_dir / "test.jsonl"),
        "--model", str(checkpoint_dir),
        "--json", str(checkpoint_dir.parent / "test_report.json"),
        "--markdown", str(checkpoint_dir.parent / "test_report.md"),
    ]
    return train, evaluate


def run(args: argparse.Namespace) -> int:
    bundle = validate_laya_bundle(args.bundle)
    run_dir = args.out.expanduser().resolve()
    data_dir = run_dir / "dataset"
    checkpoint_dir = run_dir / "checkpoint"

    if checkpoint_dir.exists() and (
        not checkpoint_dir.is_dir() or any(checkpoint_dir.iterdir())
    ):
        raise BundleError(
            f"Checkpoint directory is not empty: {checkpoint_dir}. Choose a new --out directory."
        )

    data_dir.mkdir(parents=True, exist_ok=True)
    for split, raw in bundle["rows"].items():
        (data_dir / f"{split}.jsonl").write_bytes(raw)
    (data_dir / "manifest.json").write_text(
        json.dumps(bundle["manifest"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    train_command, evaluate_command = build_commands(
        data_dir=data_dir,
        checkpoint_dir=checkpoint_dir,
        base=args.base,
        device=args.device,
        epochs=args.epochs,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
    )

    print("Laya dataset preflight passed.")
    print("Examples:", json.dumps(bundle["counts"], sort_keys=True))
    print("Run folder:", run_dir)
    print("Training command:", " ".join(train_command))
    print("Test command:", " ".join(evaluate_command))

    if args.dry_run:
        print("Dry run only; no model weights were downloaded and no training was started.")
        return 0

    try:
        import laya  # noqa: F401
    except ImportError as exc:
        raise BundleError(
            "Laya is not installed in this Python environment. Run: "
            "python -m pip install laya"
        ) from exc

    checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(train_command, check=True)
    subprocess.run(evaluate_command, check=True)
    print("Training and held-out test evaluation finished.")
    print("Checkpoint:", checkpoint_dir)
    print("Test report:", checkpoint_dir.parent / "test_report.json")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and fine-tune Laya from a Visual Recognizer dataset ZIP."
    )
    parser.add_argument("--bundle", type=Path, required=True, help="Laya ZIP exported by Visual Recognizer.")
    parser.add_argument("--out", type=Path, default=Path("runs/laya-social-comments"))
    parser.add_argument("--base", default="multilingual", help="Laya base checkpoint (default: multilingual).")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="Validate and print commands without training.")
    args = parser.parse_args()
    if args.epochs < 1 or args.micro_batch < 1 or args.grad_accum < 1:
        parser.error("epochs, micro-batch, and grad-accum must be positive.")
    return args


if __name__ == "__main__":
    try:
        raise SystemExit(run(parse_args()))
    except (BundleError, FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
