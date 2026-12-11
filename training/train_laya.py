from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.laya_runner import train_laya


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate and fine-tune Laya from a Visual Recognizer dataset bundle."
    )
    parser.add_argument("--data", type=Path, required=True, help="Extracted Laya ZIP directory.")
    parser.add_argument("--output", type=Path, default=Path("runs/laya-checkpoint"))
    parser.add_argument("--base", default="multilingual")
    parser.add_argument("--eval-split", choices=["validation", "test"], default="validation")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be at least 1")
    return args


def main() -> None:
    args = parse_args()
    report = train_laya(
        data_dir=args.data,
        output_dir=args.output,
        base=args.base,
        eval_split=args.eval_split,
        epochs=args.epochs,
        device=args.device,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
