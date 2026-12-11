from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.kev_runner import train_kev


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate and fine-tune Kev-0.8B locally from a Visual Recognizer dataset bundle."
    )
    parser.add_argument("--kev-repo", type=Path, required=True, help="Local clone of jaredpalmer/kev.")
    parser.add_argument("--data", type=Path, required=True, help="Extracted Kev export directory.")
    parser.add_argument("--output", type=Path, default=Path("runs/kev-visual-recognizer"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--no-checkpointing", action="store_true")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-0.8B-Base")
    parser.add_argument("--base-revision", default="dc7cdfe2")
    parser.add_argument("--init-from", default="jaredpalmer/kev-0.8b")
    parser.add_argument("--dry-run", action="store_true", help="Validate data and print the command without training.")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.accumulation < 1:
        parser.error("epochs, batch-size and accumulation must be positive.")
    if args.learning_rate <= 0:
        parser.error("learning-rate must be positive.")
    if args.precision == "bf16" and args.device != "cuda":
        parser.error("BF16 requires --device cuda. Use --precision fp32 for CPU/auto devices.")
    return args


def main() -> None:
    args = parse_args()
    report = train_kev(
        kev_repo=args.kev_repo,
        data_dir=args.data,
        output_dir=args.output,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        accumulation=args.accumulation,
        device=args.device,
        precision=args.precision,
        checkpointing=not args.no_checkpointing,
        base_model=args.base_model,
        base_revision=args.base_revision,
        init_from=args.init_from,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
