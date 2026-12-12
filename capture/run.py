"""CLI for explicit-target Reel screenshot capture, offline processing and import.

Examples:
  python -m capture.run capture --targets targets.txt --profile ./ig-profile
  python -m capture.run process --run runs/run_xxxxxxxxxx
  python -m capture.run import --run runs/run_xxxxxxxxxx --api http://127.0.0.1:8000
  python -m capture.run purge
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


def load_config(path: str) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Install optional dependencies with: python -m pip install -r requirements-capture.txt") from exc
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _read_targets(path: str) -> list[str]:
    from capture.hands import validate_instagram_url
    targets = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.lstrip().startswith("#")]
    return [validate_instagram_url(url) for url in targets]


def cmd_capture(args) -> None:
    from capture.brain import Brain
    from capture.eyes import Eyes
    from capture.hands import PlaywrightHands
    from capture.memory import Recorder, Store, new_run

    config = load_config(args.config)
    targets = _read_targets(args.targets)
    if args.resume:
        run_dir = Path(args.resume)
        run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        config = run_meta.get("config", config)
        run_id, salt = run_meta["run_id"], run_meta["salt"]
    else:
        run_id, run_dir, salt = new_run(args.run_root, config)
    hands = PlaywrightHands(args.profile)
    store = Store(run_dir / "store.db")
    recorder = Recorder(run_dir, run_id)
    eyes = Eyes(config)
    try:
        hands.goto(targets[0])
        input("Browser opened. Sign in manually if required and verify the target Reel, then press Enter to begin capture… ")
        brain = Brain(
            config, eyes, hands, recorder, store,
            confirm_comments=lambda _url: input(
                "Open the comments panel manually in the browser. Press Enter when the Comments heading is visible (Ctrl+C to stop)… "
            ) is not None,
        )
        result = brain.run(targets, auto_open_comments=args.auto_open_comments)
        (run_dir / "counters.json").write_text(json.dumps(brain.counters, indent=2), encoding="utf-8")
        print(f"Capture result: {result}\\nRun directory: {run_dir}")
    finally:
        # Preserve the frame manifest as a processable partial session on interruption.
        if recorder.session is not None:
            recorder.close_session("interrupted")
        store.close()
        hands.close()


def cmd_process(args) -> None:
    from capture.eyes import Eyes
    from capture.process import process_session, write_output, write_visual_records

    config = load_config(args.config)
    run_dir = Path(args.run)
    run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    eyes = Eyes(config)
    sessions = sorted(path for path in run_dir.iterdir() if path.is_dir() and
                      (path / "manifest.jsonl").exists() and (path / "session.json").exists())
    results = [process_session(path, eyes, config, run_meta["salt"]) for path in sessions]
    rows = write_output(results, run_dir, run_meta["salt"])
    records = write_visual_records(results, run_dir, config)
    report = {
        "sessions_processed": len(results), "comment_rows": len(rows), "visual_records": len(records),
        "frames_processed": sum(result["frames"] for result in results),
        "duplicates_removed": sum(result["duplicates_removed"] for result in results),
        "orphan_replies": sum(result["orphan_replies"] for result in results),
    }
    (run_dir / "process_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def cmd_import(args) -> None:
    run_dir = Path(args.run)
    source = run_dir / "visual_records.jsonl"
    if not source.is_file():
        raise FileNotFoundError("Run process first; visual_records.jsonl was not found.")
    receipt_path = run_dir / "imported-records.json"
    receipts = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else []
    imported_keys = set(receipts)
    imported = 0
    skipped = 0
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        payload = json.loads(line)
        import_key = __import__("hashlib").sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if import_key in imported_keys:
            skipped += 1
            continue
        request = urllib.request.Request(
            args.api.rstrip("/") + "/api/records",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not import record on line {line_number}: {exc}") from exc
        if not data.get("saved"):
            raise RuntimeError(f"API did not confirm saving line {line_number}.")
        imported += 1
        imported_keys.add(import_key)
        receipt_path.write_text(json.dumps(sorted(imported_keys), indent=2), encoding="utf-8")
    print(f"Imported {imported} record(s); skipped {skipped} already-imported record(s).")


def cmd_purge(args) -> None:
    from capture.memory import purge_old_frames
    config = load_config(args.config)
    removed = purge_old_frames(args.run_root, int(config["privacy"]["retention_days"]))
    print(f"Removed {removed} expired screenshot frame(s).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional screenshot-only Instagram Reel comment collector")
    parser.add_argument("--config", default="capture/config.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)
    capture = subparsers.add_parser("capture")
    capture.add_argument("--targets", required=True, help="Text file with explicit Reel URLs, one per line")
    capture.add_argument("--profile", default="./ig-profile", help="Dedicated persistent Chromium profile")
    capture.add_argument("--run-root", default="./runs")
    capture.add_argument("--resume", help="Existing run directory to resume; completed targets are skipped")
    capture.add_argument("--auto-open-comments", action="store_true", help="Use the calibrated layout.comment_button coordinate")
    capture.set_defaults(func=cmd_capture)
    process = subparsers.add_parser("process")
    process.add_argument("--run", required=True)
    process.set_defaults(func=cmd_process)
    import_parser = subparsers.add_parser("import")
    import_parser.add_argument("--run", required=True)
    import_parser.add_argument("--api", default="http://127.0.0.1:8000")
    import_parser.set_defaults(func=cmd_import)
    purge = subparsers.add_parser("purge")
    purge.add_argument("--run-root", default="./runs")
    purge.set_defaults(func=cmd_purge)
    args = parser.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("Stopped by user. Existing frame manifests remain on disk.", file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
