# Targeted Reel comment capture (optional)

This is an **opt-in, screenshot-only** capture pipeline for explicitly supplied Instagram Reel URLs. It operates the visible browser with mouse, keyboard and screenshots; it does not inspect page DOM, call Instagram APIs, read cookies, or collect passwords. Sign in manually in a dedicated browser profile. The default workflow asks you to open the comments panel manually, then verifies the visible “Comments” heading using local OCR and scrolls only inside the detected comment panel.

## Install

From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-capture.txt
python -m playwright install chromium
```

Tesseract OCR must also be installed and available on PATH, with language packs matching `VISUAL_RECOGNIZER_TESSERACT_LANG` (English by default).

## Prepare targets

Create a local `targets.txt` containing one individual Reel URL per line. Lines beginning with `#` are ignored. The tool rejects non-Instagram hosts and non-Reel URLs. Do not add account passwords or private session data to this file.

## Capture

```powershell
python -m capture.run capture --targets targets.txt --profile .\\ig-profile
```

A visible Chromium window opens. Sign in manually if required, verify that the first target is the intended Reel, and press Enter in the terminal. For each target, the default behavior asks you to open the comments panel manually. Once OCR verifies the Comments heading, the collector captures the visible comments, scrolls the comments panel in small steps, and stops at the configured caps, end marker, unknown layout, login wall, challenge, or `STOP` file.

The optional `--auto-open-comments` flag uses the normalized `layout.comment_button` coordinate in `capture/config.yaml`. This coordinate is only a starting point; calibrate it on your own viewport and test it on the fake harness before enabling it. The default is manual opening because Instagram UI layouts vary.

To stop immediately, create a file named `STOP` in the repository root. Remove it before a new run. Completed Reel IDs and checkpoints are stored in a local SQLite database. Use `--resume <run-directory>` with the same targets file to skip completed Reels after interruption.

## Process and import

```powershell
python -m capture.run process --run .\\runs\\run_XXXXXXXXXX
python -m capture.run import --run .\\runs\\run_XXXXXXXXXX --api http://127.0.0.1:8000
```

The import command posts each unconfirmed record to the existing local Visual Recognizer API. Start the FastAPI app first. Records enter the existing Saved dataset and annotation queue, but labels still require human review. These captures do not create screenshot IDs in `data/screenshots`; therefore they are **text/comment records**, not automatically eligible images for the existing YOLO export. Keep raw capture frames local and short-lived.

## Data and privacy

Raw frames, profile data, SQLite state, and processed exports live under local ignored paths (`runs/`, `ig-profile/`, and `targets.txt`). Handles are stored as salted hashes in processed output. Screenshots can still contain visible personal information, so raw frames are retained only for the configured number of days; run `python -m capture.run purge` periodically. Review legal/platform requirements and obtain appropriate authorization before collecting content. This tool includes no rate-limit bypass, CAPTCHA handling, login automation, or block evasion. It stops when it detects a login wall or action-block message.

## Limits

OCR is imperfect and Instagram UI changes frequently. The offline tests validate state parsing, persistence, merging and record schema, not live Instagram reliability. Review all imported records. Reply expansion is disabled by default; enable it only after validating the panel layout and checking the resulting thread links. If the screen cannot be recognized with confidence, capture stops rather than guessing.
