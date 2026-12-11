# Visual Recognizer

A small, local-first screenshot extraction workbench. Upload a screenshot you are authorized to process, run OCR, correct the detected text, assign semantic roles, connect replies to parent comments, and save a normalized JSONL record.

## Current scope

- Upload PNG, JPEG, or WebP screenshots (10 MB maximum), or capture one still frame through the browser's explicit screen/window sharing permission dialog.
- Enhance small UI text locally before OCR (grayscale, contrast, sharpening and bounded resizing), while mapping boxes back to original screenshot coordinates.
- Extract text lines with OCR and preserve their screen coordinates and confidence.
- Draw color-coded bounding boxes over detected regions and link each box to its editable text block.
- Suggest hashtags, like counts, and reply counts from text patterns.
- When a visible Comments heading is present, suggest comment/reply roles using vertical position and indentation.
- Manually correct OCR text and explicitly confirm each visual region before treating it as training data.
- Link replies and engagement counts to a parent comment.
- Process up to 20 supplied screenshots in one batch and review them one by one.
- Browse the latest saved records, reopen their screenshots, correct extracted fields, and update the same record without duplication.
- Download the full JSONL dataset.
- Convert reviewed records into one context-rich model-training example per comment/reply, keeping post text and parent-thread context.
- Review each example in an in-app annotation queue with sentiment, intent, and sarcasm labels.
- Optionally prefill those labels with a configured local Laya checkpoint; every prediction remains an editable suggestion and must be reviewed and saved by a human. The original model probabilities are stored separately from human labels so reviewer agreement can be measured.
- Prioritize difficult examples using transparent review signals (Hinglish/Roman Urdu, emoji, negation, reply context, OCR confidence, and same wording under different posts); this score prioritizes review and is not a predicted label.
- Inspect dataset quality metrics, class balance, OCR quality, reply context, duplicates, repeated wording, and visual-detector class coverage before spending GPU time.
- Export only fully labeled comment examples for classifier training; annotation changes are append-only and the latest review wins.
- Export model-ready Laya and Kev JSONL bundles using each model's documented schema, while preserving the app's post-level train/evaluation split.
- Export explicitly confirmed bounding boxes and screenshots as a YOLO dataset for a future visual region detector.
- Add deterministic post-level 80/10/10 train/validation/test splits so comments from one post cannot be split across folds.
- Save screenshots locally and append structured records to `data/records.jsonl`.
- Export-ready records can be used as input to a later labeling/training pipeline.

This version is deliberately screenshot-driven. Screen capture is user-initiated and captures one still frame only; you navigate and scroll manually. The app does not log in to social platforms, scroll feeds, or automate collection from Instagram. Use screenshots and data you have permission to process, and follow the relevant platform terms and privacy requirements.

## Requirements

- Python 3.10+
- Tesseract OCR installed on your computer
- Windows, macOS, or Linux

### Install Tesseract on Windows

Install the Tesseract OCR engine, then make sure `tesseract.exe` is on your `PATH`. A common install location is:

```text
C:\\Program Files\\Tesseract-OCR
```

Open a new terminal and verify:

```powershell
tesseract --version
```

## Run locally

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000.

If PowerShell blocks activation, run the venv interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```


## Chrome capture extension

The optional Manifest V3 extension sends a **single screenshot of the visible tab** to your local app after you click its toolbar button. It creates an unreviewed draft; role suggestions are not accepted automatically.

1. Start the app using the commands above.
2. Open `chrome://extensions` and enable **Developer mode**.
3. Choose **Load unpacked** and select this repository's `extension/` directory.
4. Pin **Visual Recognizer Capture** to the Chrome toolbar.
5. Manually navigate and scroll to content you are authorized to process, choose the platform in the extension, then click **Capture visible tab**.
6. Open the local app, click the saved draft, and correct the caption, text roles, parent comments, and replies.

The extension captures only the visible tab viewport, not the full scrollable page. It does not scroll, click page controls, record video, or collect in the background. See [extension/README.md](extension/README.md) for permissions and details.

## Data format

Each reviewed screenshot produces one line in `data/records.jsonl`. A record contains source metadata, the post caption, extracted text blocks, OCR confidence, coordinates, and parent-child links. Screenshots are saved under `data/screenshots/`. The training export produces one example per block classified as a comment or reply; each example preserves the post caption, hashtags, parent comment, ancestor thread, and visible engagement counts. A comment or reply enters the classifier dataset only after its visual role is confirmed and all three text labels are reviewed. Visual detector exports include only regions with the explicit region-confirmation checkbox set. The export adds a deterministic `split` and `post_group_id`; the app groups by normalized source URL, falling back to normalized caption/hashtags and then screenshot or record identity. Use source URLs whenever possible. Small datasets may not populate all three folds.

The local `data/` directory is ignored by Git. Do not commit screenshots, account identifiers, or private conversation data. Like/reply counts are parsed only when a clear number is visible; ambiguous values remain null.

## API

- `GET /` — extraction workbench
- `GET /api/health` — health check
- `GET /api/stats` — local record and screenshot counts
- `GET /api/records?limit=30` — latest saved records (limit 1–100)
- `GET /api/records/{record_id}` — load one saved record for correction
- `PUT /api/records/{record_id}` — update a reviewed record; changed comment context invalidates old labels
- `GET /api/screenshots/{screenshot_id}` — retrieve the associated local screenshot
- `GET /api/export` — download all saved screenshot records as JSONL
- `GET /api/labeling/queue?limit=20` — get the next unlabelled examples, ordered by review priority
- `POST /api/labels` — save sentiment, intent, and sarcasm labels, optionally with the exact local-model suggestion/probabilities used during review
- `GET /api/laya/status` — report whether an optional local Laya checkpoint is configured
- `POST /api/labels/suggest` — get local Laya label suggestions for one pending comment example (never saves annotations)
- `GET /api/dataset/quality` — inspect text-label balance, data quality, visual class coverage, and post-level split distribution
- `GET /api/training/readiness` — check labeled train/validation/test partitions, missing label classes, duplicate IDs, and post-level split leakage before model training
- `POST /api/detect` — run the configured optional visual detector over a saved screenshot and return unconfirmed OCR role suggestions
- `GET /api/export/training` — download fully labeled, role-confirmed comment-level examples as JSONL
- `GET /api/export/laya` — download Laya JSONL partitions using expected labels
- `GET /api/export/kev` — download Kev JSONL partitions using question-level label values
- `GET /api/export/visual` — download the confirmed screenshot-region dataset in YOLO format (ZIP)
- `POST /api/extract` — one multipart image upload and OCR
- `POST /api/extract/batch` — up to 20 multipart screenshots under the `files` field
- `POST /api/records` — validate and save a reviewed record

Interactive API documentation is available at http://127.0.0.1:8000/docs.


## Optional local Laya label suggestions

The labeling queue can use a fine-tuned Laya checkpoint to prefill sentiment, intent, and sarcasm. This is optional and does not add Laya or PyTorch to the normal app dependencies.

1. Install Laya in the same Python environment as the app:

   ```powershell
   python -m pip install laya
   ```

2. Point the app at a **local checkpoint directory** created by Laya fine-tuning. It must contain the checkpoint files and `questions.json`:

   ```powershell
   $env:VISUAL_RECOGNIZER_LAYA_CHECKPOINT = "C:\\models\\laya-social-comments"
   $env:VISUAL_RECOGNIZER_LAYA_DEVICE = "cpu"
   python -m uvicorn app.main:app --reload
   ```

   Use `cuda` instead of `cpu` only if your installed PyTorch build supports CUDA. The app never downloads a checkpoint from the Hugging Face Hub; it loads the local directory you configured.

3. Open the labeling queue, choose **Suggest labels with local Laya**, inspect the three suggestions and their probabilities against the post/thread context, correct them, then click **Save reviewed labels & load next**.

The local checkpoint is loaded lazily on the first suggestion and cached for the running app process. Predictions do not change annotations or enter training data until a human saves the reviewed labels. The optional API is `GET /api/laya/status` and `POST /api/labels/suggest`. When saved, human labels live under `labels` and the separate `model_suggestion` field preserves the original suggestion and probabilities. The Dataset quality panel reports per-task and confidence-band reviewer agreement. This measures agreement with the human label, not independent ground-truth accuracy or a calibration guarantee.

`VISUAL_RECOGNIZER_LAYA_CHECKPOINT` is the only required setting. `VISUAL_RECOGNIZER_LAYA_DEVICE` defaults to Laya's `auto` selection. CPU inference can be very slow on older processors; use a supported GPU when available.

## Train the visual detector (optional)

The app stays lightweight and does not install PyTorch. To train the six-class screenshot region detector from confirmed regions, export **Visual detector ZIP** from the quality panel and follow [training/README.md](training/README.md) for Kaggle free-GPU or local-GPU instructions.

The trainer saves checkpoints and precision/recall/F1 metrics. After training, `training/predict_visual_detector.py` runs inference on a new screenshot and writes an annotated PNG plus JSON. You can also set `VISUAL_RECOGNIZER_DETECTOR_WEIGHTS` before launching FastAPI to enable the in-app **Suggest regions with trained detector** button. These model suggestions remain unconfirmed until a human reviews them. The actual GPU training run is intentionally separate from CI; collect enough distinct posts and check that train, validation, and test splits are populated before training.

## Export decision-model datasets

The Saved dataset panel includes Laya dataset and Kev dataset exports. Each ZIP contains model-ready JSONL partitions, a manifest with per-label counts, the shared question definitions, and a short format note.

- **Laya:** each record has state, typed questions, and a separate expected object. Files are train.jsonl, validation.jsonl, and test.jsonl.
- **Kev:** each record has state and typed questions; the correct answer is in each question's label. Files are train.jsonl, calibration.jsonl, and development.jsonl.

Both formats preserve the same three tasks: sentiment, intent, and sarcasm. Sarcasm has three choices (yes, no, and uncertain), so ambiguous examples are not forced into a binary answer. The state includes the post caption, hashtags, available parent/thread context, and current comment, with a 1,300-character limit. Usernames, like counts, and reply counts are not model inputs by default.

All examples from the same post stay together in one partition. The existing deterministic 80/10/10 split is reused; small datasets can leave a partition empty. Check manifest.json before training.

### Training cost

For a zero-budget first run, start with **Laya** on a free Kaggle GPU session when available. The exported Laya JSONL follows the official [Laya fine-tuning guide](https://github.com/NandhaKishorM/laya/blob/main/docs/finetune.md); after installing Laya, the basic command is:

    laya-train --data train.jsonl --base multilingual --out ./laya-checkpoint

Use the bundled validation and test partitions for separate evaluation. Free Kaggle GPU quotas and availability can change, so this is not guaranteed uninterrupted compute.

For a preflight and repeatable run, use the included launcher:

    python -m training.train_laya --data ./laya-data --output ./runs/laya-checkpoint --base multilingual --eval-split validation --dry-run

Remove --dry-run to start fine-tuning. The launcher validates the model schema and keeps test.jsonl untouched by default. Full Kaggle setup and final-test guidance: [training/decision_models.md](training/decision_models.md).


The **Kev** export is also trainable locally: the official repository exposes `kev.train`. Clone `jaredpalmer/kev`, run `uv sync`, then use `python -m training.train_kev --kev-repo ./kev --data ./kev-data --output ./runs/kev-comments --device cuda --precision fp32 --dry-run`; remove `--dry-run` to fine-tune. The launcher trains only on `train.jsonl`, automatically benchmarks the held-out calibration and development partitions, and writes a run manifest with dataset hashes and settings. Modal is optional, not required. See [training/decision_models.md](training/decision_models.md) for Kaggle setup and BF16 hardware caveats.

## Checks

```powershell
python -m unittest discover -s tests -v
```

## Current limitations

OCR and role suggestions are not a learned UI understanding model. Hashtag and count suggestions use text patterns; comment/reply suggestions depend on a visible Comments heading and horizontal indentation. This is intentionally conservative: without a Comments heading, ambiguous text remains `other`. A reply suggestion is not a verified parent-child relationship, so the reviewer must link replies manually. Layouts with multiple columns, overlapping text, stylized fonts, or small text may need correction. The coordinates refer to the screenshot dimensions returned by the OCR engine.

The held-out bundles also include `index_{partition}.jsonl` sidecars for stable example IDs. Use `training/evaluate_classifier.py` for per-class F1, confusion matrices, prediction coverage and calibration metrics, then `training/compare_classifiers.py` for a fair same-example Laya/Kev comparison. See [training/decision_models.md](training/decision_models.md).
