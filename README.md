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
- Optionally compare configured local Laya and Kev checkpoints on the same post/comment/thread context. Each prediction remains an editable suggestion and must be reviewed and saved by a human. Model-only outputs are cached separately in `data/model_predictions.jsonl`; human labels remain in `data/annotations.jsonl`.
- Prioritize difficult examples using transparent review signals (Hinglish/Roman Urdu, emoji, negation, reply context, OCR confidence, same wording under different posts, Laya/Kev disagreement, and low model confidence); this score prioritizes human review and is not a predicted label.
- Use normalized model-probability entropy and Jensen–Shannon distribution divergence as additional review-priority signals, including cases where Laya and Kev choose the same top label but assign different probability mass. These signals are not calibrated error probabilities.
- Build post-diverse review batches: the first pass selects one example per post, the second allows a second example per post, and repeated wording is deferred until needed to fill the batch.
- Inspect dataset quality metrics, class balance, OCR quality, reply context, duplicates, repeated wording, and visual-detector class coverage before spending GPU time.
- Audit append-only human annotation history, including label revisions, partial/invalid snapshots, context invalidations, and relabeling after a context change. Revision statistics are not inter-annotator agreement.
- Bind every human label submission to the exact post/comment/thread context hash shown in the review queue; stale submissions are rejected and the updated example is reloaded.
- Export only fully labeled comment examples for classifier training; annotation changes are append-only and the latest review wins.
- Export model-ready Laya and Kev JSONL bundles using each model's documented schema, while preserving the app's post-level train/evaluation split.
- Export explicitly confirmed bounding boxes and screenshots as a YOLO dataset for a future visual region detector.
- Add deterministic post-level 80/10/10 train/validation/test splits so comments from one post cannot be split across folds.
- Save screenshots locally and append structured records to `data/records.jsonl`.
- Export-ready records can be used as input to a later labeling/training pipeline.

This version is deliberately screenshot-driven. Screen capture is user-initiated and captures one still frame only; you navigate and scroll manually. The app does not log in to social platforms, scroll feeds, or automate collection from Instagram. Use screenshots and data you have permission to process, and follow the relevant platform terms and privacy requirements.

## Requirements

- Python 3.10+
- Tesseract OCR installed on your computer (English is the default; other language packs are optional)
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
- `GET /api/ocr/status` — show the configured local Tesseract language list
- `GET /api/export/ocr-evaluation` — download original OCR hypotheses paired with corrected text for CER/WER evaluation
- `GET /api/stats` — local record and screenshot counts
- `GET /api/records?limit=30` — latest saved records (limit 1–100)
- `GET /api/records/{record_id}` — load one saved record for correction
- `PUT /api/records/{record_id}` — update a reviewed record; changed comment context invalidates old labels
- `GET /api/screenshots/{screenshot_id}` — retrieve the associated local screenshot
- `GET /api/export` — download all saved screenshot records as JSONL
- `GET /api/labeling/queue?limit=20` — get the next unlabelled examples, ordered by context, post-diverse sampling, model disagreement, probability entropy, and low confidence
- `POST /api/labels` — save sentiment, intent, and sarcasm labels with the current `context_signature`, optionally retaining the exact local-model suggestion/probabilities used during review; stale context hashes are rejected
- `GET /api/laya/status` — report whether an optional local Laya checkpoint is configured
- `GET /api/decision-models/status` — report local Laya, Kev, and CPU baseline availability
- `POST /api/labels/suggest` — get a local Laya suggestion for one pending comment (never saves annotations)
- `POST /api/labels/compare` — compare every configured local Laya/Kev checkpoint on the same pending comment (never saves annotations)
- `GET /api/dataset/quality` — inspect text-label balance, data quality, visual class coverage, and post-level split distribution
- `GET /api/training/readiness` — check labeled train/validation/test partitions, per-split class counts, missing training classes, low per-class sample counts, duplicate IDs, and post-level split leakage before model training
- `POST /api/detect` — run the configured optional visual detector over a saved screenshot and return unconfirmed OCR role suggestions
- `GET /api/export/training` — download fully labeled, role-confirmed comment-level examples as JSONL
- `GET /api/export/laya` — download Laya JSONL partitions using expected labels
- `GET /api/export/kev` — download Kev JSONL partitions using question-level label values
- `GET /api/export/visual` — download the confirmed screenshot-region dataset in YOLO format (ZIP)
- `POST /api/extract` — one multipart image upload and OCR
- `POST /api/extract/batch` — up to 20 multipart screenshots under the `files` field
- `POST /api/records` — validate and save a reviewed record

Interactive API documentation is available at http://127.0.0.1:8000/docs.


## Optional local decision-model suggestions

The labeling queue can compare a fine-tuned Laya checkpoint and a fine-tuned Kev checkpoint on the same comment. This is optional: neither model is downloaded by the app, and neither becomes a hard runtime dependency. A comparison only runs providers whose local checkpoint is configured.

### Laya

1. Install Laya in the same Python environment as the app:

   ```powershell
   python -m pip install laya
   ```

2. Point the app at a **local fine-tuned checkpoint directory** containing the checkpoint files and `questions.json`:

   ```powershell
   $env:VISUAL_RECOGNIZER_LAYA_CHECKPOINT = "C:\\models\\laya-social-comments"
   $env:VISUAL_RECOGNIZER_LAYA_DEVICE = "cpu"
   python -m uvicorn app.main:app --reload
   ```

   Use `cuda` instead of `cpu` only when your installed PyTorch build supports CUDA. The app loads the local directory; it does not download checkpoints at inference time.

### Kev

Kev's official package requires Python 3.12 or 3.13. Its dependencies are optional and must be installed into the Python environment used to run Visual Recognizer.

1. Clone the official repository and create one shared Python 3.12 environment:

   ```powershell
   git clone https://github.com/jaredpalmer/kev.git C:\\models\\kev
   uv venv --python 3.12 C:\\models\\visual-recognizer-venv
   uv pip install --python C:\\models\\visual-recognizer-venv\\Scripts\\python.exe -r requirements.txt
   uv pip install --python C:\\models\\visual-recognizer-venv\\Scripts\\python.exe -e C:\\models\\kev
   ```

   Run the commands for installing Visual Recognizer's requirements from the Visual Recognizer repository root. The final command installs the official local Kev package and its declared dependencies into the same environment.

2. Configure a **local Kev training output/checkpoint directory**:

   ```powershell
   $env:VISUAL_RECOGNIZER_KEV_CHECKPOINT = "C:\\models\\kev-run"
   $env:VISUAL_RECOGNIZER_KEV_DEVICE = "cpu"
   $env:VISUAL_RECOGNIZER_KEV_MAX_STATE = "1024"
   & "C:\\models\\visual-recognizer-venv\\Scripts\\python.exe" -m uvicorn app.main:app --reload
   ```

   Set the device to `cuda` only if PyTorch can see a compatible CUDA GPU. The default inference state limit is 1,024 tokens to match the included Kev training launcher. The predictor loads the local checkpoint and preserves the checkpoint's saved decision-head temperature.

### Local CPU baseline

Train a baseline from either exported bundle, then point the app at its saved model file:

```powershell
python -m training.train_baseline --bundle .\\laya-bundle.zip --output .\\runs\\baseline-laya
$env:VISUAL_RECOGNIZER_BASELINE_MODEL = (Resolve-Path .\\runs\\baseline-laya\\baseline-model.json).Path
python -m uvicorn app.main:app --reload
```

The baseline runs on CPU and does not require Laya, Kev, PyTorch, or a GPU. It appears as **CPU Naive Bayes** in the model review cards. Its posterior percentages are explicitly marked uncalibrated in the UI; use the held-out evaluation report before treating them as confidence. The model file is local; the app does not download it.

### Compare and review

Open the labeling queue and choose **Compare configured local models**. The cards show each configured model's sentiment, intent and sarcasm suggestions with its selected-class probability. Choose any model to prefill the label fields, correct anything that is wrong, then save the human-reviewed labels.

The annotation file stores human-reviewed labels under `labels`. The exact suggestions used during a review are retained alongside the annotation under `model_suggestions.laya`, `model_suggestions.kev`, or `model_suggestions.baseline`. Each model comparison is also written to a separate `data/model_predictions.jsonl` cache, even before the reviewer saves labels. The labeling queue uses cached model disagreement and predictions below 65% confidence to prioritize comments for human review. Each prediction cache entry is bound to a context signature of the post, comment, and thread; editing that context makes the cached suggestion ineligible for review prioritization. Cached entries are also bound to the configured checkpoint fingerprint and inference settings; replacing a checkpoint invalidates old suggestions for priority purposes. The lightweight fingerprint uses relative file paths, sizes, and modification times rather than reading large weight files. Set `VISUAL_RECOGNIZER_LAYA_REVISION` or `VISUAL_RECOGNIZER_KEV_REVISION` when replacing weights while preserving file metadata. The cache is never read by the training exporter: only complete human-reviewed labels become training examples. If only one provider is configured, the other card explains why it did not return a result. Manual labeling works without either model.

The Dataset quality panel reports reviewer agreement separately for Laya, Kev, and the CPU baseline, per label field. This measures how often a model agrees with the later human review; it is not independent gold accuracy or a calibration guarantee. Only predictions saved alongside human-reviewed labels are counted.

The relevant API is `GET /api/decision-models/status` and `POST /api/labels/compare`. `POST /api/labels/suggest` remains available for Laya-only requests.

**Hardware note:** Laya and Kev checkpoints are not suitable for the old Q9550/Radeon HD 7570 machine for practical inference speed. The hashed Naive Bayes baseline is the lightweight CPU option; its throughput depends mainly on the size of the saved model and text. The screenshot app still runs without any model installed.

## Train the visual detector (optional)

The app stays lightweight and does not install PyTorch. To train the six-class screenshot region detector from confirmed regions, export **Visual detector ZIP** from the quality panel and follow [training/README.md](training/README.md) for Kaggle free-GPU or local-GPU instructions.

The trainer saves checkpoints and precision/recall/F1 metrics. After training, `training/predict_visual_detector.py` runs inference on a new screenshot and writes an annotated PNG plus JSON. You can also set `VISUAL_RECOGNIZER_DETECTOR_WEIGHTS` before launching FastAPI to enable the in-app **Suggest regions with trained detector** button. These model suggestions remain unconfirmed until a human reviews them. The actual GPU training run is intentionally separate from CI; collect enough distinct posts and check that train, validation, and test splits are populated before training.

## Export decision-model datasets

The Saved dataset panel includes Laya dataset and Kev dataset exports. Each ZIP contains model-ready JSONL partitions, a manifest with per-label counts, the shared question definitions, and a short format note.

- **Laya:** each record has state, typed questions, and a separate expected object. Files are train.jsonl, validation.jsonl, and test.jsonl.
- **Kev:** each record has state and typed questions; the correct answer is in each question's label. Files are train.jsonl, calibration.jsonl, and development.jsonl.

Both formats preserve the same three tasks: sentiment, intent, and sarcasm. Sarcasm has three choices (yes, no, and uncertain), so ambiguous examples are not forced into a binary answer. The state includes the post caption, hashtags, available parent/thread context, and current comment, with a 1,300-character limit. Usernames, like counts, and reply counts are not model inputs by default.

All examples from the same post stay together in one partition. The existing deterministic 80/10/10 split is reused; small datasets can leave a partition empty. Check manifest.json before training.

### Dependency-free CPU baseline

Before spending GPU time on Laya or Kev, establish a lightweight baseline using only the Python standard library:

```powershell
python -m training.train_baseline --bundle .\laya-bundle.zip --output .\runs\baseline-laya
python -m training.train_baseline --bundle .\kev-bundle.zip --output .\runs\baseline-kev
```

The trainer fits three hashed n-gram Multinomial Naive Bayes classifiers from `train.jsonl` only. It writes a compact model, validation/calibration predictions, held-out test/development predictions, and classification reports. The persisted model stores hashed feature IDs rather than raw vocabulary strings. This is a CPU reference point, not a substitute for a context-trained language model. Compare reports only when their ordered held-out example IDs match.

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

The integration suite also checks the complete path from saving reviewed records through human annotation, training readiness, and Laya/Kev bundle export.
```

## Current limitations

OCR and role suggestions are not a learned UI understanding model. Hashtag and count suggestions use text patterns; comment/reply suggestions depend on a visible Comments heading and horizontal indentation. This is intentionally conservative: without a Comments heading, ambiguous text remains `other`. A reply suggestion is not a verified parent-child relationship, so the reviewer must link replies manually. Layouts with multiple columns, overlapping text, stylized fonts, or small text may need correction. The coordinates refer to the screenshot dimensions returned by the OCR engine.

The held-out bundles also include `index_{partition}.jsonl` sidecars for stable example IDs. Use `training/evaluate_classifier.py` for per-class F1, confusion matrices, prediction coverage and calibration metrics, then `training/compare_classifiers.py` for a fair same-example Laya/Kev comparison. See [training/decision_models.md](training/decision_models.md).


## Optional targeted Reel comment capture

The optional `capture/` package adds a separate, bounded browser workflow for collecting visible comment screenshots from **explicit Reel URLs**. It uses a visible Chromium window and local OCR; it does not inspect page DOM, query Instagram APIs, read cookies, automate login, bypass blocks, or crawl a feed.

Install the extra dependencies and browser:

```powershell
python -m pip install -r requirements-capture.txt
python -m playwright install chromium
```

Create a local, Git-ignored `targets.txt` with one Instagram Reel URL per line. Then run:

```powershell
python -m capture.run capture --targets targets.txt --profile .\\ig-profile
```

Sign in manually in the dedicated browser profile if needed. By default, open the comments panel manually for each Reel; the tool verifies the visible Comments heading with local OCR, then scrolls the comments panel and saves frames grouped into a Reel session. Automatic opening is intentionally disabled until the user calibrates `layout.comment_button` for their own browser layout.

Process the saved frames and import the unconfirmed comment records into the existing Saved dataset:

```powershell
python -m capture.run process --run .\\runs\\run_XXXXXXXXXX
python -m uvicorn app.main:app --reload
python -m capture.run import --run .\\runs\\run_XXXXXXXXXX --api http://127.0.0.1:8000
```

The existing annotation queue and human-review workflow remain the final source of training labels. Capture records do not contain a `screenshot_id` in the existing image store, so this path creates text/comment training candidates; it does not automatically add captured images to the YOLO visual-detector dataset.

To resume an interrupted run, use `capture --resume <run-directory>` with the same targets file. Create a `STOP` file in the repository root to halt collection. Raw browser frames, the local browser profile, run metadata, and target URLs are private local data and are ignored by Git. See [capture/README.md](capture/README.md) for the complete workflow, limits, and privacy notes.

The capture tests use synthetic screenshots and fake OCR/browser controls. They do not establish that live Instagram layouts will be recognized correctly; verify the layout and review all OCR output before using collected records.
