# Decision-model training: Laya first, Kev export available

This document covers the text classifier training data created from human-reviewed social comments. It is separate from the RetinaNet visual-region detector described in README.md.

## What the classifier learns

Each comment/reply becomes one typed decision case with the original post and available thread context. The three questions are:

| Question | Choices |
|---|---|
| Sentiment | positive, negative, neutral, mixed |
| Intent | praise, complaint, question, purchase_intent, spam, other |
| Sarcasm | yes, no, uncertain |

Only records with a human-confirmed visual role and all three reviewed labels enter the export. The model state contains the platform, post caption, hashtags, parent/thread text, and current comment. It is capped at 1,300 characters and does not include account usernames or engagement counts by default.

The sarcasm question intentionally uses a three-way choice. Do not coerce uncertain labels into yes/no.

## 1. Export the dataset

1. Run the local app and collect screenshots you are authorized to process.
2. Confirm the comment/reply region role.
3. Review and save sentiment, intent, and sarcasm labels in the labeling queue.
4. Open Dataset quality. Check label balance, train/validation/test counts, and post-group leakage.
5. In Saved dataset, choose **Laya dataset** or **Kev dataset**.

Each download is a ZIP with JSONL partitions and manifest.json.

### Laya bundle

The official Laya JSONL schema uses:
- state: context text for the decision
- questions: typed question definitions
- expected: the correct answer for each question

Partitions are train.jsonl, validation.jsonl, and test.jsonl.

### Kev bundle

The official Kev JSONL schema uses:
- state: context text for the decision
- questions: typed question definitions
- questions[question_id].label: the correct answer

Partitions are train.jsonl, calibration.jsonl, and development.jsonl. The names map to Visual Recognizer's 80/10/10 post-level train/validation/test split. Do not run Kev's default splitter over these partitions.

## 2. Establish a dependency-free CPU baseline

Run a small, reproducible baseline before using a GPU or fine-tuning a larger decision model. It uses only the Python standard library and works with either exported bundle:

```bash
python -m training.train_baseline --bundle ./laya-bundle.zip --output ./runs/baseline-laya
python -m training.train_baseline --bundle ./kev-bundle.zip --output ./runs/baseline-kev
```

The default feature profile is `unicode_urdu_casefold_repeat_v1`. For reproducibility or an explicit legacy comparison, pass `--feature-normalization legacy_lower_v1`. The intermediate `unicode_urdu_casefold_v1` profile applies Unicode/Urdu normalization without the repeated-character feature. The selected profile and its feature weights are recorded in both `baseline-model.json` and `run.json`; inference reads the profile from the model artifact.

To compare all three feature profiles on the same dataset, add `--compare-feature-profiles` to the training command. This writes `feature-ablation.json` with accuracy, macro-F1, weighted-F1, and per-class precision/recall/F1 for each task. Each variant is fitted using `train` only and scored on `validation` (or Kev's `calibration`) only. The comparison records ordered train/validation ID fingerprints, does not use temperature scaling, and never reads the held-out test/development rows. It reports the results but does not automatically choose a profile; keep held-out data untouched until the configuration is fixed.

The baseline trains one hashed n-gram Multinomial Naive Bayes head for each task: sentiment, intent, and sarcasm. Features include word unigrams, word bigrams, and character n-grams. The current, model-recorded normalization profile applies Unicode NFKC and case-folding, removes Arabic tatweel and Arabic combining marks, and standardizes common Arabic/Urdu Yeh, Kaf, and Alif variants. It also adds a low-weight repeated-character-folded token feature. That secondary cue links Roman Urdu spellings such as "acha", "achha", and "accha" while keeping each original spelling's raw word and character features. This is orthographic normalization, not translation or a sentiment dictionary; it may still conflate unrelated words and must be assessed on validation data. Older model artifacts without a feature profile retain their original lowercase-only extraction behavior. Emoji and punctuation tokens are retained. Feature IDs are hashed into a fixed-size space, so the saved model does not contain raw vocabulary strings.

The trainer fits Naive Bayes class priors and feature likelihoods from `train.jsonl` only. When the validation/calibration partition has at least 20 examples and two observed classes, it also fits a scalar temperature per task on that partition. The validation report is then in-sample for temperature fitting when calibration was applied. The held-out test/development partition is used only for final prediction and reporting; it is never used to fit classifier parameters or calibration. The baseline model manifest and `run.json` preserve per-class support from the training partition and warnings for classes with zero or fewer than five training examples. A model file can still be produced for an early experiment, but its warnings make clear which labels have little or no training evidence. `baseline-model.json` and `run.json` include SHA-256 fingerprints for the manifest, question definitions, and each partition's records and index sidecar. These hashes identify the exact inputs used without copying any social text into the run manifest.\n\nThe command writes:

- `baseline-model.json` — task models and their configuration.
- `validation-predictions.jsonl` or `calibration-predictions.jsonl`.
- `test-predictions.jsonl` or `development-predictions.jsonl`.
- `validation-report.json` and `held-out-report.json`.
- `run.json` — row counts, output filenames, and the training/held-out boundaries.

For example, inspect `held-out-report.json` to get per-class precision/recall/F1, confusion matrices, and probability calibration metrics. The in-app model applies per-task scalar temperature scaling only when the validation/calibration partition has at least 20 examples and at least two observed classes. The temperature is fitted by minimizing negative log-likelihood on validation data only; the held-out test/development partition is never used for calibration. The model stores a SHA-256 fingerprint of the ordered validation example IDs for each task's calibration metadata, without storing the example text. When the validation fold is too small, the app marks the Naive Bayes posterior as uncalibrated. Temperature scaling does not guarantee calibration on new data. Do not tune the baseline using held-out results. Treat validation metrics as in-sample for temperature fitting when calibration was applied; preserve the test/development report for the final, untouched comparison.

## Validation-derived abstention policies

A model may return a top label even when its probability is weak. The optional selective policy turns that score into an explicit **accepted** or **abstained** decision, separately for sentiment, intent and sarcasm. It is fitted from the provider's validation/calibration prediction file only and is tied to the exact model revision. The default target is 90% top-label precision with a 95% Wilson lower confidence bound and at least 30 accepted validation examples per task. If no threshold meets both conditions, that task abstains on every example.

First generate per-example validation predictions from the configured local checkpoint. Laya and Kev need their respective local checkpoint environment variables set as described above; baseline needs its model file path:

```bash
python -m training.predict_validation --provider laya --bundle-format laya --bundle ./laya-bundle.zip --output ./runs/laya/validation-predictions.jsonl
python -m training.predict_validation --provider kev --bundle-format kev --bundle ./kev-bundle.zip --output ./runs/kev/calibration-predictions.jsonl
python -m training.predict_validation --provider baseline --bundle-format laya --bundle ./laya-bundle.zip --baseline-model ./runs/baseline-laya/baseline-model.json --output ./runs/baseline-laya/validation-predictions.jsonl
```

Each prediction file has a companion `.meta.json` containing the exact model revision and validation fingerprints. The prediction command reads the validation partition only and passes the prebuilt state text, not gold labels, to the model.

Generate a policy using the exact `model_revision` value from that sidecar; for the CPU baseline, this is the SHA-256 model-file revision:

```bash
python -m training.selective_policy --provider laya --bundle-format laya --bundle ./laya-bundle.zip --predictions ./runs/laya/validation-predictions.jsonl --model-revision <exact-model-revision> --output ./runs/laya/selective-policy.json
python -m training.selective_policy --provider kev --bundle-format kev --bundle ./kev-bundle.zip --predictions ./runs/kev/calibration-predictions.jsonl --model-revision <exact-model-revision> --output ./runs/kev/selective-policy.json
python -m training.selective_policy --provider baseline --bundle-format laya --bundle ./laya-bundle.zip --predictions ./runs/baseline-laya/validation-predictions.jsonl --model-revision <exact-model-revision> --output ./runs/baseline-laya/selective-policy.json
```

Set the corresponding environment variable before starting the app: `VISUAL_RECOGNIZER_LAYA_SELECTIVE_POLICY`, `VISUAL_RECOGNIZER_KEV_SELECTIVE_POLICY` or `VISUAL_RECOGNIZER_BASELINE_SELECTIVE_POLICY`. A different checkpoint revision causes the app to abstain instead of reusing a stale threshold. With no policy configured, the UI marks scores **unthresholded** and keeps human review mandatory.

The report records thresholds, validation coverage, empirical precision, Wilson lower bounds, class support and validation hashes. Validation precision is in-sample for threshold selection. Evaluate the untouched test/development partition once after fixing the policy. Wilson bounds do not remove dataset shift, annotation bias or validation overfitting. Abstained model outputs are excluded from reviewer-agreement rates and counted separately in decision coverage.

To create a reproducible Laya/Kev/CPU benchmark after prediction runs are complete, use the exported Laya and Kev bundles, their held-out prediction JSONL files, and the CPU baseline model/predictions. The benchmark rechecks exact ordered held-out IDs, shared index-sidecar hashes, question-schema hashes, complete prediction coverage, and the baseline model's source-bundle fingerprints. It reports per-class metrics, calibration results, input SHA-256 hashes, and paired 95% cluster-bootstrap intervals that resample all comments from a post together. The same sampled post groups are used for each provider, so pairwise differences are paired. Use at least two distinct post groups; very few groups still produce unstable intervals. These intervals describe sampling uncertainty and do not correct annotation or dataset bias.

Example:

```bash
python -m training.benchmark_classifiers --laya-bundle ./laya-bundle.zip --kev-bundle ./kev-bundle.zip --laya-predictions ./laya-test-predictions.jsonl --kev-predictions ./kev-development-predictions.jsonl --baseline-model ./runs/baseline-laya/baseline-model.json --baseline-predictions ./runs/baseline-laya/test-predictions.jsonl --output ./runs/final-benchmark.json
```

Run this once after selecting configurations on validation data. Do not use the final benchmark to tune features, thresholds or prompts.

To score new unlabeled examples from an existing model file, prepare UTF-8 JSONL rows with a stable `example_id` and the same prebuilt `state` format used by training. For example:

```json
{"example_id":"record-123:comment-7","state":"Platform: instagram\\nPost: New burger launch\\nHashtags: #karachi #food\\nComment: Bhai this is amazing 😂"}
{"example_id":"record-124:comment-2","state":"Platform: instagram\\nPost: Delivery update\\nComment: Not good, order arrived late 🙄"}
```

Each state must be non-empty and no longer than the model's recorded `max_state_chars` limit (1,300 characters for current exports). The state must already contain platform/post/thread/comment context in the same field format; the CLI does not run OCR or rebuild context from raw record JSON.

Run:

```bash
python -m training.predict_baseline --model ./runs/baseline-laya/baseline-model.json --input ./new-comments.jsonl --output ./runs/new-comment-predictions.jsonl
```

The output uses the same `example_id` plus `predictions` schema accepted by `training.evaluate_classifier`. A companion `.meta.json` file records model/input/output hashes, ordered ID fingerprint, row count, calibration status, and the exact feature-normalization profile used; it never copies the input state text. Duplicate IDs, malformed JSONL, and empty states are rejected before partial output is left behind.

The baseline is intentionally simple. It gives a low-compute reference point and a useful check that the dataset, label definitions, and evaluation pipeline work before testing Laya or Kev. Small or imbalanced datasets will produce unstable metrics, and Naive Bayes does not understand long-range context the way a trained language model can.

## 3. Train Laya on a free Kaggle GPU

Laya is the recommended first model for the zero-budget experiment. The official Laya package provides a single-device laya-train command and supports JSONL with expected labels. Kaggle GPU availability and quotas can change, so this is a free-tier option, not guaranteed continuous compute.

### Prepare Kaggle

1. Download the Laya dataset ZIP from Visual Recognizer.
2. Create a private Kaggle Dataset containing that ZIP.
3. Add the dataset to a new Kaggle Notebook.
4. Enable a GPU accelerator in Notebook settings.
5. Upload this repository's source ZIP as another private notebook input, or copy the training/ folder into the notebook working directory.
6. In the notebook, install Laya and unzip the dataset:

   ```python
   !pip install -U laya

   from pathlib import Path
   import zipfile

   bundle = next(Path("/kaggle/input/laya-training-bundle").glob("*.zip"))
   data_dir = Path("/kaggle/working/laya-data")
   data_dir.mkdir(parents=True, exist_ok=True)

   with zipfile.ZipFile(bundle) as archive:
       archive.extractall(data_dir)

   print((data_dir / "manifest.json").read_text())
   ```

   Replace the input folder with the actual path shown in Kaggle's notebook sidebar.

### Validate before training

Run the launcher from the repository root (or from a copy containing the training package):

   ```bash
   python -m training.train_laya --data /kaggle/working/laya-data --output /kaggle/working/laya-checkpoint --base multilingual --dry-run
   ```

This checks the partition schema and invokes Laya's tokenizer/data preflight without loading model weights or starting fine-tuning.

### Fine-tune

Use validation during development:

   ```bash
   python -m training.train_laya --data /kaggle/working/laya-data --output /kaggle/working/laya-checkpoint --base multilingual --eval-split validation --epochs 4 --device auto
   ```

The launcher runs the official Laya CLI with train.jsonl and validation.jsonl. Laya holds a calibration slice out of the training partition internally. It writes a checkpoint that laya.load can open. A completed run also writes visual-recognizer-run.json beside the checkpoint; it stores the exact input partition hashes and run settings, not comment text.

**Keep test.jsonl untouched** while changing prompts, labels, epochs, or training settings. After choosing a final configuration, make a separate final run with --eval-split test and a separate output directory to get the final held-out report. Do not tune against test metrics.

### Load the checkpoint

In a compatible environment with Laya installed:

   ```python
   import laya

   agent = laya.load("/kaggle/working/laya-checkpoint")
   ```

For the question definitions at inference, use the same question definitions included in questions.json inside the bundle. The option names and instructions must remain identical to the training version.

### Free-tier caveats

- Kaggle may queue or withhold GPU sessions and enforces usage quotas.
- A small dataset can produce an empty validation or test split; the launcher refuses to start with an empty train/evaluation partition.
- Laya calibration may warn when too few examples are available. Do not rely on confidence thresholds until calibration has enough examples.
- Check per-question performance, especially sarcasm and Roman Urdu/Hinglish. Aggregate accuracy can hide weak classes.

## 4. Train Kev locally or on a free Kaggle GPU

Visual Recognizer exports Kev's documented question-level label format. Kev has a local `kev.train` command, so Modal is **not required**. Modal is an optional hosted convenience; local training can run on your own compatible GPU or a free Kaggle GPU session when quota is available.

### Prepare the official Kev checkout

Use Python 3.12 or 3.13, then:

```bash
python -m pip install -U uv
git clone https://github.com/jaredpalmer/kev.git
cd kev
uv sync
cd ..
```

The launcher requires the official checkout path because it invokes `uv run python -m kev.train` and the matching `kev.benchmark` CLI from that project environment.

### Run a preflight

Extract the Kev dataset ZIP. Then from the Visual Recognizer source checkout:

```bash
python -m training.train_kev --kev-repo ./kev --data ./kev-data --output ./runs/kev-social-comments --device cuda --precision fp32 --dry-run
```

The preflight checks all three JSONL partitions, question definitions, option labels, state length and post-group isolation. It prints the exact command without starting a training run.

### Fine-tune Kev-0.8B

Start conservatively on a 16 GB Kaggle T4 or similar GPU:

```bash
python -m training.train_kev --kev-repo ./kev --data ./kev-data --output ./runs/kev-social-comments --device cuda --precision fp32 --epochs 1 --batch-size 1 --accumulation 8
```

The launcher pins the matching backbone revision and initializes from the published Kev-0.8B adapter. It trains only with `train.jsonl`; it never passes calibration or development rows into the training command. Gradient checkpointing is enabled by default.

For a CUDA GPU with native BF16 support (for example, suitable Ampere-class or newer GPUs), you may use:

```bash
python -m training.train_kev --kev-repo ./kev --data ./kev-data --output ./runs/kev-social-comments-bf16 --device cuda --precision bf16 --epochs 1 --batch-size 1 --accumulation 8
```

Check support before selecting BF16:

```python
import torch
print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())
```

Use FP32 for older GPUs such as NVIDIA T4 that do not provide native BF16 support. Actual memory use depends on model revision, sequence length and GPU; the launcher defaults to a small batch and gradient accumulation.

### Automatic held-out evaluation

After training, the launcher calls Kev's official `kev.benchmark` command separately for:
- `calibration.jsonl` → `runs/kev-social-comments/evaluation-calibration/`
- `development.jsonl` → `runs/kev-social-comments/evaluation-development/`

The generated reports are separate from training. Keep development metrics out of prompt/hyperparameter iteration until you have selected a final setup. The completed run folder also contains visual-recognizer-run.json with partition hashes, training settings, commands and evaluation output locations; it does not duplicate the comment text. For a strict final report, use the development partition only after decisions are frozen.

### Kaggle notes

1. Download the Kev ZIP from Visual Recognizer and upload it as a private Kaggle Dataset.
2. Add the Visual Recognizer source checkout as a second private Kaggle Dataset (download the repository ZIP while signed in to GitHub; do not put a GitHub token in notebook code).
3. Clone the public Kev repository into `/kaggle/working/kev`, run `uv sync`, then invoke the launcher from the extracted Visual Recognizer source.
4. Set a GPU accelerator and check `torch.cuda.is_available()`. Free GPU availability and quotas can change; sessions are not guaranteed to be uninterrupted.

For smaller memory budgets, keep batch size at 1 and accumulation at 8. If a Kaggle session ends, preserve the run folder before starting a new session; the current launcher does not automatically resume a partially completed optimizer state.

## Multilingual OCR configuration and evaluation

The application uses local Tesseract. English is the default. For Urdu-script and English/Roman Urdu screenshots, install the matching local Tesseract language data and start the app with:

\`\`\`powershell
$env:VISUAL_RECOGNIZER_TESSERACT_LANG = "eng+urd"
python -m uvicorn app.main:app --reload
\`\`\`

This selects installed Tesseract languages; it does not download language packs. Use \`GET /api/ocr/status\` to inspect the configured language list. A missing traineddata pack produces a clear extraction error.

New OCR blocks preserve the original machine output in \`ocr_text\` and the selected language in \`ocr_language\`; editable \`text\` remains the reviewer-corrected reference. Export **OCR evaluation JSONL** from Saved dataset, then run:

\`\`\`bash
python -m training.evaluate_ocr --input ./ocr-evaluation.jsonl --output ./runs/ocr-report.json
\`\`\`

The report includes CER, WER, edit totals, exact-match rate, per-language and Unicode-script breakdowns, and input/ID hashes. The default normalization uses Unicode NFKC, case-folding and whitespace normalization. It preserves punctuation and Arabic diacritics; WER uses whitespace-delimited tokens. For case-sensitive NFC comparison, pass \`--normalization unicode_nfc_case_sensitive_v1\`. Reports do not contain source transcripts.

Existing records created before \`ocr_text\` was added do not contain original OCR hypotheses and are intentionally excluded. New screenshots and corrected text are required for an honest CER/WER benchmark. These metrics depend on the quality of reviewer-corrected references and do not replace Tesseract's internal confidence scores.

## Blind second-review and annotation agreement

The local app has an optional **Independent second review** panel. It queues only examples with a complete primary human annotation for the exact current post/comment/thread context. The second reviewer sees the source context but not the primary labels or model suggestions. Submissions go to `data/independent_reviews.jsonl`, separate from `data/annotations.jsonl`, so they cannot silently overwrite canonical training labels.

Each reviewer enters a stable pseudonymous code such as `rater-02`. Different codes must represent genuinely different people. Codes are self-declared, not authenticated accounts; this local app cannot verify that two codes belong to different people. Do not enter names, emails or other personal information as reviewer codes.

The report compares each reviewer's latest submission for the same example and current context. It reports raw agreement and Cohen's kappa separately for sentiment, intent and sarcasm. Stale-context reviews are excluded; revisions by one reviewer count once. Kappa is undefined when expected agreement is 1.0. Agreement is not accuracy: disagreements need adjudication, and independent reviews are not automatically included in training.

## 5. Data and evaluation rules

- All comments from one post must remain in one split. The export reuses the app's deterministic post-level grouping.
- Prefer a source URL when collecting a post so screenshots of the same post group reliably. When absent, the app falls back to caption/hashtags and then screenshot identity.
- Do not merge Reddit or X data into training unless the platform has granted the required AI-training permission.
- Keep the test partition separate from prompt or rubric changes.
- Never use model suggestions as gold labels without human review.


A full integration test also builds matching Laya/Kev bundles, trains the CPU baseline, generates held-out Laya/Kev reports, and verifies all three index-sidecar fingerprints before producing a combined comparison. This checks the shared data lineage across the complete evaluation path.\n\n## 6. Evaluate and compare your classifiers

Each Laya/Kev bundle includes an `index_{partition}.jsonl` sidecar. It maps the row number to the stable Visual Recognizer `example_id` and post-group ID without adding private source data to the model's training record.

After running each model on the held-out partition, create a prediction JSONL with **one row per example**, keyed by the exported `example_id`:

```json
{"example_id":"record-id:block-id","predictions":{"sentiment":{"label":"positive","probabilities":{"positive":0.86,"negative":0.04,"neutral":0.07,"mixed":0.03}},"intent":{"label":"praise"},"sarcasm":{"label":"uncertain"}}}
```

Probability distributions are optional. When supplied, include every option and make the probabilities sum to approximately 1.0. The evaluator reports calibration only for valid complete distributions.

Run one evaluation per model:

```bash
python -m training.evaluate_classifier --model laya --bundle ./laya-bundle.zip --predictions ./laya-test-predictions.jsonl --output ./runs/laya-evaluation.json
python -m training.evaluate_classifier --model kev --bundle ./kev-bundle.zip --predictions ./kev-development-predictions.jsonl --output ./runs/kev-evaluation.json
```

Then compare the reports:

```bash
python -m training.compare_classifiers --laya ./runs/laya-evaluation.json --kev ./runs/kev-evaluation.json --output ./runs/model-comparison.json
```

To include the CPU baseline, add its held-out report:

```bash
python -m training.compare_classifiers --laya ./runs/laya-evaluation.json --kev ./runs/kev-evaluation.json --baseline ./runs/baseline-laya/held-out-report.json --output ./runs/three-model-comparison.json
```

The optional baseline report must use the same ordered held-out example IDs and the hashed Naive Bayes engine. The report adds baseline macro-F1, class-level precision/recall/F1, calibration metrics, and baseline-minus-Laya/Kev deltas.

The comparison refuses reports whose held-out example-ID fingerprints differ. When reports include bundle fingerprints, it also checks the held-out index-sidecar SHA-256 values so identical IDs cannot silently hide changed post-group mappings. The three-model report marks index lineage as verified only when all supplied reports share the same index-sidecar hash.

Metrics include accuracy, per-class precision/recall/F1, macro-F1, weighted-F1, confusion matrices, prediction coverage, multiclass Brier score, and expected calibration error when probabilities are available. Review sarcasm recall and the confusion matrix—not only overall accuracy. Do not tune on the held-out test/development partition.
