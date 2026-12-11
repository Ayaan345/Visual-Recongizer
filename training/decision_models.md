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

## 2. Train Laya on a free Kaggle GPU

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

The launcher runs the official Laya CLI with train.jsonl and validation.jsonl. Laya holds a calibration slice out of the training partition internally. It writes a checkpoint that laya.load can open.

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

## 3. Kev training

Visual Recognizer exports Kev's documented question-level label format and its expected partition names. Generating that ZIP is free.

The current official Kev fine-tuning workflow uses Modal GPU infrastructure and is not a $0 training path. Follow the [official Kev fine-tuning skill](https://github.com/jaredpalmer/kev/blob/main/skills/kev-finetune/SKILL.md) for its validated training commands and costs. Do not treat free data export as free model training.

## 4. Data and evaluation rules

- All comments from one post must remain in one split. The export reuses the app's deterministic post-level grouping.
- Prefer a source URL when collecting a post so screenshots of the same post group reliably. When absent, the app falls back to caption/hashtags and then screenshot identity.
- Do not merge Reddit or X data into training unless the platform has granted the required AI-training permission.
- Keep the test partition separate from prompt or rubric changes.
- Never use model suggestions as gold labels without human review.
