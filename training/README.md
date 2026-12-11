# Train the visual region detector

This is an optional GPU training tool. The Visual Recognizer app itself does **not** require PyTorch or Torchvision.

The trainer uses Torchvision RetinaNet ResNet-50 FPN v2. It learns six screenshot-region classes from the app's YOLO ZIP export:

1. post caption
2. hashtag
3. comment
4. reply
5. like count
6. reply count

Torchvision's detection models train from pixel-space `xyxy` boxes and integer class labels, and return predictions during evaluation. The trainer converts the exported YOLO coordinates and offsets foreground class IDs by one because RetinaNet reserves class 0 for background. See the [RetinaNet API documentation](https://docs.pytorch.org/vision/master/models/generated/torchvision.models.detection.retinanet_resnet50_fpn_v2.html).

## 1. Create the visual dataset

1. Run the local Visual Recognizer app.
2. Confirm the role of each OCR region using **Confirm this region for visual training**.
3. Open **Dataset quality** and check confirmed boxes and class coverage.
4. Click **Visual detector ZIP** in Saved dataset.
5. The archive contains `images/`, `labels/`, `dataset.yaml`, and `classes.txt`.

Only confirmed boxes with valid screenshot files are exported. The train/validation/test assignment is made at post level, so screenshots from one post cannot leak across folds.

**Privacy:** the ZIP contains full screenshots. Remove or redact usernames, avatars, private messages, and other information you do not need before sharing the archive or uploading it to a cloud notebook.

## 2. Free GPU run on Kaggle

Kaggle's free GPU availability and quotas can change, so this is a no-rental option rather than a guarantee of uninterrupted training.

1. Create a private Kaggle Dataset containing the downloaded visual detector ZIP.
2. Create another private Kaggle Dataset containing a ZIP of this repository. Because this repository is private, download its ZIP while signed in to GitHub; do not put a personal access token in the notebook.
3. Create a Kaggle Notebook and enable a GPU accelerator in Notebook settings.
4. Add both private datasets as notebook inputs.
5. In a notebook cell, extract the two archives:

   ```python
   from pathlib import Path
   import zipfile

   # Replace these two paths with the exact folders shown under /kaggle/input.
   visual_zip = next(Path("/kaggle/input/visual-data").glob("*.zip"))
   source_zip = next(Path("/kaggle/input/visual-recognizer-source").glob("*.zip"))

   visual_root = Path("/kaggle/working/visual_data")
   source_root = Path("/kaggle/working/source")
   visual_root.mkdir(parents=True, exist_ok=True)
   source_root.mkdir(parents=True, exist_ok=True)

   with zipfile.ZipFile(visual_zip) as archive:
       archive.extractall(visual_root)

   with zipfile.ZipFile(source_zip) as archive:
       archive.extractall(source_root)

   repo_root = next(source_root.glob("Visual-Recongizer-*"))
   print("Dataset:", visual_root)
   print("Source:", repo_root)
   ```

6. Run training from the repository root:

   ```python
   import subprocess
   import sys

   subprocess.run([
       sys.executable, "-m", "training.train_visual_detector",
       "--data", str(visual_root),
       "--output", "/kaggle/working/visual_detector_run",
       "--epochs", "10",
       "--batch-size", "2",
       "--workers", "2",
       "--device", "auto",
   ], cwd=repo_root, check=True)
   ```

7. Download `/kaggle/working/visual_detector_run/best_model.pth`, `metrics.json`, and `history.json` from the notebook output.

Kaggle images already include PyTorch/Torchvision in many runtimes. Check first:

```python
import torch, torchvision
print(torch.__version__, torchvision.__version__)
print("CUDA:", torch.cuda.is_available())
```

If those imports fail, install a matching PyTorch/Torchvision pair for the notebook's Python and CUDA runtime. Do not install the training dependencies into the local screenshot app environment.

## 3. Run on a local GPU

Install a compatible PyTorch/Torchvision build for your GPU, then from the repository root:

```powershell
python -m training.train_visual_detector --data .\visual_data --output .\runs\visual_detector --epochs 10 --batch-size 2
```

Your older Q9550/Radeon HD 7570 computer is not suitable for this RetinaNet training job. Use a free cloud GPU session or a newer supported GPU. CPU mode is available for debugging, not recommended for a useful training run.

## Training options

```text
--data                       Unzipped YOLO export directory (required)
--output                     Checkpoints and metrics folder
--epochs                     Number of training epochs (default 10)
--batch-size                 Images per batch (default 2)
--workers                    DataLoader worker count (default 2)
--learning-rate              AdamW learning rate (default 0.0002)
--weight-decay               AdamW weight decay (default 0.0001)
--min-size                   Torchvision image resize short edge (default 640)
--max-size                   Maximum long edge (default 1024)
--score-threshold            Prediction score cutoff for validation (default 0.35)
--iou-threshold              Box match IoU threshold (default 0.5)
--device                     auto, cuda or cpu
--no-pretrained-backbone     Do not download ImageNet ResNet-50 backbone weights
```

If the notebook has no internet access, use `--no-pretrained-backbone`. Training from random initialization usually needs more labeled data and longer training.

## 4. Run inference on a new screenshot

After you have a trained checkpoint, run:

```powershell
python -m training.predict_visual_detector --weights .\runs\visual-detector\best_model.pth --image .\examples\screenshot.png --output .\runs\prediction
```

This writes:

- `prediction.png` — screenshot with predicted regions drawn.
- `prediction.json` — class name, confidence score, and pixel bounding box for each detection.

Use the same six-class order as the training dataset. This CLI is a standalone review tool; it does not yet auto-accept detections into the app. Review predictions and confirm/correct them before creating more training labels.

## Outputs

- `best_model.pth` — checkpoint with the best validation macro-F1.
- `last_model.pth` — final epoch checkpoint.
- `history.json` — per-epoch loss and validation metrics.
- `metrics.json` — best epoch, validation metrics, and test metrics when a test fold exists.

After selecting the best checkpoint on validation macro-F1, the trainer also calibrates an optional score threshold per class from validation detections. A class-specific cutoff is saved only when its 95% Wilson lower precision bound reaches 90% with at least 20 accepted validation detections and 10 validation ground-truth boxes; otherwise it falls back to the configured global score threshold. The saved thresholds are automatically applied by the local app and prediction CLI, combined with the caller's global cutoff by taking the stricter value. The final test report applies these validation-derived class thresholds without retuning them.

The trainer reports precision, recall and F1 at the configured fixed IoU and score thresholds, plus 101-point interpolated average precision per class at IoU 0.50 and mean AP across IoU thresholds 0.50 through 0.95 in 0.05 steps. AP ranks all detections returned by RetinaNet by confidence and uses one-to-one matching against ground-truth boxes within each image; it does not apply the fixed score cutoff used by the F1 metrics. Classes with no ground-truth boxes are marked unsupported and excluded from mAP. This is a useful AP/mAP summary, but it is **not the complete COCO evaluation protocol**. Best-checkpoint selection remains validation macro-F1 for backward compatibility; test metrics are calculated only after the best validation checkpoint has been selected. Check per-class AP as well as F1, because aggregate scores can hide weak classes.


## 5. Use the trained checkpoint inside Visual Recognizer

The web app's standard OCR workflow does not require PyTorch. To enable optional detector suggestions:

1. Install a Torch and Torchvision build compatible with your local Python and hardware. Follow the current [PyTorch installation selector](https://pytorch.org/get-started/locally/).
2. Set the checkpoint path before starting the FastAPI app:

   ```powershell
   $env:VISUAL_RECOGNIZER_DETECTOR_WEIGHTS = "C:\\models\\best_model.pth"
   $env:VISUAL_RECOGNIZER_DETECTOR_DEVICE = "cpu"
   python -m uvicorn app.main:app --reload
   ```

   Use `cuda` for the device only when your Torch installation supports CUDA and the GPU is available. The default `auto` selects CUDA when available and CPU otherwise.

3. Upload or open a screenshot in Visual Recognizer and click **Suggest regions with trained detector**.
4. Review the proposed roles and confirm/correct them manually.

The endpoint is `POST /api/detect`. It maps detector boxes back onto existing OCR text lines. It never sets `role_confirmed`; model predictions cannot become ground-truth training labels without human review. If no checkpoint is configured or optional dependencies are missing, the app returns a clear 503 response and the normal OCR workflow remains available.

## Dataset limitations

- Training stops when the train or validation fold is empty. Collect more distinct posts instead of moving screenshots from one post into multiple folds.
- A few boxes per class are only enough to prove the pipeline runs, not to claim a reliable detector.
- Screenshots from the same post remain in one split when the source URL is available. If no URL exists, the exporter falls back to normalized caption/hashtags and then screenshot identity.
- RetinaNet in Torchvision uses the detection module, which the library documents as beta; pin your working Torch/Torchvision versions once you begin repeatable experiments.

## Classifier fine-tuning: Laya and Kev

The screenshot app exports separate decision-model bundles from **Saved dataset**:

- **Laya dataset** — `train.jsonl`, `validation.jsonl`, and `test.jsonl`.
- **Kev dataset** — `train.jsonl`, `calibration.jsonl`, and `development.jsonl`.

These bundles contain post/comment/thread text and reviewed labels, not screenshots. The app only exports examples whose comment/reply role is human-confirmed and whose sentiment, intent, and sarcasm labels are complete.

### Laya: one-command training and evaluation

Use a Kaggle GPU notebook or another CUDA machine. The free GPU quota and availability are controlled by Kaggle and can change.

1. Export **Laya dataset** from the local app.
2. Upload the ZIP and a ZIP of this repository as private Kaggle notebook inputs. The code archive is needed because this repository is private; do not put a GitHub token in a notebook.
3. Install Laya and check the GPU:

   ```python
   !python -m pip install laya

   import torch
   print("CUDA available:", torch.cuda.is_available())
   if not torch.cuda.is_available():
       raise RuntimeError("Enable a GPU accelerator in Kaggle Notebook settings.")
   ```

4. Run the helper from the repository root. Replace the input paths with the exact folders shown in Kaggle's **Input** panel:

   ```python
   import subprocess
   import sys
   from pathlib import Path

   repo_root = Path("/kaggle/input/visual-recognizer-source/Visual-Recongizer")
   bundle = Path("/kaggle/input/laya-comment-data/visual-recognizer-laya-training.zip")
   output = Path("/kaggle/working/laya-social-comments")

   subprocess.run([
       sys.executable, "training/run_laya_training.py",
       "--bundle", str(bundle),
       "--out", str(output),
       "--base", "multilingual",
       "--device", "cuda",
       "--epochs", "4",
       "--micro-batch", "2",
       "--grad-accum", "8",
       "--dry-run",
   ], cwd=repo_root, check=True)
   ```

5. Inspect the preflight output. If the partition counts and paths are correct, rerun the same cell without `--dry-run`. The helper:
   - validates ZIP members and all JSONL rows without extracting arbitrary archive paths;
   - checks label values, duplicate IDs, and post-level split leakage;
   - trains only on `train.jsonl`;
   - passes `validation.jsonl` to Laya's before/after evaluation;
   - runs `laya-evals` on the untouched `test.jsonl` after training.
6. Download `/kaggle/working/laya-social-comments/checkpoint/` and `test_report.json` from notebook output. Keep the checkpoint config and the report together.

The same helper runs locally if you have a compatible GPU and Laya installed:

```powershell
python -m pip install laya
python training/run_laya_training.py --bundle .\laya_training_bundle.zip --out .\runs\laya-social-comments --device cuda --base multilingual --dry-run
python training/run_laya_training.py --bundle .\laya_training_bundle.zip --out .\runs\laya-social-comments --device cuda --base multilingual
```

Start with a small micro-batch on a T4. If it runs out of memory, use `--micro-batch 1 --grad-accum 16`. A structurally valid split is not proof that the dataset is large or balanced enough; inspect the test report and category counts before trusting the model.

### Kev: manual free-GPU route

Kev's official repository provides a CLI that can run locally; Modal is an optional hosted convenience, not a requirement. For a free experiment on a Kaggle GPU, add the exported Kev ZIP as a private notebook input, clone or upload the official Kev source, and follow the current [Kev training guide](https://github.com/jaredpalmer/kev).

The small Kev-0.8B checkpoint is the practical starting point for a free GPU experiment. From the official Kev repository checkout, after installing its documented dependencies:

```bash
uv run python -m kev.train --data train.jsonl --base Qwen/Qwen3.5-0.8B-Base \
  --init_from jaredpalmer/kev-0.8b --epochs 2 --lr 2e-5 --batch 1 --accum 8 \
  --dtype bf16 --checkpointing 1 --device cuda --out runs/kev-social-comments

uv run python -m kev.benchmark --run runs/kev-social-comments \
  --data calibration.jsonl --out runs/kev-social-comments-calibration

uv run python -m kev.benchmark --run runs/kev-social-comments \
  --data development.jsonl --out runs/kev-social-comments-development
```

Use the exact train/calibration/development files from the Kev ZIP. Do not merge the calibration or development partitions into training, and do not run Kev's default state-level splitter over the already post-split files. Benchmark metrics are evidence about the fine-tuned model, not a guarantee that a small sample is production-ready.

**Zero-cost limits:** the local app can collect, label, validate, and package data without a GPU. Fine-tuning requires compatible compute; free notebook accelerators have quotas, may be unavailable, and can disconnect. A Kaggle upload/download step is still manual in this version. The Q9550/Radeon HD 7570 machine should not be used for full Laya or Kev fine-tuning.
