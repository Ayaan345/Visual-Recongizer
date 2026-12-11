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

The reported precision, recall and F1 use a fixed IoU threshold and score threshold. They are **not COCO mAP**. Check per-class metrics; a high aggregate score can hide a weak class.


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
