"""End-to-end transfer learning pipeline for the ResNet18 eye-state classifier.

Features:
- Automatically downloads and inspects the public Hugging Face dataset
  `MichalMlodawski/closed-open-eyes` (no login required).
- Extracts padded square eye ROIs matching `core/landmarks.py::crop_eye_roi` so
  training samples match live MediaPipe Face Mesh webcam crops.
- Builds a clean, balanced, face-level stratified train/val/test split (no face
  leakage across splits; ~4,800 eye images on CPU, larger split on CUDA/MPS).
- Fine-tunes pretrained ImageNet ResNet18 (`layer3`, `layer4`, and `fc`) with
  data augmentation, AdamW, and CosineAnnealingLR.
- Saves the best checkpoint to `weights/resnet18_eye.pth` and writes evaluation
  metrics JSON, confusion matrix PNG, and sample test eye images under `outputs/`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from config import DEFAULT_EYE_WEIGHTS_PATH, OUTPUTS_DIR
from models.eye_classifier import CLASS_CLOSED, CLASS_NAMES, CLASS_OPEN, EyeStateResNet


DEFAULT_HF_DATASET = "MichalMlodawski/closed-open-eyes"


def detect_device(force_cpu: bool = False) -> torch.device:
    """Auto-detect CUDA, Apple MPS, or CPU."""
    if not force_cpu:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


def _canonicalize_label(raw_label: Any) -> Optional[str]:
    """Map raw dataset label values to canonical 'closed' or 'open'."""
    if isinstance(raw_label, str):
        low = raw_label.strip().lower()
        if "closed" in low or low in ("0", "sleep", "drowsy"):
            return "closed"
        if "open" in low or low in ("1", "awake", "alert"):
            return "open"
        return None
    if isinstance(raw_label, (int, np.integer)):
        if int(raw_label) == 0:
            return "closed"
        if int(raw_label) == 1:
            return "open"
    return None


def _extract_pil_image(row: Dict[str, Any], image_col: str) -> Optional[Image.Image]:
    val = row[image_col]
    if isinstance(val, Image.Image):
        return val.convert("RGB")
    if isinstance(val, dict):
        for nested in val.values():
            if isinstance(nested, Image.Image):
                return nested.convert("RGB")
    return None


def _crop_eye_bbox_square(
    pil_img: Image.Image,
    bbox_xywh: List[float],
    padding_ratio: float = 0.35,
    min_size: int = 8,
) -> Optional[Image.Image]:
    """Crop a padded square eye ROI from a [x, y, w, h] bounding box."""
    if not isinstance(bbox_xywh, (list, tuple)) or len(bbox_xywh) != 4:
        return None

    x, y, bw, bh = (float(v) for v in bbox_xywh)
    if bw < 4.0 or bh < 4.0:
        return None

    img_w, img_h = pil_img.size
    side = max(bw, bh) * (1.0 + 2.0 * max(0.0, padding_ratio))
    if side < min_size:
        return None

    cx = x + 0.5 * bw
    cy = y + 0.5 * bh
    half = 0.5 * side

    x1 = max(0, int(np.floor(cx - half)))
    y1 = max(0, int(np.floor(cy - half)))
    x2 = min(img_w, int(np.ceil(cx + half)))
    y2 = min(img_h, int(np.ceil(cy + half)))

    if (x2 - x1) < min_size or (y2 - y1) < min_size:
        return None
    return pil_img.crop((x1, y1, x2, y2))


def inspect_hf_schema(split) -> Dict[str, Any]:
    """Automatically inspect columns, image container, eye boxes, and label names."""
    columns = list(split.column_names)
    features = split.features
    sample = split[0]

    image_col = None
    for col in columns:
        val = sample[col]
        if isinstance(val, Image.Image):
            image_col = col
            break
        if isinstance(val, dict) and any(isinstance(v, Image.Image) for v in val.values()):
            image_col = col
            break
    if image_col is None:
        raise RuntimeError(f"Could not locate an image column in dataset columns: {columns}")

    label_col = None
    for candidate in ("Label", "label", "state", "class", "target"):
        if candidate in columns:
            label_col = candidate
            break
    if label_col is None:
        raise RuntimeError(f"Could not locate a label column in dataset columns: {columns}")

    bbox_cols = [
        col
        for col in columns
        if "eye" in col.lower() and isinstance(sample[col], (list, tuple)) and len(sample[col]) == 4
    ]

    return {
        "columns": columns,
        "features": {k: str(v) for k, v in features.items()},
        "image_col": image_col,
        "label_col": label_col,
        "bbox_cols": bbox_cols,
    }


def prepare_hf_eye_dataset(
    dataset_name: str,
    data_dir: Path,
    target_eye_images: int,
    seed: int = 42,
    padding_ratio: float = 0.35,
    rebuild: bool = False,
    sample_test_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Download/inspect HF dataset and build balanced train/val/test eye ROI splits."""
    manifest_path = data_dir / "dataset_manifest.json"
    splits_ready = all(
        (data_dir / sp / cls).is_dir() and any((data_dir / sp / cls).glob("*.jpg"))
        for sp in ("train", "val", "test")
        for cls in CLASS_NAMES
    )
    if splits_ready and manifest_path.is_file() and not rebuild:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("target_eye_images") == target_eye_images:
            print(f"Reusing prepared balanced dataset at '{data_dir}' ({manifest['counts']}).")
            return manifest

    from datasets import load_dataset

    print(f"Loading Hugging Face dataset '{dataset_name}'...")
    ds_dict = load_dataset(dataset_name)
    split_name = "train" if "train" in ds_dict else list(ds_dict.keys())[0]
    raw_split = ds_dict[split_name]

    schema = inspect_hf_schema(raw_split)
    label_col = schema["label_col"]
    image_col = schema["image_col"]
    bbox_cols = schema["bbox_cols"]
    print(f"Dataset split='{split_name}' rows={len(raw_split)}")
    print(f"Detected schema -> image_col={image_col!r}, label_col={label_col!r}, bbox_cols={bbox_cols}")

    all_labels = raw_split[label_col]
    raw_label_counts = Counter(all_labels)
    print(f"Raw label distribution: {dict(raw_label_counts)}")

    closed_indices: List[int] = []
    open_indices: List[int] = []
    for idx, raw_lbl in enumerate(all_labels):
        canon = _canonicalize_label(raw_lbl)
        if canon == "closed":
            closed_indices.append(idx)
        elif canon == "open":
            open_indices.append(idx)

    rng = random.Random(seed)
    rng.shuffle(closed_indices)
    rng.shuffle(open_indices)

    eyes_per_row = max(1, len(bbox_cols))
    # Request a modest buffer of rows per class in case any bbox is degenerate
    needed_rows_per_class = max(50, int(np.ceil((target_eye_images / 2.0) / eyes_per_row)))
    buffer_rows_per_class = min(
        len(closed_indices),
        len(open_indices),
        int(needed_rows_per_class * 1.15) + 20,
    )
    print(
        f"Building balanced split targeting ~{target_eye_images} eye images "
        f"({needed_rows_per_class} faces/class, {eyes_per_row} eye ROIs/face)..."
    )

    if data_dir.exists():
        shutil.rmtree(data_dir)
    for sp in ("train", "val", "test"):
        for cls in CLASS_NAMES:
            (data_dir / sp / cls).mkdir(parents=True, exist_ok=True)

    if sample_test_dir is not None:
        if sample_test_dir.exists():
            shutil.rmtree(sample_test_dir)
        for cls in CLASS_NAMES:
            (sample_test_dir / cls).mkdir(parents=True, exist_ok=True)

    counts: Dict[str, Dict[str, int]] = {
        sp: {cls: 0 for cls in CLASS_NAMES} for sp in ("train", "val", "test")
    }
    sample_saved = {cls: 0 for cls in CLASS_NAMES}
    max_samples_per_class = 12

    # Face-level 70% train / 15% val / 15% test split prevents identity/frame leakage
    n_train_rows = int(needed_rows_per_class * 0.70)
    n_val_rows = int(needed_rows_per_class * 0.15)
    n_test_rows = needed_rows_per_class - n_train_rows - n_val_rows

    for cls_name, idx_pool in (("closed", closed_indices), ("open", open_indices)):
        valid_faces = 0
        for row_idx in idx_pool[:buffer_rows_per_class]:
            if valid_faces >= needed_rows_per_class:
                break

            row = raw_split[row_idx]
            pil_img = _extract_pil_image(row, image_col)
            if pil_img is None:
                continue

            crops: List[Tuple[str, Image.Image]] = []
            if bbox_cols:
                for bcol in bbox_cols:
                    crop = _crop_eye_bbox_square(pil_img, row[bcol], padding_ratio=padding_ratio)
                    if crop is not None:
                        tag = "L" if "left" in bcol.lower() else "R"
                        crops.append((tag, crop))
            else:
                crops.append(("F", pil_img))

            if not crops:
                continue

            if valid_faces < n_train_rows:
                target_split = "train"
            elif valid_faces < n_train_rows + n_val_rows:
                target_split = "val"
            else:
                target_split = "test"

            for tag, crop in crops:
                fname = f"{cls_name}_{row_idx}_{tag}.jpg"
                out_file = data_dir / target_split / cls_name / fname
                crop.save(out_file, format="JPEG", quality=92)
                counts[target_split][cls_name] += 1

                if (
                    target_split == "test"
                    and sample_test_dir is not None
                    and sample_saved[cls_name] < max_samples_per_class
                ):
                    crop.save(sample_test_dir / cls_name / fname, format="JPEG", quality=95)
                    sample_saved[cls_name] += 1

            valid_faces += 1

    manifest = {
        "dataset_name": dataset_name,
        "schema": schema,
        "raw_label_counts": {str(k): int(v) for k, v in raw_label_counts.items()},
        "target_eye_images": target_eye_images,
        "counts": counts,
        "total_eye_images": sum(sum(c.values()) for c in counts.values()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared eye ROI dataset at '{data_dir}': {counts} (total={manifest['total_eye_images']})")
    return manifest


def build_transforms(img_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=12),
            transforms.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.92, 1.08)),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, eval_tf


def load_dataloaders(
    data_dir: Path,
    img_size: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    train_tf, eval_tf = build_transforms(img_size)
    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_tf)

    if tuple(train_ds.classes) != CLASS_NAMES:
        raise RuntimeError(f"Expected ImageFolder classes {CLASS_NAMES}, got {train_ds.classes}")

    test_dir = data_dir / "test"
    test_loader: Optional[DataLoader] = None
    if test_dir.is_dir():
        test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def build_synthetic_dataloaders(
    img_size: int,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Generate small synthetic tensors for fast smoke-testing without network/dataset."""
    train_x = torch.randn(16, 3, img_size, img_size)
    train_y = torch.randint(0, 2, (16,))
    val_x = torch.randn(8, 3, img_size, img_size)
    val_y = torch.randint(0, 2, (8,))
    test_x = torch.randn(8, 3, img_size, img_size)
    test_y = torch.randint(0, 2, (8,))
    return (
        DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True),
        DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size, shuffle=False),
        DataLoader(TensorDataset(test_x, test_y), batch_size=batch_size, shuffle=False),
    )


def configure_transfer_learning(model: EyeStateResNet, freeze_early_layers: bool) -> List[Dict[str, Any]]:
    """Optionally freeze stem + layer1 + layer2 and use differential learning rates."""
    if freeze_early_layers:
        for name, param in model.backbone.named_parameters():
            if name.startswith(("conv1", "bn1", "layer1", "layer2")):
                param.requires_grad = False

    head_params = list(model.backbone.fc.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [
        p for p in model.backbone.parameters() if p.requires_grad and id(p) not in head_ids
    ]

    groups: List[Dict[str, Any]] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr_mult": 0.25})
    groups.append({"params": head_params, "lr_mult": 1.0})
    return groups


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Compute accuracy, precision, recall, F1 (closed=positive class), and 2x2 confusion matrix."""
    cm = np.zeros((2, 2), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    # Positive class = CLASS_CLOSED (0) for drowsiness detection sensitivity
    tp = int(cm[CLASS_CLOSED, CLASS_CLOSED])
    fn = int(cm[CLASS_CLOSED, CLASS_OPEN])
    fp = int(cm[CLASS_OPEN, CLASS_CLOSED])
    tn = int(cm[CLASS_OPEN, CLASS_OPEN])
    total = max(1, tp + tn + fp + fn)

    accuracy = (tp + tn) / total
    precision_closed = tp / max(1, tp + fp)
    recall_closed = tp / max(1, tp + fn)
    f1_closed = (
        2.0 * precision_closed * recall_closed / max(1e-12, precision_closed + recall_closed)
    )

    precision_open = tn / max(1, tn + fn)
    recall_open = tn / max(1, tn + fp)
    f1_open = 2.0 * precision_open * recall_open / max(1e-12, precision_open + recall_open)

    return {
        "accuracy": float(accuracy),
        "precision_closed": float(precision_closed),
        "recall_closed": float(recall_closed),
        "f1_closed": float(f1_closed),
        "macro_precision": float(0.5 * (precision_closed + precision_open)),
        "macro_recall": float(0.5 * (recall_closed + recall_open)),
        "macro_f1": float(0.5 * (f1_closed + f1_open)),
        "confusion_matrix": cm.tolist(),
        "support": {"closed": int(tp + fn), "open": int(tn + fp), "total": int(tp + tn + fp + fn)},
    }


def save_confusion_matrix_plot(
    cm_list: List[List[int]],
    output_path: Path,
    accuracy: float,
    f1_closed: float,
) -> Path:
    """Render and save a clean confusion matrix PNG."""
    cm = np.asarray(cm_list, dtype=np.int64)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=140)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = ["Closed (0)", "Open (1)"]
    ax.set(
        xticks=np.arange(2),
        yticks=np.arange(2),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=f"ResNet18 Eye Classifier Test Confusion Matrix\nAcc={accuracy * 100:.2f}% | F1(closed)={f1_closed * 100:.2f}%",
    )

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    row_sums = cm.sum(axis=1, keepdims=True)
    for i in range(2):
        for j in range(2):
            pct = 100.0 * cm[i, j] / max(1, row_sums[i, 0])
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, Any]]:
    model.eval()
    total_loss = 0.0
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * images.size(0)
            preds = logits.argmax(dim=1)
            all_true.append(labels.cpu().numpy())
            all_pred.append(preds.cpu().numpy())

    y_true = np.concatenate(all_true) if all_true else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_pred) if all_pred else np.array([], dtype=np.int64)
    avg_loss = total_loss / max(1, len(y_true))
    metrics = compute_classification_metrics(y_true, y_pred)
    metrics["loss"] = float(avg_loss)
    return avg_loss, metrics


def train(args: argparse.Namespace) -> Path:
    t_start = time.time()
    device = detect_device(force_cpu=args.cpu)
    is_gpu = device.type in ("cuda", "mps")
    print(f"Using compute device: {device} (gpu={is_gpu})")

    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    dataset_manifest: Optional[Dict[str, Any]] = None

    if args.synthetic_smoke_test:
        train_loader, val_loader, test_loader = build_synthetic_dataloaders(
            args.img_size, args.batch_size
        )
    else:
        data_dir = Path(args.data_dir)
        target_images = (
            args.max_images
            if args.max_images is not None
            else (16000 if is_gpu else 4800)
        )
        if not args.skip_hf_download:
            dataset_manifest = prepare_hf_eye_dataset(
                dataset_name=args.hf_dataset,
                data_dir=data_dir,
                target_eye_images=target_images,
                seed=args.seed,
                rebuild=args.rebuild_data,
                sample_test_dir=outputs_dir / "sample_test_eyes",
            )
        elif not data_dir.is_dir():
            raise FileNotFoundError(f"Dataset directory '{data_dir}' does not exist.")

        train_loader, val_loader, test_loader = load_dataloaders(
            data_dir=data_dir,
            img_size=args.img_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

    use_pretrained = args.pretrained and not args.synthetic_smoke_test
    model = EyeStateResNet(num_classes=2, pretrained=use_pretrained).to(device)
    param_groups = configure_transfer_learning(model, freeze_early_layers=args.freeze_early)
    for g in param_groups:
        g["lr"] = args.lr * g.pop("lr_mult")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model: EyeStateResNet (pretrained={use_pretrained}) | "
        f"trainable={trainable_params:,} / {total_params:,} params"
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.02)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=1e-6
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0
    best_val_metrics: Dict[str, Any] = {}
    history: List[Dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            seen += int(labels.size(0))

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device)
        val_acc = val_metrics["accuracy"]
        elapsed = time.time() - ep_start

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_acc": float(val_acc),
                "val_f1_closed": float(val_metrics["f1_closed"]),
                "epoch_sec": float(elapsed),
            }
        )
        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] ({elapsed:.1f}s) "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"val_acc={val_acc * 100.0:.2f}%  val_f1={val_metrics['f1_closed'] * 100.0:.2f}%"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_val_metrics = val_metrics
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_size": [int(args.img_size), int(args.img_size)],
                    "class_names": list(CLASS_NAMES),
                    "val_acc": float(best_val_acc),
                },
                output_path,
            )

    # Reload best weights and evaluate on held-out test set
    best_ckpt = torch.load(output_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_metrics: Optional[Dict[str, Any]] = None
    if test_loader is not None:
        _, test_metrics = evaluate(model, test_loader, criterion, device)
        print(
            "TEST RESULTS -> "
            f"Acc={test_metrics['accuracy'] * 100.0:.2f}% | "
            f"Precision(closed)={test_metrics['precision_closed'] * 100.0:.2f}% | "
            f"Recall(closed)={test_metrics['recall_closed'] * 100.0:.2f}% | "
            f"F1(closed)={test_metrics['f1_closed'] * 100.0:.2f}% | "
            f"CM={test_metrics['confusion_matrix']}"
        )

        if not args.synthetic_smoke_test:
            cm_path = save_confusion_matrix_plot(
                cm_list=test_metrics["confusion_matrix"],
                output_path=outputs_dir / "confusion_matrix.png",
                accuracy=test_metrics["accuracy"],
                f1_closed=test_metrics["f1_closed"],
            )
            print(f"Saved confusion matrix plot to {cm_path}")

    if not args.synthetic_smoke_test:
        eval_report = {
            "device": str(device),
            "checkpoint_path": str(output_path),
            "img_size": int(args.img_size),
            "epochs": int(args.epochs),
            "pretrained": bool(use_pretrained),
            "freeze_early_layers": bool(args.freeze_early),
            "training_time_sec": round(time.time() - t_start, 2),
            "dataset": dataset_manifest,
            "best_val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "history": history,
        }
        metrics_path = outputs_dir / "eval_metrics.json"
        metrics_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
        print(f"Saved evaluation metrics to {metrics_path}")

    print(f"Saved best checkpoint (val_acc={best_val_acc * 100.0:.2f}%) to {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download HF closed-open-eyes dataset and train ResNet18 eye classifier."
    )
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=DEFAULT_HF_DATASET,
        help="Hugging Face dataset identifier.",
    )
    parser.add_argument(
        "--skip-hf-download",
        action="store_true",
        help="Train directly from an existing local --data-dir instead of HF Hub.",
    )
    parser.add_argument(
        "--rebuild-data",
        action="store_true",
        help="Force rebuilding the balanced eye ROI dataset on disk.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Total balanced eye ROI images (defaults to 4800 on CPU, 16000 on GPU).",
    )
    parser.add_argument("--data-dir", type=str, default="data/eyes", help="Prepared dataset directory.")
    parser.add_argument("--outputs-dir", type=str, default=str(OUTPUTS_DIR), help="Metrics & plot output directory.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_EYE_WEIGHTS_PATH), help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=6, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Base learning rate for classification head.")
    parser.add_argument("--img-size", type=int, default=64, help="Square input resolution for eye ROIs.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified split.")
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use pretrained ImageNet ResNet18 weights (default: True).",
    )
    parser.add_argument(
        "--freeze-early",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze conv1/bn1/layer1/layer2 and fine-tune layer3/layer4/fc (default: True).",
    )
    parser.add_argument("--cpu", action="store_true", help="Force training on CPU.")
    parser.add_argument(
        "--synthetic-smoke-test",
        action="store_true",
        help="Run a quick synthetic training loop without network or dataset.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
