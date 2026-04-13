#!/usr/bin/env python3
"""Evaluate DINOv3 embeddings with k-NN on an ImageFolder train/val split.

Metrics reported:
- Top-1 accuracy
- Top-5 accuracy
- Macro-F1
- Balanced accuracy
- Per-class precision/recall/F1/support
- Confusion matrix
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

LVD_MEAN = (0.485, 0.456, 0.406)
LVD_STD = (0.229, 0.224, 0.225)
SAT_MEAN = (0.430, 0.411, 0.296)
SAT_STD = (0.213, 0.156, 0.143)


def pick_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_transform(image_size: int, profile: str) -> transforms.Compose:
    if profile == "sat":
        mean, std = SAT_MEAN, SAT_STD
    else:
        mean, std = LVD_MEAN, LVD_STD

    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def load_model(repo_dir: str, model_name: str, weights: str | None, device: str):
    kwargs = {"source": "local"}
    if weights:
        kwargs["weights"] = weights
    model = torch.hub.load(repo_dir, model_name, **kwargs)
    model.to(device)
    model.eval()
    return model


def extract_embeddings(
    model,
    dataset: datasets.ImageFolder,
    device: str,
    pooling: str,
    batch_size: int,
    num_workers: int,
) -> Tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )

    embs: List[np.ndarray] = []
    labels: List[np.ndarray] = []

    for images, y in tqdm(loader, desc="Extracting embeddings"):
        images = images.to(device)
        with torch.inference_mode():
            feats = model.forward_features(images)
            if pooling == "cls":
                out = feats["x_norm_clstoken"]
            else:
                out = feats["x_norm_patchtokens"].mean(dim=1)
        embs.append(out.cpu().numpy())
        labels.append(y.numpy())

    x = np.concatenate(embs, axis=0)
    y = np.concatenate(labels, axis=0)
    return x, y


def l2_normalize(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / denom


def topk_accuracy_from_proba(y_true: np.ndarray, proba: np.ndarray, k: int) -> float:
    k = min(k, proba.shape[1])
    topk = np.argpartition(-proba, kth=k - 1, axis=1)[:, :k]
    hits = np.array([yt in row for yt, row in zip(y_true, topk)], dtype=np.float32)
    return float(hits.mean())


def parse_args():
    parser = argparse.ArgumentParser(description="k-NN evaluation for DINOv3 inference embeddings")
    parser.add_argument("--repo-dir", default=".", help="Path to local DINOv3 repo")
    parser.add_argument(
        "--model",
        default="dinov3_vitl16",
        choices=[
            "dinov3_vits16",
            "dinov3_vits16plus",
            "dinov3_vitb16",
            "dinov3_vitl16",
            "dinov3_vitl16plus",
            "dinov3_vith16plus",
            "dinov3_vit7b16",
            "dinov3_convnext_tiny",
            "dinov3_convnext_small",
            "dinov3_convnext_base",
            "dinov3_convnext_large",
        ],
    )
    parser.add_argument("--weights", default=None, help="Local weight path or URL")
    parser.add_argument("--train-dir", required=True, help="ImageFolder train directory")
    parser.add_argument("--val-dir", required=True, help="ImageFolder val directory")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--pooling", choices=["cls", "avg_patch"], default="cls")
    parser.add_argument("--profile", choices=["lvd", "sat"], default="lvd")
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return parser.parse_args()


def main():
    args = parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dir = Path(args.train_dir)
    val_dir = Path(args.val_dir)
    if not train_dir.exists() or not val_dir.exists():
        raise SystemExit("Both --train-dir and --val-dir must exist")

    device = pick_device(args.device)
    transform = build_transform(args.image_size, args.profile)

    train_ds = datasets.ImageFolder(train_dir, transform=transform)
    val_ds = datasets.ImageFolder(val_dir, transform=transform)

    if train_ds.classes != val_ds.classes:
        raise SystemExit("Train/val class names differ. Keep identical class folder names.")

    model = load_model(args.repo_dir, args.model, args.weights, device)

    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)} | Classes: {len(train_ds.classes)}")
    print(f"Device: {device}")

    x_train, y_train = extract_embeddings(
        model, train_ds, device, args.pooling, args.batch_size, args.num_workers
    )
    x_val, y_val = extract_embeddings(
        model, val_ds, device, args.pooling, args.batch_size, args.num_workers
    )

    x_train = l2_normalize(x_train)
    x_val = l2_normalize(x_val)

    np.save(out_dir / "train_embeddings.npy", x_train)
    np.save(out_dir / "train_labels.npy", y_train)
    np.save(out_dir / "val_embeddings.npy", x_val)
    np.save(out_dir / "val_labels.npy", y_val)

    clf = KNeighborsClassifier(
        n_neighbors=args.k,
        metric="cosine",
        weights="distance",
        n_jobs=-1,
    )
    clf.fit(x_train, y_train)

    y_pred = clf.predict(x_val)
    proba = clf.predict_proba(x_val)

    top1 = float(accuracy_score(y_val, y_pred))
    top5 = topk_accuracy_from_proba(y_val, proba, k=5)
    macro_f1 = float(f1_score(y_val, y_pred, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_val, y_pred))

    report = classification_report(
        y_val,
        y_pred,
        target_names=train_ds.classes,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(y_val, y_pred, labels=list(range(len(train_ds.classes))))

    per_class_df = pd.DataFrame(report).T
    per_class_df.to_csv(out_dir / "per_class_report.csv", index=True)

    cm_df = pd.DataFrame(cm, index=train_ds.classes, columns=train_ds.classes)
    cm_df.to_csv(out_dir / "confusion_matrix.csv", index=True)
    np.save(out_dir / "confusion_matrix.npy", cm)

    val_paths = [p for p, _ in val_ds.samples]
    top5_idx = np.argsort(-proba, axis=1)[:, : min(5, proba.shape[1])]
    top5_names = [[train_ds.classes[i] for i in row] for row in top5_idx]
    pred_df = pd.DataFrame(
        {
            "path": val_paths,
            "true_idx": y_val,
            "pred_idx": y_pred,
            "true_class": [train_ds.classes[i] for i in y_val],
            "pred_class": [train_ds.classes[i] for i in y_pred],
            "correct_top1": y_val == y_pred,
            "top5_classes": ["|".join(x) for x in top5_names],
        }
    )
    pred_df.to_csv(out_dir / "val_predictions.csv", index=False)

    metrics = {
        "top1_accuracy": top1,
        "top5_accuracy": top5,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "num_train_samples": int(len(train_ds)),
        "num_val_samples": int(len(val_ds)),
        "num_classes": int(len(train_ds.classes)),
        "k": int(args.k),
        "model": args.model,
        "weights": args.weights,
        "pooling": args.pooling,
        "profile": args.profile,
        "device": device,
        "image_size": int(args.image_size),
        "train_dir": str(train_dir.resolve()),
        "val_dir": str(val_dir.resolve()),
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("\nEvaluation complete")
    print(json.dumps(metrics, indent=2))
    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
