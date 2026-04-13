#!/usr/bin/env python3
"""DINOv3 inference runner.

Supports:
- Single-image feature extraction (--image)
- Directory batch feature extraction (--image-dir)
- RGB band raster composition (--r-band --g-band --b-band)

Outputs are written to --output-dir as .npy/.json/.csv artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
LVD_MEAN = (0.485, 0.456, 0.406)
LVD_STD = (0.229, 0.224, 0.225)
SAT_MEAN = (0.430, 0.411, 0.296)
SAT_STD = (0.213, 0.156, 0.143)


class UnlabeledImageDataset(Dataset):
    def __init__(self, image_paths: List[Path], transform: transforms.Compose):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        path = self.image_paths[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), str(path)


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


def collect_images(image_dir: Path) -> List[Path]:
    return sorted(
        p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def load_model(repo_dir: str, model_name: str, weights: str | None, device: str):
    kwargs = {"source": "local"}
    if weights:
        kwargs["weights"] = weights

    model = torch.hub.load(repo_dir, model_name, **kwargs)
    model.to(device)
    model.eval()
    return model


def forward_features(model, batch: torch.Tensor, pooling: str) -> torch.Tensor:
    feats = model.forward_features(batch)
    if pooling == "cls":
        emb = feats["x_norm_clstoken"]
    else:
        emb = feats["x_norm_patchtokens"].mean(dim=1)
    return emb


def _stretch_band_to_uint8(
    band: np.ndarray,
    scale_mode: str,
    low_pct: float,
    high_pct: float,
) -> np.ndarray:
    x = band.astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    if scale_mode == "sentinel":
        # Sentinel-2 L2A reflectance commonly lives in 0..10000.
        x = np.clip(x / 10000.0, 0.0, 1.0)
        return (x * 255.0).astype(np.uint8)

    # Auto mode: robust percentile stretch.
    lo = np.percentile(x, low_pct)
    hi = np.percentile(x, high_pct)
    if hi <= lo:
        hi = lo + 1.0
    x = (x - lo) / (hi - lo)
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def load_rgb_from_band_paths(
    r_band_path: Path,
    g_band_path: Path,
    b_band_path: Path,
    scale_mode: str,
    low_pct: float,
    high_pct: float,
) -> Image.Image:
    try:
        import rasterio
    except Exception as exc:  # pragma: no cover - runtime dependency guard
        raise SystemExit(
            "rasterio is required for --r-band/--g-band/--b-band mode. "
            "Install it with: pip install rasterio"
        ) from exc

    with rasterio.open(r_band_path) as src_r:
        r = src_r.read(1)
    with rasterio.open(g_band_path) as src_g:
        g = src_g.read(1)
    with rasterio.open(b_band_path) as src_b:
        b = src_b.read(1)

    if r.shape != g.shape or r.shape != b.shape:
        raise SystemExit(
            f"Band shapes must match. Got R{r.shape}, G{g.shape}, B{b.shape}."
        )

    r8 = _stretch_band_to_uint8(r, scale_mode, low_pct, high_pct)
    g8 = _stretch_band_to_uint8(g, scale_mode, low_pct, high_pct)
    b8 = _stretch_band_to_uint8(b, scale_mode, low_pct, high_pct)

    rgb = np.stack([r8, g8, b8], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def run_single_image(
    model,
    image: Image.Image,
    input_descriptor: str,
    transform: transforms.Compose,
    device: str,
    pooling: str,
    output_dir: Path,
):
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        emb = forward_features(model, tensor, pooling).cpu().numpy()

    np.save(output_dir / "embedding.npy", emb)
    summary = {
        "mode": "single_image",
        "input": input_descriptor,
        "pooling": pooling,
        "embedding_shape": list(emb.shape),
        "output_embedding": str(output_dir / "embedding.npy"),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def run_batch(
    model,
    image_paths: List[Path],
    transform: transforms.Compose,
    device: str,
    pooling: str,
    batch_size: int,
    num_workers: int,
    output_dir: Path,
):
    dataset = UnlabeledImageDataset(image_paths, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )

    all_embeddings: List[np.ndarray] = []
    all_paths: List[str] = []

    for images, paths in tqdm(loader, desc="Extracting embeddings"):
        images = images.to(device)
        with torch.inference_mode():
            emb = forward_features(model, images, pooling).cpu().numpy()
        all_embeddings.append(emb)
        all_paths.extend(list(paths))

    embeddings = np.concatenate(all_embeddings, axis=0) if all_embeddings else np.empty((0, 0))
    np.save(output_dir / "embeddings.npy", embeddings)

    with (output_dir / "image_paths.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "image_path"])
        for idx, path in enumerate(all_paths):
            writer.writerow([idx, path])

    summary = {
        "mode": "batch",
        "pooling": pooling,
        "num_images": len(all_paths),
        "embedding_shape": list(embeddings.shape),
        "output_embeddings": str(output_dir / "embeddings.npy"),
        "output_paths": str(output_dir / "image_paths.csv"),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="DINOv3 inference feature extractor")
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
    parser.add_argument(
        "--weights",
        default=None,
        help="Local weight path or URL. If omitted, torch.hub default is used.",
    )

    # Input mode A: standard image
    parser.add_argument("--image", default=None, help="Single image path")
    # Input mode B: directory of images
    parser.add_argument("--image-dir", default=None, help="Directory with images")
    # Input mode C: explicit RGB raster bands
    parser.add_argument("--r-band", default=None, help="Path to red band raster (e.g., Sentinel-2 B04)")
    parser.add_argument("--g-band", default=None, help="Path to green band raster (e.g., Sentinel-2 B03)")
    parser.add_argument("--b-band", default=None, help="Path to blue band raster (e.g., Sentinel-2 B02)")
    parser.add_argument(
        "--band-scale",
        choices=["auto", "sentinel"],
        default="sentinel",
        help="Scaling mode for band rasters before RGB composition",
    )
    parser.add_argument(
        "--band-low-percentile",
        type=float,
        default=2.0,
        help="Lower percentile for auto scaling (used when --band-scale auto)",
    )
    parser.add_argument(
        "--band-high-percentile",
        type=float,
        default=98.0,
        help="Upper percentile for auto scaling (used when --band-scale auto)",
    )

    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--pooling", choices=["cls", "avg_patch"], default="cls")
    parser.add_argument("--profile", choices=["lvd", "sat"], default="lvd")
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return parser.parse_args()


def main():
    args = parse_args()

    image_mode = bool(args.image)
    image_dir_mode = bool(args.image_dir)
    band_mode = bool(args.r_band) or bool(args.g_band) or bool(args.b_band)

    if band_mode and not (args.r_band and args.g_band and args.b_band):
        raise SystemExit("When using band mode, provide all of --r-band, --g-band, --b-band.")

    selected_modes = sum([image_mode, image_dir_mode, bool(args.r_band and args.g_band and args.b_band)])
    if selected_modes != 1:
        raise SystemExit(
            "Provide exactly one input mode: --image OR --image-dir OR --r-band/--g-band/--b-band"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device)
    transform = build_transform(args.image_size, args.profile)

    model = load_model(args.repo_dir, args.model, args.weights, device)

    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            raise SystemExit(f"Image not found: {image_path}")
        image = Image.open(image_path).convert("RGB")
        run_single_image(
            model,
            image=image,
            input_descriptor=str(image_path),
            transform=transform,
            device=device,
            pooling=args.pooling,
            output_dir=output_dir,
        )
    elif args.r_band and args.g_band and args.b_band:
        r_band = Path(args.r_band)
        g_band = Path(args.g_band)
        b_band = Path(args.b_band)
        for p in [r_band, g_band, b_band]:
            if not p.exists():
                raise SystemExit(f"Band file not found: {p}")

        rgb_image = load_rgb_from_band_paths(
            r_band_path=r_band,
            g_band_path=g_band,
            b_band_path=b_band,
            scale_mode=args.band_scale,
            low_pct=args.band_low_percentile,
            high_pct=args.band_high_percentile,
        )

        descriptor = f"bands(R={r_band}, G={g_band}, B={b_band})"
        run_single_image(
            model,
            image=rgb_image,
            input_descriptor=descriptor,
            transform=transform,
            device=device,
            pooling=args.pooling,
            output_dir=output_dir,
        )
    else:
        image_dir = Path(args.image_dir)
        if not image_dir.exists():
            raise SystemExit(f"Image dir not found: {image_dir}")
        image_paths = collect_images(image_dir)
        if not image_paths:
            raise SystemExit(f"No supported image files found in {image_dir}")
        run_batch(
            model,
            image_paths,
            transform,
            device,
            args.pooling,
            args.batch_size,
            args.num_workers,
            output_dir,
        )

    meta = {
        "repo_dir": str(Path(args.repo_dir).resolve()),
        "model": args.model,
        "weights": args.weights,
        "device": device,
        "pooling": args.pooling,
        "profile": args.profile,
        "image_size": args.image_size,
        "band_scale": args.band_scale,
        "band_low_percentile": args.band_low_percentile,
        "band_high_percentile": args.band_high_percentile,
    }
    (output_dir / "run_config.json").write_text(json.dumps(meta, indent=2))
    print(f"Done. Outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
