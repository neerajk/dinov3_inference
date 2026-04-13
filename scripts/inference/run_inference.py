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
from typing import Dict, List, Tuple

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
    fixed_bounds: Tuple[float, float] | None = None,
) -> np.ndarray:
    x = band.astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    if scale_mode == "sentinel":
        # Sentinel-2 L2A reflectance commonly lives in 0..10000.
        x = np.clip(x / 10000.0, 0.0, 1.0)
        return (x * 255.0).astype(np.uint8)

    # Auto mode: robust percentile stretch.
    if fixed_bounds is None:
        lo = np.percentile(x, low_pct)
        hi = np.percentile(x, high_pct)
    else:
        lo, hi = fixed_bounds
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


def _compute_tile_origins(length: int, tile_size: int, tile_stride: int) -> List[int]:
    if tile_size <= 0 or tile_stride <= 0:
        raise SystemExit("--tile-size and --tile-stride must be > 0")
    if length <= tile_size:
        return [0]

    starts = list(range(0, max(length - tile_size + 1, 1), tile_stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def _parse_mosaic_dims(raw: str) -> List[int]:
    dims: List[int] = []
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        try:
            val = int(tok)
        except ValueError as exc:
            raise SystemExit(f"Invalid --mosaic-dims value: {raw}") from exc
        if val < 0:
            raise SystemExit("--mosaic-dims must contain non-negative integers")
        dims.append(val)
    if not dims:
        raise SystemExit("--mosaic-dims must contain at least one dimension index")
    return dims


def _resolve_auto_bounds_from_sample(
    src,
    low_pct: float,
    high_pct: float,
    max_side: int = 1024,
) -> Tuple[float, float]:
    try:
        from rasterio.enums import Resampling
    except Exception as exc:  # pragma: no cover - runtime dependency guard
        raise SystemExit(
            "rasterio is required for tiled band inference. Install it with: pip install rasterio"
        ) from exc

    scale = max(src.height / max_side, src.width / max_side, 1.0)
    out_h = max(1, int(round(src.height / scale)))
    out_w = max(1, int(round(src.width / scale)))
    sample = src.read(
        1,
        out_shape=(out_h, out_w),
        resampling=Resampling.nearest,
    )
    sample = np.nan_to_num(sample.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.percentile(sample, low_pct))
    hi = float(np.percentile(sample, high_pct))
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def run_tiled_band_scene(
    model,
    r_band_path: Path,
    g_band_path: Path,
    b_band_path: Path,
    scale_mode: str,
    low_pct: float,
    high_pct: float,
    tile_size: int,
    tile_stride: int,
    batch_size: int,
    device: str,
    pooling: str,
    profile: str,
    output_dir: Path,
    mosaic_dims: List[int],
    mosaic_filename: str,
):
    try:
        import rasterio
        from rasterio.windows import Window
    except Exception as exc:  # pragma: no cover - runtime dependency guard
        raise SystemExit(
            "rasterio is required for tiled band inference. Install it with: pip install rasterio"
        ) from exc

    mean = SAT_MEAN if profile == "sat" else LVD_MEAN
    std = SAT_STD if profile == "sat" else LVD_STD
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    with rasterio.open(r_band_path) as src_r, rasterio.open(g_band_path) as src_g, rasterio.open(
        b_band_path
    ) as src_b:
        if (src_r.width, src_r.height) != (src_g.width, src_g.height) or (
            src_r.width,
            src_r.height,
        ) != (src_b.width, src_b.height):
            raise SystemExit(
                "Band rasters must have matching dimensions "
                f"(R={src_r.width}x{src_r.height}, G={src_g.width}x{src_g.height}, "
                f"B={src_b.width}x{src_b.height})"
            )

        width, height = src_r.width, src_r.height
        x_starts = _compute_tile_origins(width, tile_size, tile_stride)
        y_starts = _compute_tile_origins(height, tile_size, tile_stride)
        num_cols = len(x_starts)
        num_rows = len(y_starts)
        total_tiles = num_rows * num_cols

        auto_bounds: Dict[str, Tuple[float, float]] | None = None
        if scale_mode == "auto":
            print("Estimating global percentile bounds for auto scaling...")
            auto_bounds = {
                "r": _resolve_auto_bounds_from_sample(src_r, low_pct, high_pct),
                "g": _resolve_auto_bounds_from_sample(src_g, low_pct, high_pct),
                "b": _resolve_auto_bounds_from_sample(src_b, low_pct, high_pct),
            }

        tile_records: List[Tuple[int, int, int, int, int, int]] = []
        for row_idx, y0 in enumerate(y_starts):
            h = min(tile_size, height - y0)
            for col_idx, x0 in enumerate(x_starts):
                w = min(tile_size, width - x0)
                tile_records.append((row_idx, col_idx, x0, y0, w, h))

        all_embeddings: List[np.ndarray] = []
        csv_rows: List[List[int]] = []
        dim_accum: Dict[int, np.ndarray] = {}
        counts = np.zeros((height, width), dtype=np.float32)
        for d in mosaic_dims:
            dim_accum[d] = np.zeros((height, width), dtype=np.float32)

        with tqdm(total=total_tiles, desc="Tiled inference") as pbar:
            for start in range(0, total_tiles, batch_size):
                chunk = tile_records[start : start + batch_size]
                tensors: List[torch.Tensor] = []

                for row_idx, col_idx, x0, y0, w, h in chunk:
                    window = Window(x0, y0, w, h)
                    r = src_r.read(1, window=window)
                    g = src_g.read(1, window=window)
                    b = src_b.read(1, window=window)

                    r8 = _stretch_band_to_uint8(
                        r,
                        scale_mode=scale_mode,
                        low_pct=low_pct,
                        high_pct=high_pct,
                        fixed_bounds=(auto_bounds["r"] if auto_bounds is not None else None),
                    )
                    g8 = _stretch_band_to_uint8(
                        g,
                        scale_mode=scale_mode,
                        low_pct=low_pct,
                        high_pct=high_pct,
                        fixed_bounds=(auto_bounds["g"] if auto_bounds is not None else None),
                    )
                    b8 = _stretch_band_to_uint8(
                        b,
                        scale_mode=scale_mode,
                        low_pct=low_pct,
                        high_pct=high_pct,
                        fixed_bounds=(auto_bounds["b"] if auto_bounds is not None else None),
                    )

                    rgb = np.stack([r8, g8, b8], axis=0).astype(np.float32) / 255.0
                    t = torch.from_numpy(rgb)
                    t = (t - mean_t) / std_t

                    if h != tile_size or w != tile_size:
                        padded = torch.zeros((3, tile_size, tile_size), dtype=torch.float32)
                        padded[:, :h, :w] = t
                        t = padded

                    tensors.append(t)
                    csv_rows.append([len(csv_rows), row_idx, col_idx, x0, y0, w, h])

                batch = torch.stack(tensors, dim=0).to(device)
                with torch.inference_mode():
                    emb = forward_features(model, batch, pooling).cpu().numpy()
                if start == 0:
                    emb_dim = int(emb.shape[1])
                    bad_dims = [d for d in mosaic_dims if d >= emb_dim]
                    if bad_dims:
                        raise SystemExit(
                            f"--mosaic-dims contains out-of-range indices {bad_dims} "
                            f"for embedding dimension {emb_dim}"
                        )

                for local_idx, (_, _, x0, y0, w, h) in enumerate(chunk):
                    e = emb[local_idx]
                    all_embeddings.append(e)
                    counts[y0 : y0 + h, x0 : x0 + w] += 1.0
                    for d in mosaic_dims:
                        dim_accum[d][y0 : y0 + h, x0 : x0 + w] += float(e[d])

                pbar.update(len(chunk))

        embeddings = np.stack(all_embeddings, axis=0) if all_embeddings else np.empty((0, 0))
        np.save(output_dir / "scene_tile_embeddings.npy", embeddings)

        with (output_dir / "scene_tile_index.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["tile_id", "row_idx", "col_idx", "x", "y", "width", "height"])
            writer.writerows(csv_rows)

        safe_counts = np.where(counts > 0.0, counts, 1.0)
        mosaic_bands: List[np.ndarray] = []
        for d in mosaic_dims:
            mosaic = dim_accum[d] / safe_counts
            mosaic_bands.append(mosaic.astype(np.float32))

        mosaic_stack = np.stack(mosaic_bands, axis=0)
        np.save(output_dir / "embedding_mosaic.npy", mosaic_stack)
        np.save(output_dir / "embedding_mosaic_counts.npy", counts)

        profile_out = src_r.profile.copy()
        profile_out.update(
            dtype="float32",
            count=len(mosaic_dims),
            compress="deflate",
            predictor=3,
            nodata=None,
        )

        mosaic_tif_path = output_dir / mosaic_filename
        with rasterio.open(mosaic_tif_path, "w", **profile_out) as dst:
            for band_idx in range(len(mosaic_dims)):
                dst.write(mosaic_stack[band_idx], band_idx + 1)
            dst.update_tags(
                mosaic_type="embedding_dims",
                model_name=getattr(model, "__class__", type(model)).__name__,
                pooling=pooling,
                profile=profile,
                dimensions=",".join(str(x) for x in mosaic_dims),
            )

    summary = {
        "mode": "scene_tiled_bands",
        "input": {"r_band": str(r_band_path), "g_band": str(g_band_path), "b_band": str(b_band_path)},
        "tile_size": tile_size,
        "tile_stride": tile_stride,
        "num_tiles": int(total_tiles),
        "mosaic_dims": mosaic_dims,
        "embedding_shape": list(embeddings.shape),
        "outputs": {
            "tile_embeddings": str(output_dir / "scene_tile_embeddings.npy"),
            "tile_index": str(output_dir / "scene_tile_index.csv"),
            "embedding_mosaic_npy": str(output_dir / "embedding_mosaic.npy"),
            "embedding_mosaic_counts": str(output_dir / "embedding_mosaic_counts.npy"),
            "embedding_mosaic_tif": str(output_dir / mosaic_tif_path.name),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))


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


def _load_config_file(config_path: str | None) -> Dict[str, object]:
    if not config_path:
        return {}

    path = Path(config_path).expanduser()
    if not path.exists():
        raise SystemExit(f"Config file not found: {path}")

    suffix = path.suffix.lower()
    raw_text = path.read_text()
    if suffix == ".json":
        data = json.loads(raw_text)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except Exception as exc:  # pragma: no cover - optional dependency guard
            raise SystemExit(
                "YAML config requested but PyYAML is not installed. "
                "Install with: pip install pyyaml (or use a .json config file)."
            ) from exc
        data = yaml.safe_load(raw_text)
    else:
        raise SystemExit(
            f"Unsupported config extension: {path.suffix}. Use .json, .yaml, or .yml."
        )

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SystemExit(f"Config file must contain a top-level mapping/object: {path}")

    normalized: Dict[str, object] = {}
    for key, value in data.items():
        if not isinstance(key, str):
            raise SystemExit("Config keys must be strings.")
        normalized[key.strip().replace("-", "_")] = value
    return normalized


def parse_args():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--config",
        default=None,
        help="Path to JSON/YAML config file. CLI args override config values.",
    )
    pre_args, remaining_argv = pre_parser.parse_known_args()
    config_values = _load_config_file(pre_args.config)

    parser = argparse.ArgumentParser(description="DINOv3 inference feature extractor")
    parser.add_argument(
        "--config",
        default=pre_args.config,
        help="Path to JSON/YAML config file. CLI args override config values.",
    )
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
    parser.add_argument(
        "--tiled-scene",
        action="store_true",
        help="Patchwise inference over full R/G/B scene rasters and stitched mosaic output.",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=512,
        help="Patch size for --tiled-scene mode.",
    )
    parser.add_argument(
        "--tile-stride",
        type=int,
        default=None,
        help="Patch stride for --tiled-scene mode. Defaults to --tile-size (no overlap).",
    )
    parser.add_argument(
        "--mosaic-dims",
        type=str,
        default="0,1,2",
        help="Comma-separated embedding dimensions to stitch into output mosaic bands.",
    )
    parser.add_argument(
        "--mosaic-filename",
        type=str,
        default="embedding_mosaic.tif",
        help="GeoTIFF filename for stitched mosaic output in --output-dir.",
    )

    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--pooling", choices=["cls", "avg_patch"], default="cls")
    parser.add_argument("--profile", choices=["lvd", "sat"], default="lvd")
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")

    valid_dests = {action.dest for action in parser._actions}
    unknown_keys = sorted(k for k in config_values if k not in valid_dests)
    if unknown_keys:
        raise SystemExit(
            "Unknown keys in config file: "
            + ", ".join(unknown_keys)
            + ". Use argument names with underscores, e.g., tile_size."
        )

    if config_values:
        parser.set_defaults(**config_values)

    args = parser.parse_args(remaining_argv)
    if not args.output_dir:
        raise SystemExit("--output-dir is required (provide via CLI or --config file).")
    return args


def main():
    args = parse_args()

    image_mode = bool(args.image)
    image_dir_mode = bool(args.image_dir)
    band_mode = bool(args.r_band) or bool(args.g_band) or bool(args.b_band)

    if band_mode and not (args.r_band and args.g_band and args.b_band):
        raise SystemExit("When using band mode, provide all of --r-band, --g-band, --b-band.")
    if args.tiled_scene and not band_mode:
        raise SystemExit("--tiled-scene is only supported with --r-band/--g-band/--b-band.")
    if args.tile_stride is None:
        args.tile_stride = args.tile_size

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

        if args.tiled_scene:
            mosaic_dims = _parse_mosaic_dims(args.mosaic_dims)
            run_tiled_band_scene(
                model=model,
                r_band_path=r_band,
                g_band_path=g_band,
                b_band_path=b_band,
                scale_mode=args.band_scale,
                low_pct=args.band_low_percentile,
                high_pct=args.band_high_percentile,
                tile_size=args.tile_size,
                tile_stride=args.tile_stride,
                batch_size=args.batch_size,
                device=device,
                pooling=args.pooling,
                profile=args.profile,
                output_dir=output_dir,
                mosaic_dims=mosaic_dims,
                mosaic_filename=args.mosaic_filename,
            )
        else:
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
        "config": str(Path(args.config).resolve()) if args.config else None,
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
        "tiled_scene": args.tiled_scene,
        "tile_size": args.tile_size,
        "tile_stride": args.tile_stride,
        "mosaic_dims": args.mosaic_dims,
        "mosaic_filename": args.mosaic_filename,
    }
    (output_dir / "run_config.json").write_text(json.dumps(meta, indent=2))
    print(f"Done. Outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
