# DINOv3 Inference-Only Setup

This repository is configured for **inference workflows only** (feature extraction and k-NN evaluation) using DINOv3 models.

## Directory Setup (Repo inside `dinov3` folder)

Use this exact layout:

```text
~/dinov3/
  dinov3/              # cloned GitHub repository
```

Commands:

```bash
mkdir -p ~/dinov3
cd ~/dinov3
git clone https://github.com/facebookresearch/dinov3.git
cd ~/dinov3/dinov3
```

## Environment Setup

From the repo root (`~/dinov3/dinov3`):

```bash
micromamba env create -f conda.yaml
micromamba activate dinov3
```

If you do not use micromamba, install the minimum dependencies:

```bash
pip install -r requirements.txt
```

## Inference Scripts in This Repo

- `scripts/inference/run_inference.py`
  - Single-image inference
  - Batch inference from image directories
  - RGB-band TIFF inference (`--r-band --g-band --b-band`)
- `scripts/inference/evaluate_knn.py`
  - k-NN evaluation on ImageFolder train/val datasets

Detailed architecture notes: [`docs/INFERENCE_PIPELINE.md`](docs/INFERENCE_PIPELINE.md)

## Model Weights

Backbone and canopy model weights:
- DINOv3 backbone weights (Meta): https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/
- CHMv2 canopy-height head weights (Meta): https://ai.meta.com/resources/models-and-libraries/chmv2-downloads/
- DINOv3 models on Hugging Face: https://huggingface.co/collections/facebook/dinov3-68924841bd6b561778e31009
- CHMv2 model on Hugging Face: https://huggingface.co/facebook/dinov3-vitl16-chmv2-dpt-head

Use `wget` to download large files.

## Quick Inference Commands

Run commands from:

```bash
cd ~/dinov3/dinov3
```

### Preferred CLI with config file

Put all parameters in a config file, then run only:

```bash
python scripts/inference/run_inference.py --config scripts/inference/configs/sentinel_scene_tiled.json
```

Example config file is provided at:
- `scripts/inference/configs/sentinel_scene_tiled.json`

### 1) Single-image inference

```bash
python scripts/inference/run_inference.py \
  --repo-dir ~/dinov3/dinov3 \
  --model dinov3_vitl16 \
  --weights /absolute/path/to/dinov3_vitl16_weights.pth \
  --image /absolute/path/to/image.jpg \
  --output-dir outputs/inference_single \
  --device auto
```

### 2) Batch inference

```bash
python scripts/inference/run_inference.py \
  --repo-dir ~/dinov3/dinov3 \
  --model dinov3_vitl16 \
  --weights /absolute/path/to/dinov3_vitl16_weights.pth \
  --image-dir /absolute/path/to/images \
  --output-dir outputs/inference_batch \
  --batch-size 32 \
  --device auto
```

### 3) RGB band raster inference (Sentinel-2 style)

```bash
python scripts/inference/run_inference.py \
  --repo-dir ~/dinov3/dinov3 \
  --model dinov3_vitl16 \
  --weights /absolute/path/to/dinov3_vitl16_weights.pth \
  --r-band /absolute/path/to/B04.tif \
  --g-band /absolute/path/to/B03.tif \
  --b-band /absolute/path/to/B02.tif \
  --band-scale sentinel \
  --output-dir outputs/inference_rgb_bands \
  --device auto
```

### 4) Full-scene Sentinel RGB TIFF inference (patchwise + stitched mosaic)

This mode runs inference tile-by-tile over the whole scene and stitches output into one GeoTIFF mosaic.

```bash
python scripts/inference/run_inference.py \
  --repo-dir ~/dinov3/dinov3 \
  --model dinov3_vitl16 \
  --weights /absolute/path/to/dinov3_vitl16_weights.pth \
  --r-band /absolute/path/to/B04.tif \
  --g-band /absolute/path/to/B03.tif \
  --b-band /absolute/path/to/B02.tif \
  --profile sat \
  --tiled-scene \
  --tile-size 512 \
  --tile-stride 512 \
  --mosaic-dims 0,1,2 \
  --mosaic-filename embedding_mosaic.tif \
  --output-dir outputs/inference_scene_tiled \
  --device auto
```

Output files include:
- `scene_tile_embeddings.npy`
- `scene_tile_index.csv`
- `embedding_mosaic.npy`
- `embedding_mosaic_counts.npy`
- `embedding_mosaic.tif`

Important: this is an **embedding mosaic** (selected DINO feature dimensions), not a canopy-height raster.

### 5) k-NN evaluation (ImageFolder)

Expected dataset format:

```text
dataset/
  train/
    class_a/*.jpg
    class_b/*.jpg
  val/
    class_a/*.jpg
    class_b/*.jpg
```

Run:

```bash
python scripts/inference/evaluate_knn.py \
  --repo-dir ~/dinov3/dinov3 \
  --model dinov3_vitl16 \
  --weights /absolute/path/to/dinov3_vitl16_weights.pth \
  --train-dir /absolute/path/to/dataset/train \
  --val-dir /absolute/path/to/dataset/val \
  --output-dir outputs/eval_knn \
  --k 20 \
  --device auto
```

## Outputs

`run_inference.py` writes artifacts such as:
- `embedding.npy` (single image) or `embeddings.npy` (batch)
- `image_paths.csv`
- `summary.json`
- `run_config.json`
- For tiled Sentinel scene mode:
  - `scene_tile_embeddings.npy`
  - `scene_tile_index.csv`
  - `embedding_mosaic.npy`
  - `embedding_mosaic_counts.npy`
  - `embedding_mosaic.tif` (stitched feature-dimension raster)

`run_inference.py` currently extracts DINO features. It does **not** output canopy height values in meters.
For canopy-height inference, use CHMv2 (`dinov3_vitl16_chmv2`) via Torch Hub or Hugging Face.

`evaluate_knn.py` writes:
- `metrics.json`
- `per_class_report.csv`
- `confusion_matrix.csv` / `confusion_matrix.npy`
- `val_predictions.csv`

## Notes for Mac

- On Apple Silicon, prefer `--device mps`.
- Reduce `--batch-size` if you hit memory limits.
