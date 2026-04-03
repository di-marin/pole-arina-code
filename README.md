# Skeleton and Optical-Flow Models

## Project Links

- [Dataset](https://drive.google.com/drive/folders/19Vhthsz0lhAQE3a4GubbJbb32AXvaoZk?usp=sharing)
- [Paper (PDF)](https://di-marin.github.io/pole-arina/static/pdfs/pole-arina-paper.pdf)
- [Website](https://di-marin.github.io/pole-arina/)

This repository contains four standalone entry points:

| Script | Modality | Prediction target |
| --- | --- | --- |
| `skeleton_video.py` | Skeleton keypoints | One label per clip/video |
| `skeleton_frame.py` | Skeleton keypoints | One label per frame |
| `optical_flow_video.py` | Optical flow | One label per clip/video |
| `optical_flow_frame.py` | Optical flow | One label per frame |

All four scripts can:

- train a model from scratch
- optionally reuse a shared split file
- load a pretrained checkpoint with `--load-model-path`
- run evaluation-only inference on the current dataset split
- optionally export prediction CSVs

## Environment

Create the conda environment with:

```bash
conda env create -f environment.yml
conda activate pose-flow-models
```

Notes:

- The skeleton scripts require a CUDA-enabled PyTorch installation and will stop if `torch.cuda.is_available()` is `False`.
- The optical-flow scripts can run on CPU or GPU. If you want CPU explicitly, pass `--device cpu`.
- The included `environment.yml` assumes NVIDIA CUDA 12.1. If your machine needs a different CUDA runtime, adjust `pytorch-cuda=12.1` before creating the environment.

## Expected Data Layout

By default the code expects:

```text
.
|-- data/
|   |-- annotations.csv
|   |-- skeleton/
|   |   |-- g1_mediapipe.npz
|   |   |-- l12_mediapipe.npz
|   |   `-- ...
|   `-- optical_flow/
|       |-- g1_flow.npz
|       |-- l12_flow.npz
|       `-- ...
|-- skeleton_video.py
|-- skeleton_frame.py
|-- optical_flow_video.py
`-- optical_flow_frame.py
```

Optional shared split file (can be found in the linked dataset):

```text
data/split.json
```

You can also put the split file somewhere else and pass it with `--split-file /path/to/split.json`.

## Inputs

- Skeleton files go in `data/skeleton`. The code looks for NPZ files recursively and expects keypoints in `keypoints`, `X`, `x`, or the first array in the file. Shape must be `(T, 75, 3)` or `(T, 75, 4)`.
- Optical-flow files go in `data/optical_flow` and must be named `*_flow.npz` with a `flow` array of shape `(T, H, W, 2)`.
- `data/annotations.csv` is used by the two frame-level scripts and must contain `filename`, `label`, `start_frame`, and `end_frame`.
- Matching is done by clip id, so names such as `g1.mp4`, `g1_flow.npz`, and `g1_mediapipe.npz` are treated as the same sample.

## Optical-Flow Normalization

- By default, the optical-flow scripts normalize the two flow channels globally using the training split mean and standard deviation.
- The stats are loaded from `--normalization-stats-file` if provided; otherwise they are read from or written to `flow_normalization_stats.json` inside the output directory.
- If you evaluate a pretrained optical-flow model, use the same normalization stats file that was used during training for the closest match (we provide ours in the dataset).

## Split Handling

- `--split-file` is optional.
- Without it, each script creates its own split in memory.
- With it, the script loads that split if it exists, or creates it there. Use `--overwrite-split` to regenerate it.
- Splitting is always clip-level, not frame-level.
- Split entries can be clip ids like `g1` or filenames like `g1_flow.npz` / `g1_mediapipe.npz`.

## Run

Train:

```bash
python skeleton_video.py --split-file data/split.json
python skeleton_frame.py --split-file data/split.json
python optical_flow_video.py --split-file data/split.json
python optical_flow_frame.py --split-file data/split.json
```

Evaluation only from a pretrained checkpoint:

```bash
python skeleton_video.py --split-file data/split.json --load-model-path path/to/checkpoint.pt --save-prediction-csv
python skeleton_frame.py --split-file data/split.json --load-model-path path/to/checkpoint.pt --save-prediction-csv
python optical_flow_video.py --split-file data/split.json --load-model-path path/to/checkpoint.pt --save-prediction-csv
python optical_flow_frame.py --split-file data/split.json --load-model-path path/to/checkpoint.pt --save-prediction-csv
```

For full CLI help:

```bash
python skeleton_video.py --help
python skeleton_frame.py --help
python optical_flow_video.py --help
python optical_flow_frame.py --help
```

## Outputs

- `skeleton_video.py` writes to `results/skeleton/video/`.
- `skeleton_frame.py` writes to `results/skeleton/frame/`.
- `optical_flow_video.py` writes to `results/optical_flow/video/`.
- `optical_flow_frame.py` writes to `results/optical_flow/frame/`.
- All four save the same core files: `best_model.pt`, `metrics.json`, and `history.json`.
- All scripts can export prediction CSVs with `--save-prediction-csv`.
- Video-level CSVs contain `file_name,predicted_label`.
- Frame-level CSVs contain `file_name,frame_idx,predicted_label`.
- The optical-flow scripts may also write `flow_normalization_stats.json`.
- `optical_flow_frame.py` can additionally save `test_confusion_matrix.png`.

## Key Parameters

Common:

- `--split-file`: optional shared split file
- `--overwrite-split`: rebuild the split file
- `--seed`: default `618650`
- `--load-model-path`: evaluate a pretrained checkpoint instead of training
- `--output-dir`: override the default results folder

Skeleton:

- `--dataset-dir`
- `--annotations-csv` for `skeleton_frame.py`
- `--test-size`, `--val-size`
- `--batch-size`, `--epochs`, `--lr`
- `--noise-std`, `--rotation-deg`, `--warp-min`, `--warp-max`
- `--missing-conf-thr`, `--ema-decay`
- `--output-dir`, `--save-prediction-csv`, `--no-plots`

Optical flow:

- `--flow-dir`
- `--annotations-csv` for `optical_flow_frame.py`
- `--train-ratio`, `--val-ratio`, `--test-ratio`
- `--batch-size`, `--epochs`, `--learning-rate`, `--weight-decay`
- `--cnn-feature-dim`, `--gru-hidden-size`
- `--sample-take-frames`, `--sample-skip-frames`, `--max-frames`
- `--aug-probability`, `--aug-noise-std`, `--aug-rotation-deg`, `--aug-temporal-warp`
- `--disable-global-normalization`, `--normalization-stats-file`
- `--device`, `--output-dir`, `--save-prediction-csv`
