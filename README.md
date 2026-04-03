# Skeleton and Optical-Flow Models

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

## Input Requirements

### Skeleton files

- Files are discovered recursively under `data/skeleton`.
- Accepted file suffixes include names such as:
  - `g1_mediapipe.npz`
  - `g1_openpose.npz`
  - `g1_mmpose.npz`
  - `g1_openpifpaf.npz`
- The script derives the clip id from the filename stem by removing the modality suffix.
  - Example: `g1_mediapipe.npz -> g1`
- The NPZ must contain skeleton keypoints in one of these keys:
  - `keypoints`
  - `X`
  - `x`
  - otherwise the first array in the NPZ is used
- Keypoints must have shape `(T, 75, C)`.
- `C` must be either:
  - `3`, interpreted directly as `(x, y, confidence)`
  - `4`, in which case channels `0`, `1`, and `3` are used as `(x, y, confidence)`

### Skeleton labels

- `skeleton_video.py` uses labels found inside the NPZ if available.
- Accepted label keys are:
  - `y`
  - `label`
  - `labels`
  - `target`
  - `targets`
  - `class`
  - `class_id`
- If no in-file label exists, `skeleton_video.py` infers the class from the filename prefix.
  - Example: `g12_mediapipe.npz -> G_pose`
- `skeleton_frame.py` ignores in-file labels and uses `data/annotations.csv`.

### Optical-flow files

- Files are discovered under `data/optical_flow`.
- Each file must match `*_flow.npz`.
- Each NPZ must contain a `flow` array with shape `(T, H, W, 2)`.
- The video-level class is inferred from the filename prefix.
  - Example: `g12_flow.npz -> g`
- Expected filename style is like `g1_flow.npz`, `i12_flow.npz`, etc.

### Annotation CSV

`data/annotations.csv` must contain these columns:

- `filename`
- `label`
- `start_frame`
- `end_frame`

Example:

```csv
filename,label,start_frame,end_frame
g1.mp4,floor,0,42
g1.mp4,on_pole,43,120
```

The frame-level scripts match rows by clip stem:

- `g1.mp4`
- `g1_flow.npz`
- `g1_mediapipe.npz`

all refer to the same clip id `g1`.

## Split Handling

`--split-file` is optional in every script.

- If you omit `--split-file`, that script generates a fresh split in memory for that run only.
- If you pass `--split-file`, the script:
  - loads it if it already exists and `--overwrite-split` is not set
  - otherwise creates a split and writes it there
- If you want all four models to use the same train/val/test partition, pass the same split file to all four commands.
- Splitting is always done at the clip/video level, so all frames from a clip stay in the same partition.

The split file is keyed by clip id. These forms are accepted in the split lists:

- canonical ids like `g1`
- optical-flow filenames like `g1_flow.npz`
- skeleton filenames like `g1_mediapipe.npz`

Example split file:

```json
{
  "split_key": "clip_id",
  "splits": {
    "train": ["g1", "g2", "l3"],
    "val": ["i4"],
    "test": ["p5", "w6"]
  }
}
```

## Quick Start

### 1. Train the skeleton video model

```bash
python skeleton_video.py --split-file data/split.json
```

### 2. Train the skeleton frame model

```bash
python skeleton_frame.py --split-file data/split.json
```

### 3. Train the optical-flow video model

```bash
python optical_flow_video.py --split-file data/split.json
```

### 4. Train the optical-flow frame model

```bash
python optical_flow_frame.py --split-file data/split.json
```

### 5. Run evaluation only from a pretrained checkpoint

```bash
python skeleton_video.py --split-file data/split.json --load-model-path model_results/best_gru_video_seed_618650.pt --save-prediction-csv
python skeleton_frame.py --split-file data/split.json --load-model-path model_results/best_gru_frame_seed_618650.pt --save-prediction-csv
python optical_flow_video.py --split-file data/split.json --load-model-path training_runs/optical_flow_video/best_model.pt --save-prediction-csv
python optical_flow_frame.py --split-file data/split.json --load-model-path training_runs/optical_flow_frame/best_model.pt --save-prediction-csv
```

## Outputs

### Skeleton video

Default output locations:

- checkpoint: `model_results/best_gru_video_seed_<seed>.pt`
- run summary: `model_results/results_gru_video_epochs_<epochs>_seed_<seed>.json`
- optional predictions:
  - `evaluation_predictions.csv`
  - `test_predictions.csv`

If `--no-plots` is not passed and `matplotlib` is installed, training curves and a confusion matrix are shown interactively.

### Skeleton frame

Default output locations:

- checkpoint: `model_results/best_gru_frame_seed_<seed>.pt`
- run summary: `model_results/results_gru_frame_epochs_<epochs>_seed_<seed>.json`
- metrics summary: `model_results/metrics.json`
- optional predictions:
  - `evaluation_frame_predictions.csv`
  - `test_frame_predictions.csv`

If `--no-plots` is not passed and `matplotlib` is installed, training curves and a confusion matrix are shown interactively.

### Optical-flow video

Default output directory:

```text
training_runs/optical_flow_video/
```

Main outputs:

- `best_model.pt`
- `metrics.json`
- `history.json`
- `flow_normalization_stats.json` when global normalization is enabled
- optional:
  - `evaluation_predictions.csv`
  - `test_predictions.csv`

### Optical-flow frame

Default output directory:

```text
training_runs/optical_flow_frame/
```

Main outputs:

- `best_model.pt`
- `metrics.json`
- `history.json`
- `flow_normalization_stats.json` when global normalization is enabled
- `test_confusion_matrix.png` if `matplotlib` is available
- optional:
  - `evaluation_frame_predictions.csv`
  - `test_frame_predictions.csv`

## Prediction CSV Formats

Video-level scripts write:

```csv
file_name,predicted_label
```

Frame-level scripts write:

```csv
file_name,frame_idx,predicted_label
```

## Command-Line Parameters

You can always inspect the live CLI help with:

```bash
python skeleton_video.py --help
python skeleton_frame.py --help
python optical_flow_video.py --help
python optical_flow_frame.py --help
```

### Common flags across all four scripts

| Flag | Default | Meaning |
| --- | --- | --- |
| `--split-file` | omitted | Optional shared split JSON. If omitted, the script generates a split in memory for that run only. |
| `--overwrite-split` | off | If `--split-file` is provided, regenerate the split file even if it exists. |
| `--seed` | `618650` | Random seed used for splitting, augmentation, and training. |
| `--load-model-path` | omitted | Load a pretrained checkpoint and skip training. |

### `skeleton_video.py`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--dataset-dir` | `data/skeleton` | Root folder scanned recursively for skeleton NPZ files. |
| `--test-size` | `0.15` | Fraction of clips assigned to test. |
| `--val-size` | `0.15` | Fraction of clips assigned to validation. |
| `--batch-size` | `32` | DataLoader batch size. |
| `--epochs` | `50` | Maximum training epochs. |
| `--lr` | `5e-4` | Adam learning rate. |
| `--noise-std` | `2.0` | Gaussian noise used by augmentation. |
| `--rotation-deg` | `5.0` | Max in-plane rotation for augmentation. |
| `--warp-min` | `0.8` | Lower bound for temporal warping during augmentation. |
| `--warp-max` | `1.2` | Upper bound for temporal warping during augmentation. |
| `--aug-probability` | `0.5` | Independent probability for each augmentation modifier. |
| `--num-workers` | `4` | DataLoader worker count. |
| `--missing-conf-thr` | `0.3` | Frames where all joints are below this confidence are treated as missing. |
| `--ema-decay` | `0.1` | Light temporal smoothing after interpolation. |
| `--early-stop-patience` | `5` | Early stopping patience on validation loss. |
| `--early-stop-min-delta` | `1e-4` | Minimum validation-loss improvement to reset early stopping. |
| `--no-plots` | off | Disable matplotlib plots. |
| `--save-prediction-csv` | off | Save validation and test predictions as CSV. |

### `skeleton_frame.py`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--dataset-dir` | `data/skeleton` | Root folder scanned recursively for skeleton NPZ files. |
| `--annotations-csv` | `data/annotations.csv` | Frame-level annotation CSV. |
| `--test-size` | `0.15` | Fraction of clips assigned to test. |
| `--val-size` | `0.15` | Fraction of clips assigned to validation. |
| `--batch-size` | `32` | DataLoader batch size. |
| `--epochs` | `50` | Maximum training epochs. |
| `--lr` | `5e-4` | Adam learning rate. |
| `--noise-std` | `2.0` | Gaussian noise used by augmentation. |
| `--rotation-deg` | `5.0` | Max in-plane rotation for augmentation. |
| `--warp-min` | `0.8` | Lower bound for temporal warping during augmentation. |
| `--warp-max` | `1.2` | Upper bound for temporal warping during augmentation. |
| `--aug-probability` | `0.5` | Probability used for the single `floor` / `on_floor` augmentation attempt. |
| `--aug-prob-other` | `"0.5,0.5,0.5,0.5,0.5"` | Five comma-separated probabilities for augmentation attempts on non-floor classes. |
| `--num-workers` | `4` | DataLoader worker count. |
| `--missing-conf-thr` | `0.3` | Frames where all joints are below this confidence are treated as missing. |
| `--ema-decay` | `0.1` | Light temporal smoothing after interpolation. |
| `--early-stop-patience` | `5` | Early stopping patience on validation loss. |
| `--early-stop-min-delta` | `1e-4` | Minimum validation-loss improvement to reset early stopping. |
| `--no-plots` | off | Disable matplotlib plots. |
| `--save-prediction-csv` | off | Save validation and test frame predictions as CSV. |

### `optical_flow_video.py`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--flow-dir` | `data/optical_flow` | Directory containing `*_flow.npz` files. |
| `--train-ratio` | `0.7` | Train split ratio. |
| `--val-ratio` | `0.15` | Validation split ratio. |
| `--test-ratio` | `0.15` | Test split ratio. |
| `--batch-size` | `4` | DataLoader batch size. |
| `--epochs` | `50` | Maximum training epochs. |
| `--patience` | `5` | Early stopping patience based on validation loss. |
| `--min-delta` | `1e-3` | Minimum validation-loss improvement. |
| `--learning-rate` | `1e-3` | Adam learning rate. |
| `--weight-decay` | `1e-4` | Adam weight decay. |
| `--disable-lr-scheduler` | off | Disable `ReduceLROnPlateau`. |
| `--lr-scheduler-factor` | `0.5` | LR reduction factor when validation loss plateaus. |
| `--lr-scheduler-patience` | `3` | Scheduler patience. |
| `--lr-scheduler-min-lr` | `1e-6` | Minimum scheduler learning rate. |
| `--cnn-feature-dim` | `32` | CNN feature size before the GRU head. |
| `--gru-hidden-size` | `32` | GRU hidden size. |
| `--num-workers` | `4` | DataLoader worker count. |
| `--pin-memory` | off | Enable DataLoader pinned memory on CUDA. |
| `--max-grad-norm` | `1.0` | Gradient clipping norm. |
| `--small-run` | off | Keep one-fifth of each split for a quick run. |
| `--sample-take-frames` | `16` | Number of consecutive frames to keep in each temporal chunk. |
| `--sample-skip-frames` | `5` | Number of frames to skip after each kept chunk. |
| `--aug-probability` | `0.5` | Probability of applying flow augmentation to a training sample. |
| `--aug-noise-std` | `0.01` | Flow noise magnitude during augmentation. |
| `--aug-rotation-deg` | `5.0` | Max in-plane rotation for flow augmentation. |
| `--aug-temporal-warp` | `0.20` | Max perturbation of temporal sampling density. |
| `--max-frames` | omitted | Optional cap on frames per video after sampling. |
| `--disable-global-normalization` | off | Disable train-set channel-wise flow normalization. |
| `--flow-normalization-epsilon` | `1e-6` | Epsilon used in flow normalization. |
| `--normalization-stats-file` | omitted | Optional path to cached flow normalization stats. |
| `--max-spatial-size` | `192` | Resize frames so `max(H, W) <= 192`; set `0` to disable. |
| `--amp` | on by default in current code | Request mixed precision on CUDA. |
| `--device` | auto | Torch device string such as `cuda`, `cuda:0`, or `cpu`. |
| `--output-dir` | `training_runs/optical_flow_video` | Directory for checkpoints and metrics. |
| `--save-prediction-csv` | off | Save validation and test predictions as CSV. |

### `optical_flow_frame.py`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--flow-dir` | `data/optical_flow` | Directory containing `*_flow.npz` files. |
| `--annotations-csv` | `data/annotations.csv` | Frame-level annotation CSV. |
| `--train-ratio` | `0.7` | Train split ratio. |
| `--val-ratio` | `0.15` | Validation split ratio. |
| `--test-ratio` | `0.15` | Test split ratio. |
| `--batch-size` | `4` | DataLoader batch size. |
| `--epochs` | `50` | Maximum training epochs. |
| `--patience` | `5` | Early stopping patience based on validation loss. |
| `--min-delta` | `1e-3` | Minimum validation-loss improvement. |
| `--learning-rate` | `1e-3` | Adam learning rate. |
| `--weight-decay` | `1e-4` | Adam weight decay. |
| `--disable-lr-scheduler` | off | Disable `ReduceLROnPlateau`. |
| `--lr-scheduler-factor` | `0.5` | LR reduction factor when validation loss plateaus. |
| `--lr-scheduler-patience` | `3` | Scheduler patience. |
| `--lr-scheduler-min-lr` | `1e-6` | Minimum scheduler learning rate. |
| `--cnn-feature-dim` | `32` | CNN feature size before the GRU head. |
| `--gru-hidden-size` | `32` | GRU hidden size. |
| `--num-workers` | `4` | DataLoader worker count. |
| `--pin-memory` | off | Enable DataLoader pinned memory on CUDA. |
| `--max-grad-norm` | `1.0` | Gradient clipping norm. |
| `--small-run` | off | Keep one-fifth of each split for a quick run. |
| `--sample-take-frames` | `16` | Number of consecutive frames to keep in each temporal chunk. |
| `--sample-skip-frames` | `5` | Number of frames to skip after each kept chunk. |
| `--aug-probability` | `0.5` | Probability of applying flow augmentation to a training sample. |
| `--aug-noise-std` | `0.01` | Flow noise magnitude during augmentation. |
| `--aug-rotation-deg` | `5.0` | Max in-plane rotation for flow augmentation. |
| `--aug-temporal-warp` | `0.20` | Max perturbation of temporal sampling density. |
| `--max-frames` | omitted | Optional cap on frames per video after sampling. |
| `--disable-global-normalization` | off | Disable train-set channel-wise flow normalization. |
| `--flow-normalization-epsilon` | `1e-6` | Epsilon used in flow normalization. |
| `--normalization-stats-file` | omitted | Optional path to cached flow normalization stats. |
| `--max-spatial-size` | `192` | Resize frames so `max(H, W) <= 192`; set `0` to disable. |
| `--amp` | on by default in current code | Request mixed precision on CUDA. |
| `--device` | auto | Torch device string such as `cuda`, `cuda:0`, or `cpu`. |
| `--output-dir` | `training_runs/optical_flow_frame` | Directory for checkpoints and metrics. |
| `--save-prediction-csv` | off | Save validation and test frame predictions as CSV. |

## Practical Notes

- To keep all four modalities aligned, pass the same `--split-file` to every script.
- If you do not pass `--split-file`, each script will create its own independent split in memory.
- Skeleton video labels can come from the NPZ or be inferred from the filename prefix.
- Frame-level scripts depend on `data/annotations.csv`.
- When using `--load-model-path`, the code checks that label mappings still match the current dataset.
- For the optical-flow scripts, checkpoint loading can also depend on matching architecture hyperparameters such as `--cnn-feature-dim` and `--gru-hidden-size`.
