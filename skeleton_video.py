from __future__ import annotations

"""Train a GRU-based skeleton model for one label per video."""

import argparse
import copy
import csv
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, TensorDataset


BASE_LABEL_MAPPING = {
    "L_pose": 0,
    "W_pose": 1,
    "P_pose": 2,
    "S_pose": 3,
    "I_pose": 4,
    "G_pose": 5,
}

LETTER_TO_LABEL = {
    "l": "L_pose",
    "w": "W_pose",
    "p": "P_pose",
    "s": "S_pose",
    "i": "I_pose",
    "g": "G_pose",
}

DEFAULT_SPLIT_FILENAME = "split.json"


class SkeletonVideoClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.2,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.gru = nn.GRU(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        direction_factor = 2 if bidirectional else 1
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * direction_factor, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        num_directions = 2 if self.bidirectional else 1
        h0 = torch.zeros(
            self.num_layers * num_directions,
            x.size(0),
            self.hidden_size,
            device=x.device,
        )

        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed, h0)

        if self.bidirectional:
            pooled = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            pooled = hidden[-1]

        pooled = self.dropout(pooled)
        return self.classifier(pooled)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path_from_script(path_str: str) -> Path:
    path = Path(path_str)
    if path.exists():
        return path

    candidate = Path(__file__).resolve().parent / path_str
    if candidate.exists():
        return candidate

    return path


def resolve_output_dir(path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return path.resolve()


def clip_id_from_skeleton_path(file_path: str) -> str:
    stem = Path(file_path).stem.lower()
    for suffix in ["_mediapipe", "_openpose", "_mmpose", "_openpifpaf"]:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def infer_split_label_from_clip_id(clip_id: str) -> str:
    match = re.match(r"([a-zA-Z]+)", clip_id.lower())
    if match is None:
        raise ValueError(f"Could not infer shared split label from clip id '{clip_id}'")
    return match.group(1).lower()


def stratified_split_clip_ids(
    clip_ids: list[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[str]]:
    if train_ratio <= 0 or val_ratio < 0 or test_ratio <= 0:
        raise ValueError("Ratios must satisfy train > 0, val >= 0, test > 0.")

    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(f"Ratios must sum to 1.0, got {total}")

    unique_clip_ids = sorted(set(clip_ids))
    by_label: dict[str, list[str]] = {}
    for clip_id in unique_clip_ids:
        label_name = infer_split_label_from_clip_id(clip_id)
        by_label.setdefault(label_name, []).append(clip_id)

    rng = random.Random(seed)
    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []

    for label_name in sorted(by_label):
        label_clip_ids = by_label[label_name]
        rng.shuffle(label_clip_ids)
        count = len(label_clip_ids)

        n_train = int(round(count * train_ratio))
        n_val = int(round(count * val_ratio))
        if n_train == count:
            n_train = count - 1
        n_val = min(n_val, count - n_train)
        n_test = count - n_train - n_val

        if n_test == 0:
            if n_val > 0:
                n_val -= 1
            elif n_train > 1:
                n_train -= 1
            n_test = count - n_train - n_val

        if n_train <= 0 or n_test <= 0:
            raise ValueError(
                "Not enough clips per class for the requested shared split. "
                f"Split label '{label_name}' has only {count} clips."
            )

        train_ids.extend(label_clip_ids[:n_train])
        val_ids.extend(label_clip_ids[n_train:n_train + n_val])
        test_ids.extend(label_clip_ids[n_train + n_val:])

    rng.shuffle(train_ids)
    rng.shuffle(val_ids)
    rng.shuffle(test_ids)
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def save_split_file(split_path: Path, split_ids: dict[str, list[str]]) -> None:
    payload = {"split_key": "clip_id", "splits": split_ids}
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def normalize_split_entry(entry: str) -> str:
    stem = Path(str(entry)).stem.lower()
    for suffix in ["_flow", "_mediapipe", "_openpose", "_mmpose", "_openpifpaf"]:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def load_split_file(split_path: Path) -> dict[str, list[str]]:
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    return {
        split_name: [normalize_split_entry(str(clip_id)) for clip_id in clip_ids]
        for split_name, clip_ids in payload["splits"].items()
    }


def filter_indices_by_split(
    clip_ids: list[str],
    split_ids: dict[str, list[str]],
) -> tuple[list[int], list[int], list[int], int]:
    split_sets = {name: set(ids) for name, ids in split_ids.items()}

    train_idx = [idx for idx, clip_id in enumerate(clip_ids) if clip_id in split_sets.get("train", set())]
    val_idx = [idx for idx, clip_id in enumerate(clip_ids) if clip_id in split_sets.get("val", set())]
    test_idx = [idx for idx, clip_id in enumerate(clip_ids) if clip_id in split_sets.get("test", set())]

    all_split_ids = set().union(*split_sets.values()) if split_sets else set()
    skipped_count = len({clip_id for clip_id in clip_ids if clip_id not in all_split_ids})
    return train_idx, val_idx, test_idx, skipped_count


def infer_label_from_path(file_path: str, label_mapping: dict[str, int]) -> int | None:
    stem = Path(file_path).stem.lower()
    match = re.match(r"([a-zA-Z]+)", stem)
    if match:
        prefix = match.group(1)
        if prefix in LETTER_TO_LABEL:
            return label_mapping[LETTER_TO_LABEL[prefix]]

    for part in Path(file_path).parts:
        token = part.lower()
        if token in LETTER_TO_LABEL:
            return label_mapping[LETTER_TO_LABEL[token]]

    return None


def normalize_labels(
    y_raw: np.ndarray | None,
    seq_len: int,
    file_path: str,
    label_mapping: dict[str, int],
) -> np.ndarray:
    if y_raw is None:
        inferred = infer_label_from_path(file_path, label_mapping)
        if inferred is None:
            raise ValueError(
                f"Could not infer label from {file_path}. "
                "Expected filename prefixes like l/w/p/s/i/g."
            )
        return np.full(seq_len, inferred, dtype=np.int64)

    y_arr = np.asarray(y_raw)
    if y_arr.ndim == 0:
        return np.full(seq_len, int(y_arr), dtype=np.int64)

    y_arr = y_arr.astype(np.int64).reshape(-1)
    if len(y_arr) != seq_len:
        if y_arr.size > 0 and np.unique(y_arr).size == 1:
            return np.full(seq_len, int(y_arr[0]), dtype=np.int64)
        raise ValueError(f"Label length mismatch in {file_path}: labels={len(y_arr)} vs frames={seq_len}")

    return y_arr


def to_model_keypoints(keypoints: np.ndarray, file_path: str) -> np.ndarray:
    kp = np.asarray(keypoints)
    if kp.ndim != 3:
        raise ValueError(f"Expected keypoints shape (T, J, C), got {kp.shape} in {file_path}")

    if kp.shape[-1] == 3:
        kp3 = kp
    elif kp.shape[-1] == 4:
        kp3 = np.stack([kp[..., 0], kp[..., 1], kp[..., 3]], axis=-1)
    else:
        raise ValueError(f"Unsupported keypoint channel count {kp.shape[-1]} in {file_path}")

    if kp3.shape[1] != 75:
        raise ValueError(f"Expected 75 joints, got {kp3.shape[1]} in {file_path}")

    return kp3.astype(np.float32)


def _drop_edge_missing_frames(kp3: np.ndarray, conf_thr: float, file_path: str) -> np.ndarray:
    frame_missing = np.all(kp3[:, :, 2] < conf_thr, axis=1)
    valid_idx = np.where(~frame_missing)[0]
    if valid_idx.size == 0:
        raise ValueError(f"All frames are missing (conf < {conf_thr}) in {file_path}")

    start = int(valid_idx[0])
    end = int(valid_idx[-1]) + 1
    return kp3[start:end]


def _interpolate_internal_missing_frames(kp3: np.ndarray, conf_thr: float) -> np.ndarray:
    out = kp3.copy()
    frame_missing = np.all(out[:, :, 2] < conf_thr, axis=1)

    frame_idx = 0
    total_frames = out.shape[0]
    while frame_idx < total_frames:
        if not frame_missing[frame_idx]:
            frame_idx += 1
            continue

        start = frame_idx
        while frame_idx < total_frames and frame_missing[frame_idx]:
            frame_idx += 1
        end = frame_idx - 1

        prev_idx = start - 1
        next_idx = end + 1
        if prev_idx < 0 or next_idx >= total_frames:
            continue

        prev_frame = out[prev_idx]
        next_frame = out[next_idx]
        gap_len = end - start + 1

        for gap_pos, missing_idx in enumerate(range(start, end + 1), start=1):
            weight = gap_pos / (gap_len + 1)
            out[missing_idx] = (1.0 - weight) * prev_frame + weight * next_frame

    return out


def _apply_light_ema(kp3: np.ndarray, ema_decay: float) -> np.ndarray:
    if ema_decay <= 0.0:
        return kp3

    decay = float(np.clip(ema_decay, 0.0, 0.999))
    out = kp3.copy()
    for frame_idx in range(1, out.shape[0]):
        out[frame_idx, :, :2] = (1.0 - decay) * kp3[frame_idx, :, :2] + decay * out[frame_idx - 1, :, :2]
    return out


def preprocess_keypoints(kp3: np.ndarray, conf_thr: float, ema_decay: float, file_path: str) -> np.ndarray:
    trimmed = _drop_edge_missing_frames(kp3, conf_thr=conf_thr, file_path=file_path)
    interpolated = _interpolate_internal_missing_frames(trimmed, conf_thr=conf_thr)
    smoothed = _apply_light_ema(interpolated, ema_decay=ema_decay)
    return smoothed.astype(np.float32)


def extract_xy_from_npz(
    npz_path: str,
    label_mapping: dict[str, int],
    missing_conf_thr: float = 0.3,
    ema_decay: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as data:
        keys = list(data.keys())
        if "keypoints" in data:
            keypoints = data["keypoints"]
        elif "X" in data:
            keypoints = data["X"]
        elif "x" in data:
            keypoints = data["x"]
        elif keys:
            keypoints = data[keys[0]]
        else:
            raise ValueError(f"No arrays found in {npz_path}")

        y_data = None
        for key in ["y", "label", "labels", "target", "targets", "class", "class_id"]:
            if key in data:
                y_data = data[key]
                break

    kp3 = to_model_keypoints(keypoints, npz_path)
    kp3 = preprocess_keypoints(kp3, conf_thr=missing_conf_thr, ema_decay=ema_decay, file_path=npz_path)
    x_flat = kp3.reshape(kp3.shape[0], -1)
    y_seq = normalize_labels(y_data, seq_len=x_flat.shape[0], file_path=npz_path, label_mapping=label_mapping)
    return x_flat.astype(np.float32), y_seq.astype(np.int64)


def pad_pose_sequences(seq_list: list[np.ndarray]) -> torch.Tensor:
    tensors = [torch.tensor(sequence, dtype=torch.float32) for sequence in seq_list]
    return pad_sequence(tensors, batch_first=True, padding_value=0.0)


def as_75x3(x_flat: np.ndarray) -> np.ndarray:
    return x_flat.reshape(x_flat.shape[0], 75, 3)


def as_flat(x_75x3: np.ndarray) -> np.ndarray:
    return x_75x3.reshape(x_75x3.shape[0], -1)


def clip_label_from_sequence(y_seq: np.ndarray) -> int:
    y_arr = np.asarray(y_seq, dtype=np.int64).reshape(-1)
    if y_arr.size == 0:
        raise ValueError("Encountered an empty label sequence while deriving the clip label.")
    values, counts = np.unique(y_arr, return_counts=True)
    return int(values[np.argmax(counts)])


def print_split_class_counts(
    split_name: str,
    y_sequences: list[np.ndarray],
    inv_label: dict[int, str],
    num_classes: int,
) -> None:
    clip_labels = [clip_label_from_sequence(sequence) for sequence in y_sequences]
    counts = np.bincount(np.asarray(clip_labels, dtype=np.int64), minlength=num_classes)
    total = int(counts.sum())

    print(f"[DEBUG] {split_name} class counts (videos):")
    for class_id in range(num_classes):
        class_name = inv_label.get(class_id, f"class_{class_id}")
        count = int(counts[class_id])
        pct = (100.0 * count / total) if total > 0 else 0.0
        print(f"[DEBUG]   {class_name}: {count} ({pct:.2f}%)")


def gaussian_noise(
    x_flat: np.ndarray,
    y_seq: np.ndarray,
    rng: np.random.Generator,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    x = as_75x3(x_flat).copy()
    x[:, :, :2] += rng.normal(0.0, noise_std, size=x[:, :, :2].shape).astype(np.float32)
    return as_flat(x).astype(np.float32), y_seq


def inplane_rotation(
    x_flat: np.ndarray,
    y_seq: np.ndarray,
    rng: np.random.Generator,
    max_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    x = as_75x3(x_flat).copy()
    theta = np.deg2rad(rng.uniform(-max_deg, max_deg))
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    xy = x[:, :, :2]
    center = np.mean(xy, axis=1, keepdims=True)
    centered = xy - center

    rotated_x = centered[:, :, 0] * cos_theta - centered[:, :, 1] * sin_theta
    rotated_y = centered[:, :, 0] * sin_theta + centered[:, :, 1] * cos_theta

    x[:, :, 0] = rotated_x + center[:, :, 0]
    x[:, :, 1] = rotated_y + center[:, :, 1]
    return as_flat(x).astype(np.float32), y_seq


def temporal_warp(
    x_flat: np.ndarray,
    y_seq: np.ndarray,
    rng: np.random.Generator,
    warp_min: float,
    warp_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    total_frames, feature_dim = x_flat.shape
    if total_frames < 2:
        return x_flat, y_seq

    factor = rng.uniform(warp_min, warp_max)
    warped_len = max(2, int(round(total_frames * factor)))

    old_t = np.arange(total_frames, dtype=np.float32)
    new_t = np.linspace(0, total_frames - 1, warped_len, dtype=np.float32)

    x_new = np.empty((warped_len, feature_dim), dtype=np.float32)
    for feat_idx in range(feature_dim):
        x_new[:, feat_idx] = np.interp(new_t, old_t, x_flat[:, feat_idx])

    indices = np.clip(np.round(new_t).astype(np.int64), 0, total_frames - 1)
    y_new = np.asarray(y_seq, dtype=np.int64)[indices]
    return x_new, y_new


def augment_one_variant(
    x_seq: np.ndarray,
    y_seq: np.ndarray,
    rng: np.random.Generator,
    noise_std: float,
    rotation_deg: float,
    warp_min: float,
    warp_max: float,
    augmentation_probability: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    x_aug = x_seq.copy()
    y_aug = y_seq.copy()

    if rng.random() <= augmentation_probability:
        x_aug, y_aug = temporal_warp(x_aug, y_aug, rng, warp_min, warp_max)
    if rng.random() <= augmentation_probability:
        x_aug, y_aug = inplane_rotation(x_aug, y_aug, rng, rotation_deg)
    if rng.random() <= augmentation_probability:
        x_aug, y_aug = gaussian_noise(x_aug, y_aug, rng, noise_std)

    return x_aug.astype(np.float32), y_aug.astype(np.int64)


def validate_model(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    debug: bool = True,
) -> tuple[float, float]:
    model.eval()
    running_val_loss = 0.0
    correct_val = 0
    total_val = 0

    with torch.no_grad():
        for data, labels, lengths in val_loader:
            data = data.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)

            logits = model(data, lengths)
            loss = criterion(logits, labels)
            running_val_loss += loss.item()

            preds = logits.argmax(dim=1)
            correct_val += int((preds == labels).sum().item())
            total_val += int(labels.size(0))

    val_loss = running_val_loss / len(val_loader)
    val_acc = 100.0 * correct_val / total_val if total_val > 0 else 0.0

    if debug:
        print(f"Validation Loss: {val_loss:.4f}, Val Video Acc: {val_acc:.2f}%")

    return val_loss, val_acc


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    num_epochs: int,
    device: torch.device,
    val_loader: DataLoader | None = None,
    debug: bool = True,
    early_stop_patience: int = 0,
    early_stop_min_delta: float = 0.0,
) -> tuple[list[float], list[float], list[float], list[float], int | None, float]:
    train_losses: list[float] = []
    train_accs: list[float] = []
    val_losses: list[float] = []
    val_accs: list[float] = []
    best_val_loss = float("inf")
    best_epoch: int | None = None
    best_state_dict = None
    no_improve_epochs = 0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for data, labels, lengths in train_loader:
            data = data.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(data, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct_train += int((preds == labels).sum().item())
            total_train += int(labels.size(0))

        epoch_loss = running_loss / len(train_loader)
        train_acc = 100.0 * correct_train / total_train if total_train > 0 else 0.0
        train_losses.append(epoch_loss)
        train_accs.append(train_acc)

        if debug:
            print(f"Epoch [{epoch + 1}/{num_epochs}] Train Loss: {epoch_loss:.4f}, Train Video Acc: {train_acc:.2f}%")

        if val_loader is not None:
            val_loss, val_acc = validate_model(model, val_loader, criterion, device, debug=debug)
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            scheduler.step(val_loss)

            if val_loss < (best_val_loss - early_stop_min_delta):
                best_val_loss = val_loss
                best_epoch = epoch + 1
                best_state_dict = copy.deepcopy(model.state_dict())
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1
        else:
            scheduler.step(epoch_loss)

        if val_loader is not None and early_stop_patience > 0 and no_improve_epochs >= early_stop_patience:
            if debug:
                print(
                    f"[DEBUG] Early stopping triggered at epoch {epoch + 1}. "
                    f"Best val loss: {best_val_loss:.4f}, patience: {early_stop_patience}"
                )
            break

        if debug:
            print("-" * 60)

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        if debug:
            print(
                f"[DEBUG] Restored best model from epoch {best_epoch} "
                f"with val loss {best_val_loss:.4f} for final evaluation."
            )

    return train_losses, train_accs, val_losses, val_accs, best_epoch, best_val_loss


def test_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    debug: bool = True,
) -> tuple[list[int], list[int], float]:
    model.eval()
    all_preds: list[int] = []
    all_true: list[int] = []

    with torch.no_grad():
        for data, labels, lengths in test_loader:
            data = data.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)

            logits = model(data, lengths)
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_true.extend(labels.cpu().tolist())

    accuracy = 100.0 * float((np.asarray(all_true) == np.asarray(all_preds)).mean()) if all_true else 0.0

    if debug:
        print(f"Test Video Accuracy: {accuracy:.2f}%")

    return all_true, all_preds, accuracy


def plot_training_metrics(
    train_losses: list[float],
    train_accs: list[float],
    val_losses: list[float],
    val_accs: list[float],
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib is not installed, skipping training plots.")
        return

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(12, 5))
    plt.plot(epochs, train_losses, label="Training Loss", marker="o")
    if val_losses:
        plt.plot(epochs, val_losses, label="Validation Loss", marker="x")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(12, 5))
    plt.plot(epochs, train_accs, label="Training Accuracy", marker="o")
    if val_accs:
        plt.plot(epochs, val_accs, label="Validation Accuracy", marker="x")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_confusion_matrix(
    all_true: list[int],
    all_preds: list[int],
    label_mapping: dict[str, int],
    title: str,
) -> None:
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
    except ImportError:
        print("[WARN] matplotlib is not installed, skipping confusion matrix plot.")
        return

    num_classes = len(label_mapping)
    labels = list(range(num_classes))
    matrix = confusion_matrix(all_true, all_preds, labels=labels)

    inv_label = {value: key for key, value in label_mapping.items()}
    label_names = [inv_label[index] for index in labels]

    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=label_names)
    display.plot(cmap="Blues", xticks_rotation="vertical")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def predict_clip_labels(
    model: nn.Module,
    x_sequences: list[np.ndarray],
    file_paths: list[str],
    device: torch.device,
    label_mapping: dict[str, int],
) -> list[tuple[str, str]]:
    model.eval()
    inv_label = {value: key for key, value in label_mapping.items()}
    rows: list[tuple[str, str]] = []

    with torch.no_grad():
        for file_path, x_seq in zip(file_paths, x_sequences):
            seq_len = int(x_seq.shape[0])
            x_tensor = torch.tensor(x_seq, dtype=torch.float32, device=device).unsqueeze(0)
            lengths = torch.tensor([seq_len], dtype=torch.long, device=device)
            logits = model(x_tensor, lengths)
            pred_id = int(logits.argmax(dim=1).item())
            rows.append((Path(file_path).name, inv_label.get(pred_id, f"class_{pred_id}")))

    return rows


def write_predictions_csv(csv_path: Path, rows: list[tuple[str, str]]) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["file_name", "predicted_label"])
        writer.writerows(rows)


def remap_legacy_skeleton_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], bool]:
    remapped = dict(state_dict)
    remapped_any = False
    if "fc.weight" in remapped and "classifier.weight" not in remapped:
        remapped["classifier.weight"] = remapped.pop("fc.weight")
        remapped_any = True
    if "fc.bias" in remapped and "classifier.bias" not in remapped:
        remapped["classifier.bias"] = remapped.pop("fc.bias")
        remapped_any = True
    return remapped, remapped_any


def load_checkpoint_payload(checkpoint_path: Path, device: torch.device) -> dict[str, object]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Unsupported checkpoint format in {checkpoint_path}")
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"Invalid model_state_dict in {checkpoint_path}")

    remapped_state_dict, remapped_any = remap_legacy_skeleton_state_dict(state_dict)
    checkpoint = dict(checkpoint)
    checkpoint["model_state_dict"] = remapped_state_dict
    checkpoint["_legacy_state_dict_remapped"] = remapped_any
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a GRU skeleton model for video-level labels.")
    parser.add_argument("--dataset-dir", type=str, default="data/skeleton", help="Directory containing skeleton NPZ files")
    parser.add_argument(
        "--split-file",
        type=str,
        default=None,
        help="Optional path to a shared clip-id split file. If omitted, a split is generated in memory for this run only.",
    )
    parser.add_argument(
        "--overwrite-split",
        action="store_true",
        help="When --split-file is set, regenerate that split file even if it already exists.",
    )
    parser.add_argument("--seed", type=int, default=618650)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--noise-std", type=float, default=2.0)
    parser.add_argument("--rotation-deg", type=float, default=5.0)
    parser.add_argument("--warp-min", type=float, default=0.8)
    parser.add_argument("--warp-max", type=float, default=1.2)
    parser.add_argument(
        "--aug-probability",
        type=float,
        default=0.5,
        help="Independent probability for each augmentation modifier (warp, rotation, noise).",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--missing-conf-thr",
        type=float,
        default=0.3,
        help="Treat a frame as missing when all joints are below this confidence threshold.",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.1,
        help="EMA decay applied to joint coordinates after interpolation.",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=5,
        help="Stop training when validation loss does not improve for N epochs (0 disables).",
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=1e-4,
        help="Minimum validation-loss improvement required to reset early stopping.",
    )
    parser.add_argument("--no-plots", action="store_true", help="Disable matplotlib plots.")
    parser.add_argument(
        "--save-prediction-csv",
        action="store_true",
        help="Write evaluation_predictions.csv and test_predictions.csv.",
    )
    parser.add_argument(
        "--load-model-path",
        type=str,
        default=None,
        help="Optional checkpoint path. When set, the script skips training and evaluates the loaded model.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/skeleton/video",
        help="Directory where best_model.pt, metrics.json, and history.json are written.",
    )
    args = parser.parse_args()

    if args.missing_conf_thr < 0.0:
        raise ValueError("--missing-conf-thr must be >= 0.0")
    if not (0.0 <= args.ema_decay < 1.0):
        raise ValueError("--ema-decay must be in [0.0, 1.0)")
    if not (0.0 <= args.aug_probability <= 1.0):
        raise ValueError("--aug-probability must be in [0.0, 1.0]")
    if args.test_size <= 0.0 or args.val_size < 0.0 or (args.test_size + args.val_size) >= 1.0:
        raise ValueError("Require test_size > 0, val_size >= 0, and test_size + val_size < 1.")

    print("[DEBUG] Starting skeleton video training pipeline")
    print(f"[DEBUG] Args: {args}")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required, but torch.cuda.is_available() is False. "
            "Run this in a CUDA-enabled environment."
        )

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    print(f"[DEBUG] Device: {device}")
    print(f"[DEBUG] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[DEBUG] Torch CUDA version: {torch.version.cuda}")

    set_seed(args.seed)

    dataset_dir = resolve_path_from_script(args.dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset_dir}")
    split_file = resolve_path_from_script(args.split_file) if args.split_file else None
    eval_checkpoint_path = resolve_path_from_script(args.load_model_path) if args.load_model_path else None
    output_dir = resolve_output_dir(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = None
    if eval_checkpoint_path is not None:
        if not eval_checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {args.load_model_path}")
        checkpoint_payload = load_checkpoint_payload(eval_checkpoint_path, device=device)
        if checkpoint_payload.get("_legacy_state_dict_remapped"):
            print("[DEBUG] Remapped legacy skeleton checkpoint keys from fc.* to classifier.*")

    print(f"[DEBUG] Using dataset directory: {dataset_dir}")
    print(f"[DEBUG] Using output directory: {output_dir}")
    if split_file is not None:
        print(f"[DEBUG] Using shared split file: {split_file}")
    else:
        print("[DEBUG] No split file provided; generating a split in memory for this run.")

    all_npz_files = sorted(str(path) for path in dataset_dir.rglob("*.npz"))
    print(f"[DEBUG] Found {len(all_npz_files)} NPZ files")

    x_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []
    valid_file_paths: list[str] = []
    clip_ids_all: list[str] = []
    failed_files: list[tuple[str, str]] = []
    for file_path in all_npz_files:
        try:
            x_seq, y_seq = extract_xy_from_npz(
                file_path,
                BASE_LABEL_MAPPING,
                missing_conf_thr=args.missing_conf_thr,
                ema_decay=args.ema_decay,
            )
            x_all.append(x_seq)
            y_all.append(y_seq)
            valid_file_paths.append(file_path)
            clip_ids_all.append(clip_id_from_skeleton_path(file_path))
        except Exception as exc:
            failed_files.append((file_path, str(exc)))

    if not x_all:
        raise ValueError("No valid samples loaded from the skeleton directory.")

    if failed_files:
        print(f"[DEBUG] Warning: skipped {len(failed_files)} files due to format issues")
        for file_path, error in failed_files[:10]:
            print(f"[DEBUG]   - {file_path}: {error}")

    inv_base_label = {value: key for key, value in BASE_LABEL_MAPPING.items()}
    discovered_ids = sorted({int(value) for seq in y_all for value in np.asarray(seq).reshape(-1)})
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(discovered_ids)}

    y_all = [
        np.array([old_to_new[int(value)] for value in np.asarray(seq).reshape(-1)], dtype=np.int64)
        for seq in y_all
    ]
    label_mapping = {
        inv_base_label.get(old_id, f"class_{old_id}"): new_id
        for old_id, new_id in old_to_new.items()
    }
    if checkpoint_payload is not None:
        checkpoint_label_mapping = checkpoint_payload.get("label_mapping")
        if isinstance(checkpoint_label_mapping, dict):
            checkpoint_label_mapping = {
                str(name): int(index) for name, index in checkpoint_label_mapping.items()
            }
            if checkpoint_label_mapping != label_mapping:
                raise ValueError(
                    "Checkpoint label mapping does not match the current dataset. "
                    f"Checkpoint={checkpoint_label_mapping}, current={label_mapping}"
                )

    print("[DEBUG] Discovered classes in data:")
    for class_name, class_id in sorted(label_mapping.items(), key=lambda item: item[1]):
        print(f"[DEBUG]   {class_id}: {class_name}")

    train_ratio = 1.0 - args.test_size - args.val_size
    if split_file is not None and split_file.exists() and not args.overwrite_split:
        shared_split_ids = load_split_file(split_file)
        train_idx, val_idx, test_idx, skipped_clips = filter_indices_by_split(clip_ids_all, shared_split_ids)
        print(f"[DEBUG] Loaded existing shared split: {split_file}")
        if skipped_clips > 0:
            print(f"[DEBUG] Current skeleton directory has {skipped_clips} clip ids not present in the shared split; skipping them.")
    else:
        shared_split_ids = stratified_split_clip_ids(
            clip_ids_all,
            train_ratio=train_ratio,
            val_ratio=args.val_size,
            test_ratio=args.test_size,
            seed=args.seed,
        )
        train_idx, val_idx, test_idx, skipped_clips = filter_indices_by_split(clip_ids_all, shared_split_ids)
        if split_file is not None:
            save_split_file(split_file, shared_split_ids)
            print(f"[DEBUG] Created shared split file: {split_file}")
        else:
            print("[DEBUG] Generated an in-memory split for this run.")

    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        if split_file is not None:
            raise ValueError(
                "The selected split file produced an empty split for the currently available skeleton clips. "
                "Regenerate the split file or choose a matching dataset."
            )
        raise ValueError(
            "The generated split produced an empty train/val/test partition for the currently available skeleton clips. "
            "Adjust the split ratios or choose a larger dataset."
        )

    x_train_raw = [x_all[index] for index in train_idx]
    y_train_raw = [y_all[index] for index in train_idx]
    x_val_raw = [x_all[index] for index in val_idx]
    y_val_raw = [y_all[index] for index in val_idx]
    x_test_raw = [x_all[index] for index in test_idx]
    y_test_raw = [y_all[index] for index in test_idx]
    val_files = [valid_file_paths[index] for index in val_idx]
    test_files = [valid_file_paths[index] for index in test_idx]

    inv_label = {value: key for key, value in label_mapping.items()}
    num_classes = len(label_mapping)

    print(f"[DEBUG] Split sizes -> train: {len(x_train_raw)}, val: {len(x_val_raw)}, test: {len(x_test_raw)}")
    print_split_class_counts("Train", y_train_raw, inv_label, num_classes)
    print_split_class_counts("Val", y_val_raw, inv_label, num_classes)
    print_split_class_counts("Test", y_test_raw, inv_label, num_classes)

    rng = np.random.default_rng(args.seed)
    x_train_raw = [np.asarray(seq, dtype=np.float32) for seq in x_train_raw]
    y_train_raw = [np.asarray(seq, dtype=np.int64) for seq in y_train_raw]

    augmented_pairs = [
        augment_one_variant(
            x_seq,
            y_seq,
            rng,
            noise_std=args.noise_std,
            rotation_deg=args.rotation_deg,
            warp_min=args.warp_min,
            warp_max=args.warp_max,
            augmentation_probability=args.aug_probability,
        )
        for x_seq, y_seq in zip(x_train_raw, y_train_raw)
    ]
    x_train_raw = [pair[0] for pair in augmented_pairs]
    y_train_raw = [pair[1] for pair in augmented_pairs]

    print(
        f"[DEBUG] Augmentation complete (single pass per video). "
        f"Train clips after augmentation: {len(x_train_raw)}; "
        f"per-modifier probability={args.aug_probability}"
    )

    y_train_clip = np.array([clip_label_from_sequence(seq) for seq in y_train_raw], dtype=np.int64)
    y_val_clip = np.array([clip_label_from_sequence(seq) for seq in y_val_raw], dtype=np.int64)
    y_test_clip = np.array([clip_label_from_sequence(seq) for seq in y_test_raw], dtype=np.int64)

    len_train = torch.tensor([seq.shape[0] for seq in x_train_raw], dtype=torch.long)
    len_val = torch.tensor([seq.shape[0] for seq in x_val_raw], dtype=torch.long)
    len_test = torch.tensor([seq.shape[0] for seq in x_test_raw], dtype=torch.long)

    x_train = pad_pose_sequences(x_train_raw)
    y_train = torch.tensor(y_train_clip, dtype=torch.long)
    x_val = pad_pose_sequences(x_val_raw)
    y_val = torch.tensor(y_val_clip, dtype=torch.long)
    x_test = pad_pose_sequences(x_test_raw)
    y_test = torch.tensor(y_test_clip, dtype=torch.long)

    print(f"[DEBUG] X_train shape: {tuple(x_train.shape)}, y_train shape: {tuple(y_train.shape)}")
    print(f"[DEBUG] X_val shape: {tuple(x_val.shape)}, y_val shape: {tuple(y_val.shape)}")
    print(f"[DEBUG] X_test shape: {tuple(x_test.shape)}, y_test shape: {tuple(y_test.shape)}")

    loader_workers = max(0, int(args.num_workers))
    train_loader = DataLoader(
        TensorDataset(x_train, y_train, len_train),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=loader_workers,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val, len_val),
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=loader_workers,
    )
    test_loader = DataLoader(
        TensorDataset(x_test, y_test, len_test),
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=loader_workers,
    )

    input_size = int(checkpoint_payload.get("input_size", 75 * 3)) if checkpoint_payload is not None else 75 * 3
    hidden_size = int(checkpoint_payload.get("hidden_size", 64)) if checkpoint_payload is not None else 64
    num_layers = int(checkpoint_payload.get("num_layers", 2)) if checkpoint_payload is not None else 2
    dropout = float(checkpoint_payload.get("dropout", 0.2)) if checkpoint_payload is not None else 0.2
    bidirectional = bool(checkpoint_payload.get("bidirectional", True)) if checkpoint_payload is not None else True
    model_name = "gru_video"

    print(
        f"[DEBUG] Model config -> input_size={input_size}, hidden_size={hidden_size}, "
        f"num_layers={num_layers}, num_classes={num_classes}, "
        f"bidirectional={bidirectional}, dropout={dropout}"
    )

    model = SkeletonVideoClassifier(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_classes=num_classes,
        dropout=dropout,
        bidirectional=bidirectional,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    best_ckpt_path = output_dir / "best_model.pt"
    if checkpoint_payload is not None:
        print(f"[DEBUG] Evaluation-only mode. Loading checkpoint: {eval_checkpoint_path}")
        model.load_state_dict(checkpoint_payload["model_state_dict"])
        train_losses = []
        train_accs = []
        val_losses = []
        val_accs = []
        best_epoch = checkpoint_payload.get("selected_epoch_for_test")
        best_val_loss = float(checkpoint_payload.get("best_validation_loss")) if checkpoint_payload.get("best_validation_loss") is not None else float("nan")
        completed_epochs = int(best_epoch) if best_epoch is not None else 0
        selected_epoch = int(best_epoch) if best_epoch is not None else 0
        best_ckpt_path = eval_checkpoint_path
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

        train_losses, train_accs, val_losses, val_accs, best_epoch, best_val_loss = train_model(
            model,
            train_loader,
            criterion,
            optimizer,
            scheduler,
            args.epochs,
            device,
            val_loader=val_loader,
            debug=True,
            early_stop_patience=args.early_stop_patience,
            early_stop_min_delta=args.early_stop_min_delta,
        )

        completed_epochs = len(train_losses)
        selected_epoch = int(best_epoch) if best_epoch is not None else int(completed_epochs)

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model": model_name,
                "seed": int(args.seed),
                "selected_epoch_for_test": selected_epoch,
                "best_validation_loss": float(best_val_loss) if val_losses else None,
                "label_mapping": label_mapping,
                "input_size": int(input_size),
                "hidden_size": int(hidden_size),
                "num_layers": int(num_layers),
                "dropout": float(dropout),
                "bidirectional": bool(bidirectional),
                "num_classes": int(num_classes),
            },
            best_ckpt_path,
        )
        print(f"[DEBUG] Saved best model checkpoint: {best_ckpt_path}")

    all_true, all_preds, test_video_acc = test_model(model, test_loader, device, debug=True)

    labels = list(range(num_classes))
    label_names = [inv_label[index] for index in labels]
    cm = confusion_matrix(all_true, all_preds, labels=labels)
    report_dict = classification_report(
        all_true,
        all_preds,
        labels=labels,
        target_names=label_names,
        zero_division=0,
        output_dict=True,
    )
    final_val_acc = float(val_accs[-1]) if val_accs else None
    best_val_acc = float(val_accs[selected_epoch - 1]) if val_accs and selected_epoch > 0 else None
    serialized_best_val_loss = None if not np.isfinite(best_val_loss) else float(best_val_loss)

    print("\n[DEBUG] Classification Report:")
    print(
        classification_report(
            all_true,
            all_preds,
            labels=labels,
            target_names=label_names,
            zero_division=0,
        )
    )
    print(f"[DEBUG] Test metrics summary -> video_acc: {test_video_acc:.2f}%")

    history_payload = [
        {
            "epoch": epoch_index + 1,
            "train_loss": float(train_losses[epoch_index]),
            "train_accuracy": float(train_accs[epoch_index]),
            "val_loss": float(val_losses[epoch_index]) if epoch_index < len(val_losses) else None,
            "val_accuracy": float(val_accs[epoch_index]) if epoch_index < len(val_accs) else None,
        }
        for epoch_index in range(len(train_losses))
    ]
    metrics_payload = {
        "modality": "skeleton",
        "task_level": "video",
        "model_name": model_name,
        "seed": int(args.seed),
        "epochs_requested": int(args.epochs),
        "epochs_completed": int(completed_epochs),
        "selected_epoch_for_test": selected_epoch,
        "best_val_loss": serialized_best_val_loss,
        "best_val_accuracy": best_val_acc,
        "final_val_accuracy": final_val_acc,
        "test_accuracy": float(test_video_acc),
        "best_model_path": str(best_ckpt_path),
        "evaluation_checkpoint_path": str(best_ckpt_path),
        "evaluation_only": checkpoint_payload is not None,
        "best_validation_loss": serialized_best_val_loss,
        "best_validation_video_accuracy": best_val_acc,
        "final_validation_video_accuracy": final_val_acc,
        "test_video_accuracy": float(test_video_acc),
        "class_names": label_names,
        "label_mapping": label_mapping,
        "per_class_metrics": report_dict,
        "confusion_matrix_labels": label_names,
        "confusion_matrix": cm.tolist(),
    }
    metrics_path = output_dir / "metrics.json"
    history_path = output_dir / "history.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)
    with history_path.open("w", encoding="utf-8") as handle:
        json.dump(history_payload, handle, indent=2)
    print(f"[DEBUG] Saved metrics JSON: {metrics_path}")
    print(f"[DEBUG] Saved history JSON: {history_path}")

    if not args.no_plots:
        plot_training_metrics(train_losses, train_accs, val_losses, val_accs)
        plot_confusion_matrix(
            all_true,
            all_preds,
            label_mapping,
            title=f"Confusion Matrix ({model_name}, epochs={completed_epochs}, seed={args.seed})",
        )

    if args.save_prediction_csv:
        eval_rows = predict_clip_labels(model, x_val_raw, val_files, device, label_mapping)
        test_rows = predict_clip_labels(model, x_test_raw, test_files, device, label_mapping)

        eval_csv_path = output_dir / "evaluation_predictions.csv"
        test_csv_path = output_dir / "test_predictions.csv"
        write_predictions_csv(eval_csv_path, eval_rows)
        write_predictions_csv(test_csv_path, test_rows)

        print(f"[DEBUG] Saved evaluation predictions: {eval_csv_path}")
        print(f"[DEBUG] Saved test predictions: {test_csv_path}")
    else:
        print("[DEBUG] Prediction CSV export disabled (use --save-prediction-csv to enable).")

    print("[DEBUG] Completed.")


if __name__ == "__main__":
    main()
