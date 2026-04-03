from __future__ import annotations

"""Train a GRU-based optical-flow model for one label per video."""

import argparse
import csv
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset


FLOW_KEY = "flow"
DEFAULT_SPLIT_FILENAME = "split.json"


@dataclass
class FlowSample:
	path: Path
	clip_id: str
	label_name: str
	label_index: int


def resolve_device(device: str | None) -> torch.device:
	if device is not None:
		return torch.device(device)
	return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_device_debug_info(device: torch.device) -> None:
	print(f"[DEBUG] torch.__version__={torch.__version__}")
	print(f"[DEBUG] torch.cuda.is_available()={torch.cuda.is_available()}")
	print(f"[DEBUG] torch.cuda.device_count()={torch.cuda.device_count()}")
	print(f"[DEBUG] Selected device: {device}")

	if device.type == "cuda":
		device_index = device.index if device.index is not None else torch.cuda.current_device()
		device_name = torch.cuda.get_device_name(device_index)
		properties = torch.cuda.get_device_properties(device_index)
		total_memory_gb = properties.total_memory / (1024 ** 3)
		print(f"[DEBUG] Active CUDA index={device_index}, name={device_name}")
		print(f"[DEBUG] CUDA capability={properties.major}.{properties.minor}, VRAM={total_memory_gb:.2f} GB")
	else:
		print("[WARN] Using CPU. Pass --device cuda (or cuda:0) to force GPU when available.")


def set_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


def discover_flow_files(flow_dir: Path) -> list[Path]:
	return sorted(path for path in flow_dir.glob("*_flow.npz") if path.is_file())


def infer_label_name(flow_file: Path) -> str:
	stem = flow_file.stem
	match = re.match(r"^([A-Za-z]+)\d*_flow$", stem)
	if match is None:
		raise ValueError(
			f"Could not infer label from filename '{flow_file.name}'. "
			"Expected format like 'g1_flow.npz' or 'i12_flow.npz'."
		)
	return match.group(1).lower()


def clip_id_from_flow_path(flow_path: Path) -> str:
	stem = flow_path.stem
	if stem.endswith("_flow"):
		stem = stem[: -len("_flow")]
	return stem.lower()


def build_label_mapping(flow_files: list[Path]) -> dict[str, int]:
	label_names = sorted({infer_label_name(path) for path in flow_files})
	if len(label_names) < 2:
		raise ValueError(
			f"Need at least 2 classes for training, but found {len(label_names)}: {label_names}"
		)
	return {name: index for index, name in enumerate(label_names)}


def build_samples(flow_files: list[Path], label_to_index: dict[str, int]) -> list[FlowSample]:
	samples: list[FlowSample] = []
	for path in flow_files:
		label_name = infer_label_name(path)
		samples.append(
			FlowSample(
				path=path,
				clip_id=clip_id_from_flow_path(path),
				label_name=label_name,
				label_index=label_to_index[label_name],
			)
		)
	return samples


def stratified_split_indices(
	samples: list[FlowSample],
	train_ratio: float,
	val_ratio: float,
	test_ratio: float,
	seed: int,
) -> dict[str, list[int]]:
	if train_ratio <= 0 or val_ratio < 0 or test_ratio <= 0:
		raise ValueError("Ratios must satisfy train > 0, val >= 0, test > 0.")
	total = train_ratio + val_ratio + test_ratio
	if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
		raise ValueError(f"Ratios must sum to 1.0, got {total}")

	rng = random.Random(seed)
	by_label: dict[int, list[int]] = {}
	for index, sample in enumerate(samples):
		by_label.setdefault(sample.label_index, []).append(index)

	train_indices: list[int] = []
	val_indices: list[int] = []
	test_indices: list[int] = []

	for label_index in sorted(by_label):
		label_indices = by_label[label_index]
		rng.shuffle(label_indices)
		n = len(label_indices)

		n_train = int(round(n * train_ratio))
		n_val = int(round(n * val_ratio))
		if n_train == n:
			n_train = n - 1
		n_val = min(n_val, n - n_train)
		n_test = n - n_train - n_val

		if n_test == 0:
			if n_val > 0:
				n_val -= 1
			elif n_train > 1:
				n_train -= 1
			n_test = n - n_train - n_val

		if n_train <= 0 or n_test <= 0:
			raise ValueError(
				"Not enough samples per class for requested split. "
				f"Class index {label_index} has only {n} items."
			)

		train_indices.extend(label_indices[:n_train])
		val_indices.extend(label_indices[n_train:n_train + n_val])
		test_indices.extend(label_indices[n_train + n_val:])

	rng.shuffle(train_indices)
	rng.shuffle(val_indices)
	rng.shuffle(test_indices)

	return {
		"train": train_indices,
		"val": val_indices,
		"test": test_indices,
	}


def save_split_file(
	split_path: Path,
	samples: list[FlowSample],
	split_indices: dict[str, list[int]],
) -> None:
	payload = {
		"split_key": "clip_id",
		"splits": {
			name: sorted({samples[index].clip_id for index in indices})
			for name, indices in split_indices.items()
		},
	}
	split_path.parent.mkdir(parents=True, exist_ok=True)
	split_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_split_file(split_path: Path) -> dict[str, list[str]]:
	payload = json.loads(split_path.read_text(encoding="utf-8"))
	splits: dict[str, list[str]] = {}
	for split_name, file_names in payload["splits"].items():
		splits[split_name] = [normalize_split_entry(str(name)) for name in file_names]
	return splits


def normalize_split_entry(entry: str) -> str:
	stem = Path(str(entry)).stem.lower()
	for suffix in ["_flow", "_mediapipe", "_openpose", "_mmpose", "_openpifpaf"]:
		if stem.endswith(suffix):
			return stem[: -len(suffix)]
	return stem


class OpticalFlowSequenceDataset(Dataset):
	def __init__(
		self,
		samples: list[FlowSample],
		sample_take_frames: int = 16,
		sample_skip_frames: int = 5,
		max_frames: int | None = None,
		augment: bool = False,
		augmentation_probability: float = 0.5,
		noise_std: float = 0.0,
		max_rotation_deg: float = 0.0,
		max_temporal_warp: float = 0.0,
	) -> None:
		if sample_take_frames <= 0:
			raise ValueError(f"sample_take_frames must be >= 1, got {sample_take_frames}")
		if sample_skip_frames < 0:
			raise ValueError(f"sample_skip_frames must be >= 0, got {sample_skip_frames}")
		if augmentation_probability < 0.0 or augmentation_probability > 1.0:
			raise ValueError(f"augmentation_probability must be in [0, 1], got {augmentation_probability}")
		if noise_std < 0.0:
			raise ValueError(f"noise_std must be >= 0, got {noise_std}")
		if max_rotation_deg < 0.0:
			raise ValueError(f"max_rotation_deg must be >= 0, got {max_rotation_deg}")
		if max_temporal_warp < 0.0:
			raise ValueError(f"max_temporal_warp must be >= 0, got {max_temporal_warp}")

		self.samples = samples
		self.sample_take_frames = sample_take_frames
		self.sample_skip_frames = sample_skip_frames
		self.max_frames = max_frames
		self.augment = augment
		self.augmentation_probability = augmentation_probability
		self.noise_std = noise_std
		self.max_rotation_deg = max_rotation_deg
		self.max_temporal_warp = max_temporal_warp

	def __len__(self) -> int:
		return len(self.samples)

	def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int, str]:
		sample = self.samples[index]
		loaded = np.load(sample.path)
		if FLOW_KEY not in loaded:
			raise KeyError(f"Missing '{FLOW_KEY}' in file: {sample.path}")

		flow_array = loaded[FLOW_KEY].astype(np.float32)
		if flow_array.ndim != 4 or flow_array.shape[-1] != 2:
			raise ValueError(f"Unexpected flow shape {flow_array.shape} in {sample.path}")

		temporal_density_scale = 1.0
		if self.augment and self.max_temporal_warp > 0.0 and random.random() <= self.augmentation_probability:
			temporal_density_scale = random.uniform(
				max(0.1, 1.0 - self.max_temporal_warp),
				1.0 + self.max_temporal_warp,
			)

		flow_array = self._sample_take_skip(flow_array, temporal_density_scale)
		if self.max_frames is not None:
			flow_array = flow_array[: self.max_frames]
		if flow_array.shape[0] <= 0:
			raise ValueError(
				f"No frames left after stride/max_frames for {sample.path}. "
				f"max_frames={self.max_frames}"
			)

		flow_tensor = torch.from_numpy(flow_array).permute(0, 3, 1, 2).contiguous()
		flow_tensor = self._apply_augmentations(flow_tensor)
		label_tensor = torch.tensor(sample.label_index, dtype=torch.long)
		sequence_length = int(flow_tensor.shape[0])
		return flow_tensor, label_tensor, sequence_length, sample.path.name

	def _sample_take_skip(self, flow_array: np.ndarray, temporal_density_scale: float) -> np.ndarray:
		total_frames = int(flow_array.shape[0])
		if total_frames <= 0:
			return flow_array

		effective_take = max(1, int(round(self.sample_take_frames * temporal_density_scale)))
		effective_skip = max(0, int(round(self.sample_skip_frames / temporal_density_scale)))

		selected_indices: list[int] = []
		cursor = 0
		while cursor < total_frames:
			take_end = min(total_frames, cursor + effective_take)
			selected_indices.extend(range(cursor, take_end))
			cursor = take_end + effective_skip

		if not selected_indices:
			selected_indices = [0]
		return flow_array[selected_indices]

	def _apply_augmentations(self, flow_tensor: torch.Tensor) -> torch.Tensor:
		if not self.augment:
			return flow_tensor
		if random.random() > self.augmentation_probability:
			return flow_tensor

		augmented = flow_tensor
		if self.max_rotation_deg > 0.0:
			augmented = self._rotate_flow_field(augmented)
		if self.noise_std > 0.0:
			augmented = augmented + torch.randn_like(augmented) * self.noise_std
		return augmented

	def _rotate_flow_field(self, flow_tensor: torch.Tensor) -> torch.Tensor:
		time_steps, _, height, width = flow_tensor.shape
		if time_steps == 0:
			return flow_tensor

		angle_deg = random.uniform(-self.max_rotation_deg, self.max_rotation_deg)
		if abs(angle_deg) < 1e-6:
			return flow_tensor

		angle_rad = math.radians(angle_deg)
		cos_theta = math.cos(angle_rad)
		sin_theta = math.sin(angle_rad)

		theta = torch.tensor(
			[[cos_theta, -sin_theta, 0.0], [sin_theta, cos_theta, 0.0]],
			dtype=flow_tensor.dtype,
		).unsqueeze(0).repeat(time_steps, 1, 1)

		grid = F.affine_grid(theta, size=(time_steps, 2, height, width), align_corners=False)
		rotated = F.grid_sample(
			flow_tensor,
			grid,
			mode="bilinear",
			padding_mode="zeros",
			align_corners=False,
		)

		u = rotated[:, 0].clone()
		v = rotated[:, 1].clone()
		rotated[:, 0] = cos_theta * u - sin_theta * v
		rotated[:, 1] = sin_theta * u + cos_theta * v
		return rotated


def collate_variable_length_batch(
	batch: list[tuple[torch.Tensor, torch.Tensor, int, str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
	flows, labels, lengths, names = zip(*batch)
	max_length = max(lengths)
	batch_size = len(flows)
	channels = flows[0].shape[1]
	max_height = max(flow.shape[2] for flow in flows)
	max_width = max(flow.shape[3] for flow in flows)

	padded = torch.zeros((batch_size, max_length, channels, max_height, max_width), dtype=flows[0].dtype)
	for i, flow in enumerate(flows):
		time_steps, _, height, width = flow.shape
		padded[i, :time_steps, :, :height, :width] = flow

	return (
		padded,
		torch.stack(labels, dim=0),
		torch.tensor(lengths, dtype=torch.long),
		list(names),
	)


class OpticalFlowVideoClassifier(nn.Module):
	def __init__(self, num_classes: int, cnn_feature_dim: int = 16, gru_hidden_size: int = 16) -> None:
		super().__init__()
		self.encoder = nn.Sequential(
			nn.Conv2d(2, 8, kernel_size=3, stride=2, padding=1),
			nn.ReLU(inplace=True),
			nn.Conv2d(8, 12, kernel_size=3, stride=2, padding=1),
			nn.ReLU(inplace=True),
			nn.AdaptiveAvgPool2d((1, 1)),
		)
		self.project = nn.Linear(12, cnn_feature_dim)
		self.dropout = nn.Dropout(p=0.2)
		self.gru = nn.GRU(
			input_size=cnn_feature_dim,
			hidden_size=gru_hidden_size,
			num_layers=2,
			batch_first=True,
		)
		self.classifier = nn.Linear(gru_hidden_size, num_classes)

	def forward(self, flows: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
		batch_size, time_steps, channels, height, width = flows.shape
		flattened = flows.reshape(batch_size * time_steps, channels, height, width)
		encoded = self.encoder(flattened).reshape(batch_size * time_steps, -1)
		frame_features = self.project(encoded).reshape(batch_size, time_steps, -1)
		frame_features = self.dropout(frame_features)

		packed = pack_padded_sequence(
			frame_features,
			lengths.cpu(),
			batch_first=True,
			enforce_sorted=False,
		)
		_, hidden_state = self.gru(packed)
		logits = self.classifier(hidden_state[-1])
		return logits


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
	predictions = torch.argmax(logits, dim=1)
	correct = (predictions == labels).sum().item()
	return correct / max(labels.shape[0], 1)


def predict_dataset_labels(
	model: nn.Module,
	data_loader: DataLoader,
	device: torch.device,
	max_spatial_size: int | None,
	normalization_mean: tuple[float, float] | None,
	normalization_std: tuple[float, float] | None,
	normalization_epsilon: float,
	use_amp: bool,
	index_to_label: dict[int, str],
) -> list[tuple[str, str]]:
	model.eval()
	autocast_enabled = bool(use_amp and device.type == "cuda")
	rows: list[tuple[str, str]] = []

	with torch.no_grad():
		for flows, labels, lengths, names in data_loader:
			flows, _, _ = maybe_downsample_flows(flows, max_spatial_size=max_spatial_size)
			flows = maybe_normalize_flows(
				flows,
				normalization_mean=normalization_mean,
				normalization_std=normalization_std,
				normalization_epsilon=normalization_epsilon,
			)
			flows = flows.to(device, non_blocking=True)
			with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=autocast_enabled):
				logits = model(flows, lengths)

			predictions = torch.argmax(logits, dim=1).detach().cpu().tolist()
			for name, pred_id in zip(names, predictions):
				rows.append((name, index_to_label.get(int(pred_id), f"class_{int(pred_id)}")))

	return rows


def write_predictions_csv(csv_path: Path, rows: list[tuple[str, str]]) -> None:
	with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
		writer = csv.writer(csv_file)
		writer.writerow(["file_name", "predicted_label"])
		writer.writerows(rows)


def load_checkpoint_payload(checkpoint_path: Path, device: torch.device) -> dict[str, object]:
	checkpoint = torch.load(checkpoint_path, map_location=device)
	if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
		raise ValueError(f"Unsupported checkpoint format in {checkpoint_path}")
	return checkpoint


def maybe_downsample_flows(flows: torch.Tensor, max_spatial_size: int | None) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
	original_h, original_w = int(flows.shape[-2]), int(flows.shape[-1])
	if max_spatial_size is None or max(original_h, original_w) <= max_spatial_size:
		return flows, (original_h, original_w), (original_h, original_w)

	scale = max_spatial_size / float(max(original_h, original_w))
	new_h = max(1, int(round(original_h * scale)))
	new_w = max(1, int(round(original_w * scale)))

	batch_size, time_steps, channels = int(flows.shape[0]), int(flows.shape[1]), int(flows.shape[2])
	reshaped = flows.reshape(batch_size * time_steps, channels, original_h, original_w)
	resized = F.interpolate(reshaped, size=(new_h, new_w), mode="bilinear", align_corners=False)
	resized = resized.reshape(batch_size, time_steps, channels, new_h, new_w)
	return resized, (original_h, original_w), (new_h, new_w)


def maybe_normalize_flows(
	flows: torch.Tensor,
	normalization_mean: tuple[float, float] | None,
	normalization_std: tuple[float, float] | None,
	normalization_epsilon: float,
) -> torch.Tensor:
	if normalization_mean is None or normalization_std is None:
		return flows

	mean_u, mean_v = normalization_mean
	std_u, std_v = normalization_std
	flows = flows.clone()
	flows[:, :, 0, :, :] = (flows[:, :, 0, :, :] - mean_u) / (std_u + normalization_epsilon)
	flows[:, :, 1, :, :] = (flows[:, :, 1, :, :] - mean_v) / (std_v + normalization_epsilon)
	return flows


def run_epoch(
	model: nn.Module,
	data_loader: DataLoader,
	criterion: nn.Module,
	optimizer: torch.optim.Optimizer | None,
	device: torch.device,
	max_grad_norm: float | None,
	epoch_index: int,
	phase_name: str,
	max_spatial_size: int | None,
	normalization_mean: tuple[float, float] | None,
	normalization_std: tuple[float, float] | None,
	normalization_epsilon: float,
	use_amp: bool,
	scaler: torch.amp.GradScaler | None,
) -> tuple[float, float]:
	is_training = optimizer is not None
	model.train(mode=is_training)
	autocast_enabled = bool(use_amp and device.type == "cuda")

	total_loss = 0.0
	total_correct = 0
	total_examples = 0

	for batch_index, (flows, labels, lengths, names) in enumerate(data_loader):
		batch_start = time.perf_counter()
		print(f"[DEBUG] Epoch {epoch_index:03d} [{phase_name}] batch {batch_index + 1}/{len(data_loader)} start")
		flows, original_size, used_size = maybe_downsample_flows(flows, max_spatial_size=max_spatial_size)
		flows = maybe_normalize_flows(
			flows,
			normalization_mean=normalization_mean,
			normalization_std=normalization_std,
			normalization_epsilon=normalization_epsilon,
		)
		flows = flows.to(device, non_blocking=True)
		labels = labels.to(device, non_blocking=True)

		if batch_index == 0:
			print(
				f"[DEBUG] Epoch {epoch_index:03d} [{phase_name}] "
				f"first batch: names={names[:3]}, flow_shape={tuple(flows.shape)}, "
				f"labels_shape={tuple(labels.shape)}, lengths_shape={tuple(lengths.shape)}"
			)
			print(
				f"[DEBUG] Epoch {epoch_index:03d} [{phase_name}] "
				f"spatial size: original={original_size}, used={used_size}, amp={autocast_enabled}"
			)
			print(
				f"[DEBUG] Epoch {epoch_index:03d} [{phase_name}] "
				f"tensor devices: flows={flows.device}, labels={labels.device}, lengths={lengths.device}"
			)

		if is_training:
			optimizer.zero_grad(set_to_none=True)

		try:
			with torch.set_grad_enabled(is_training):
				with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=autocast_enabled):
					logits = model(flows, lengths)
					loss = criterion(logits, labels)

				if is_training:
					if scaler is not None and autocast_enabled:
						scaler.scale(loss).backward()
						if max_grad_norm is not None:
							scaler.unscale_(optimizer)
							torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
						scaler.step(optimizer)
						scaler.update()
					else:
						loss.backward()
						if max_grad_norm is not None:
							torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
						optimizer.step()
		except RuntimeError as error:
			error_text = str(error).lower()
			if "out of memory" in error_text:
				print(
					"[ERROR] CUDA out of memory during forward/backward. "
					"Try reducing --max-spatial-size (e.g. 160), keep --batch-size 1, and use --amp."
				)
				torch.cuda.empty_cache()
			raise

		batch_size = labels.shape[0]
		batch_acc = compute_accuracy(logits, labels)
		total_loss += float(loss.item()) * batch_size
		total_correct += int((torch.argmax(logits, dim=1) == labels).sum().item())
		total_examples += batch_size
		batch_duration = time.perf_counter() - batch_start
		print(
			f"[DEBUG] Epoch {epoch_index:03d} [{phase_name}] batch {batch_index + 1}/{len(data_loader)} done "
			f"in {batch_duration:.2f}s, loss={float(loss.item()):.4f}, acc={batch_acc:.4f}"
		)

	if total_examples == 0:
		return 0.0, 0.0

	return total_loss / total_examples, total_correct / total_examples


def build_split_from_existing_file(
	split_path: Path,
	flow_dir: Path,
	label_to_index: dict[str, int],
) -> tuple[list[FlowSample], list[FlowSample], list[FlowSample], int]:
	split_clip_ids = load_split_file(split_path)

	by_clip_id: dict[str, list[FlowSample]] = {}
	for sample in build_samples(discover_flow_files(flow_dir), label_to_index):
		by_clip_id.setdefault(sample.clip_id, []).append(sample)

	result: dict[str, list[FlowSample]] = {"train": [], "val": [], "test": []}
	for split_name in ["train", "val", "test"]:
		for clip_id in split_clip_ids.get(split_name, []):
			result[split_name].extend(by_clip_id.get(clip_id, []))

	all_split_ids = set()
	for split_name in ["train", "val", "test"]:
		all_split_ids.update(split_clip_ids.get(split_name, []))
	skipped_count = sum(1 for clip_id in by_clip_id if clip_id not in all_split_ids)

	return result["train"], result["val"], result["test"], skipped_count


def subsample_split_fraction_by_class(
	samples: list[FlowSample],
	label_to_index: dict[str, int],
	fraction: float,
	seed: int,
	split_name: str,
) -> list[FlowSample]:
	if not samples:
		return []
	if fraction <= 0.0 or fraction > 1.0:
		raise ValueError(f"fraction must be in (0, 1], got {fraction}")

	rng = random.Random(seed)
	by_label: dict[int, list[FlowSample]] = {index: [] for index in label_to_index.values()}
	for sample in samples:
		by_label[sample.label_index].append(sample)

	selected: list[FlowSample] = []
	for label_name, label_index in sorted(label_to_index.items(), key=lambda item: item[1]):
		class_samples = by_label[label_index]
		if not class_samples:
			continue
		rng.shuffle(class_samples)
		count = max(1, int(round(len(class_samples) * fraction)))
		count = min(count, len(class_samples))
		selected.extend(class_samples[:count])
		print(
			f"[DEBUG] small-run {split_name}: class '{label_name}' kept {count}/{len(class_samples)} samples"
		)

	rng.shuffle(selected)
	return selected


def print_split_class_distribution(
	train_samples: list[FlowSample],
	val_samples: list[FlowSample],
	test_samples: list[FlowSample],
	label_to_index: dict[str, int],
) -> None:
	index_to_label = {index: name for name, index in label_to_index.items()}
	splits = {
		"train": train_samples,
		"val": val_samples,
		"test": test_samples,
	}

	for split_name, split_samples in splits.items():
		total = len(split_samples)
		if total == 0:
			print(f"[DEBUG] Split class distribution [{split_name}]: empty split")
			continue

		counts: dict[int, int] = {label_index: 0 for label_index in index_to_label}
		for sample in split_samples:
			counts[sample.label_index] = counts.get(sample.label_index, 0) + 1

		parts: list[str] = []
		for label_index in sorted(index_to_label):
			label_name = index_to_label[label_index]
			count = counts.get(label_index, 0)
			percentage = (count / total) * 100.0
			parts.append(f"{label_name}={count}/{total} ({percentage:.2f}%)")

		print(f"[DEBUG] Split class distribution [{split_name}]: " + ", ".join(parts))


def compute_global_flow_channel_stats(
	samples: list[FlowSample],
	sample_take_frames: int,
	sample_skip_frames: int,
	max_frames: int | None,
	max_spatial_size: int | None,
) -> tuple[tuple[float, float], tuple[float, float]]:
	if not samples:
		raise ValueError("Cannot compute normalization stats from an empty sample list.")

	start_time = time.perf_counter()
	report_every = max(1, len(samples) // 10)
	print(
		"[DEBUG] Computing global flow normalization stats: "
		f"samples={len(samples)}, take={sample_take_frames}, skip={sample_skip_frames}, "
		f"max_frames={max_frames}, max_spatial_size={max_spatial_size}"
	)

	total_count = 0
	sum_u = 0.0
	sum_v = 0.0
	sum_sq_u = 0.0
	sum_sq_v = 0.0

	for sample_index, sample in enumerate(samples, start=1):
		loaded = np.load(sample.path)
		if FLOW_KEY not in loaded:
			raise KeyError(f"Missing '{FLOW_KEY}' in file: {sample.path}")

		flow_array = loaded[FLOW_KEY].astype(np.float32)
		if flow_array.ndim != 4 or flow_array.shape[-1] != 2:
			raise ValueError(f"Unexpected flow shape {flow_array.shape} in {sample.path}")

		effective_take = max(1, int(sample_take_frames))
		effective_skip = max(0, int(sample_skip_frames))
		selected_indices: list[int] = []
		cursor = 0
		total_frames = int(flow_array.shape[0])
		while cursor < total_frames:
			take_end = min(total_frames, cursor + effective_take)
			selected_indices.extend(range(cursor, take_end))
			cursor = take_end + effective_skip
		if not selected_indices:
			selected_indices = [0]

		flow_array = flow_array[selected_indices]
		if max_frames is not None:
			flow_array = flow_array[: max_frames]
		if flow_array.shape[0] <= 0:
			continue

		flow_tensor = torch.from_numpy(flow_array).permute(0, 3, 1, 2).contiguous().unsqueeze(0)
		flow_tensor, _, _ = maybe_downsample_flows(flow_tensor, max_spatial_size=max_spatial_size)

		u_values = flow_tensor[:, :, 0, :, :]
		v_values = flow_tensor[:, :, 1, :, :]
		count = int(u_values.numel())
		total_count += count

		sum_u += float(u_values.double().sum().item())
		sum_v += float(v_values.double().sum().item())
		sum_sq_u += float((u_values.double() ** 2).sum().item())
		sum_sq_v += float((v_values.double() ** 2).sum().item())

		if sample_index % report_every == 0 or sample_index == len(samples):
			elapsed = time.perf_counter() - start_time
			progress_pct = (sample_index / len(samples)) * 100.0
			print(
				"[DEBUG] Normalization stats progress: "
				f"{sample_index}/{len(samples)} samples ({progress_pct:.1f}%), "
				f"processed_pixels={total_count}, elapsed={elapsed:.1f}s"
			)

	if total_count <= 0:
		raise ValueError("No pixels available to compute normalization stats.")

	mean_u = sum_u / total_count
	mean_v = sum_v / total_count
	var_u = max(0.0, (sum_sq_u / total_count) - (mean_u * mean_u))
	var_v = max(0.0, (sum_sq_v / total_count) - (mean_v * mean_v))
	std_u = math.sqrt(var_u)
	std_v = math.sqrt(var_v)
	elapsed_total = time.perf_counter() - start_time
	print(f"[DEBUG] Completed global normalization stats in {elapsed_total:.1f}s")

	return (mean_u, mean_v), (std_u, std_v)


def save_flow_normalization_stats(
	stats_path: Path,
	normalization_mean: tuple[float, float],
	normalization_std: tuple[float, float],
	epsilon: float,
) -> None:
	payload = {
		"mean": [float(normalization_mean[0]), float(normalization_mean[1])],
		"std": [float(normalization_std[0]), float(normalization_std[1])],
		"epsilon": float(epsilon),
	}
	stats_path.parent.mkdir(parents=True, exist_ok=True)
	stats_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_flow_normalization_stats(stats_path: Path) -> tuple[tuple[float, float], tuple[float, float], float]:
	payload = json.loads(stats_path.read_text(encoding="utf-8"))
	mean = payload.get("mean")
	std = payload.get("std")
	epsilon = float(payload.get("epsilon", 1e-6))
	if not isinstance(mean, list) or len(mean) != 2:
		raise ValueError(f"Invalid normalization mean in stats file: {stats_path}")
	if not isinstance(std, list) or len(std) != 2:
		raise ValueError(f"Invalid normalization std in stats file: {stats_path}")
	return (float(mean[0]), float(mean[1])), (float(std[0]), float(std[1])), epsilon


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Train a GRU-based optical-flow classifier for video-level labels stored as *_flow.npz files."
	)
	parser.add_argument(
		"--flow-dir",
		type=Path,
		default=Path(__file__).resolve().parent / "data" / "optical_flow",
		help="Directory containing *_flow.npz files.",
	)
	parser.add_argument(
		"--split-file",
		type=Path,
		default=None,
		help="Optional path to a shared JSON split file. If omitted, a split is generated in memory for this run only.",
	)
	parser.add_argument(
		"--overwrite-split",
		action="store_true",
		help="When --split-file is set, regenerate that split file even if it already exists.",
	)
	parser.add_argument("--train-ratio", type=float, default=0.7)
	parser.add_argument("--val-ratio", type=float, default=0.15)
	parser.add_argument("--test-ratio", type=float, default=0.15)
	parser.add_argument("--batch-size", type=int, default=4, help="Batch size for video-level training.")
	parser.add_argument("--epochs", type=int, default=50)
	parser.add_argument(
		"--patience",
		type=int,
		default=5,
		help="Early stopping patience (epochs without val_loss improvement by at least --min-delta).",
	)
	parser.add_argument(
		"--min-delta",
		type=float,
		default=1e-3,
		help="Minimum absolute val_loss decrease required to count as an improvement for early stopping.",
	)
	parser.add_argument("--learning-rate", type=float, default=1e-3)
	parser.add_argument("--weight-decay", type=float, default=1e-4)
	parser.add_argument(
		"--disable-lr-scheduler",
		action="store_true",
		help="Disable ReduceLROnPlateau learning-rate scheduler.",
	)
	parser.add_argument(
		"--lr-scheduler-factor",
		type=float,
		default=0.5,
		help="Factor by which LR is reduced when val_loss plateaus.",
	)
	parser.add_argument(
		"--lr-scheduler-patience",
		type=int,
		default=3,
		help="Scheduler patience in epochs without sufficient val_loss improvement.",
	)
	parser.add_argument(
		"--lr-scheduler-min-lr",
		type=float,
		default=1e-6,
		help="Lower bound on learning rate for the scheduler.",
	)
	parser.add_argument("--cnn-feature-dim", type=int, default=32)
	parser.add_argument("--gru-hidden-size", type=int, default=32)
	parser.add_argument("--num-workers", type=int, default=4)
	parser.add_argument(
		"--pin-memory",
		action="store_true",
		help="Enable DataLoader pin_memory. Keep disabled if you see Windows shared file mapping errors.",
	)
	parser.add_argument("--seed", type=int, default=618650)
	parser.add_argument("--max-grad-norm", type=float, default=1.0)
	parser.add_argument(
		"--small-run",
		action="store_true",
		help="Use one-fifth of each original train/val/test split (class-balanced) for a quick run.",
	)
	parser.add_argument(
		"--sample-take-frames",
		type=int,
		default=16,
		help="Temporal sampling pattern: keep this many consecutive frames.",
	)
	parser.add_argument(
		"--sample-skip-frames",
		type=int,
		default=5,
		help="Temporal sampling pattern: skip this many frames after each kept chunk.",
	)
	parser.add_argument(
		"--aug-probability",
		type=float,
		default=0.5,
		help="Probability of applying train-time augmentations to a sample.",
	)
	parser.add_argument(
		"--aug-noise-std",
		type=float,
		default=0.01,
		help="Gaussian noise std added to optical flow channels during training.",
	)
	parser.add_argument(
		"--aug-rotation-deg",
		type=float,
		default=5.0,
		help="Maximum absolute in-plane rotation angle (degrees) for flow augmentation.",
	)
	parser.add_argument(
		"--aug-temporal-warp",
		type=float,
		default=0.20,
		help="Maximum temporal sampling density perturbation as a fraction (e.g., 0.15 => +/-15%).",
	)
	parser.add_argument(
		"--max-frames",
		type=int,
		default=None,
		help="Optional cap on number of flow frames per video.",
	)
	parser.add_argument(
		"--disable-global-normalization",
		action="store_true",
		help="Disable global train-set channel-wise flow normalization.",
	)
	parser.add_argument(
		"--flow-normalization-epsilon",
		type=float,
		default=1e-6,
		help="Numerical epsilon used in channel-wise flow normalization denominator.",
	)
	parser.add_argument(
		"--normalization-stats-file",
		type=Path,
		default=None,
		help="Path to cached normalization stats JSON. If it exists, stats are loaded; otherwise computed and saved.",
	)
	parser.add_argument(
		"--max-spatial-size",
		type=int,
		default=192,
		help="Resize each flow frame so max(H, W) <= this value before training. Set to 0 to disable.",
	)
	parser.add_argument(
		"--amp",
		action="store_true",
        default=True,
		help="Enable mixed precision on CUDA to reduce memory usage.",
	)
	parser.add_argument("--device", type=str, default=None)
	parser.add_argument(
		"--output-dir",
		type=Path,
		default=Path(__file__).resolve().parent / "results" / "optical_flow" / "video",
		help="Directory where model checkpoints and metrics are written.",
	)
	parser.add_argument(
		"--load-model-path",
		type=Path,
		default=None,
		help="Optional checkpoint path. When set, the script skips training and evaluates the loaded model.",
	)
	parser.add_argument(
		"--save-prediction-csv",
		action="store_true",
		help="Write evaluation_predictions.csv and test_predictions.csv.",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	set_seed(args.seed)
	print(f"[DEBUG] Parsed args: {vars(args)}")
	print(
		f"[DEBUG] Training schedule: epochs={args.epochs}, "
		f"early_stopping=enabled, monitor=val_loss, patience={args.patience}, min_delta={args.min_delta}"
	)

	flow_dir = args.flow_dir.resolve()
	if not flow_dir.exists():
		raise FileNotFoundError(f"Flow directory does not exist: {flow_dir}")

	split_file = args.split_file.resolve() if args.split_file is not None else None
	output_dir = args.output_dir.resolve()
	output_dir.mkdir(parents=True, exist_ok=True)
	eval_checkpoint_path = args.load_model_path.resolve() if args.load_model_path is not None else None
	if eval_checkpoint_path is not None and not eval_checkpoint_path.exists():
		raise FileNotFoundError(f"Checkpoint file does not exist: {eval_checkpoint_path}")

	flow_files = discover_flow_files(flow_dir)
	if not flow_files:
		raise FileNotFoundError(f"No *_flow.npz files found in: {flow_dir}")

	label_to_index = build_label_mapping(flow_files)
	index_to_label = {index: name for name, index in label_to_index.items()}
	samples = build_samples(flow_files, label_to_index)
	print(f"[DEBUG] Found {len(flow_files)} flow files")
	print(f"[DEBUG] Labels: {label_to_index}")
	if split_file is not None:
		print(f"[DEBUG] Using shared split file: {split_file}")
	else:
		print("[DEBUG] No split file provided; generating a split in memory for this run.")

	if split_file is not None and split_file.exists() and not args.overwrite_split:
		train_samples, val_samples, test_samples, skipped_clips = build_split_from_existing_file(
			split_file,
			flow_dir,
			label_to_index,
		)
		print(f"[DEBUG] Loaded existing split: {split_file}")
		if skipped_clips > 0:
			print(f"[DEBUG] Current flow directory has {skipped_clips} clip ids not present in the shared split; skipping them.")
	else:
		split_indices = stratified_split_indices(
			samples=samples,
			train_ratio=args.train_ratio,
			val_ratio=args.val_ratio,
			test_ratio=args.test_ratio,
			seed=args.seed,
		)
		train_samples = [samples[i] for i in split_indices["train"]]
		val_samples = [samples[i] for i in split_indices["val"]]
		test_samples = [samples[i] for i in split_indices["test"]]
		if split_file is not None:
			save_split_file(split_file, samples, split_indices)
			print(f"[DEBUG] Created split file: {split_file}")
		else:
			print("[DEBUG] Generated an in-memory split for this run.")

	print(f"[DEBUG] Split sizes | train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")
	if len(train_samples) == 0 or len(val_samples) == 0 or len(test_samples) == 0:
		if split_file is not None:
			raise ValueError(
				"The selected split file produced an empty split for the currently available optical-flow clips. "
				"Regenerate the split file or choose a matching dataset."
			)
		raise ValueError(
			"The generated split produced an empty train/val/test partition for the currently available optical-flow clips. "
			"Adjust the split ratios or choose a larger dataset."
		)
	print(f"[DEBUG] Example train files: {[sample.path.name for sample in train_samples[:3]]}")

	if args.small_run:
		print("[DEBUG] Activating small-run mode: using one-fifth of each split")
		original_sizes = (len(train_samples), len(val_samples), len(test_samples))
		train_samples = subsample_split_fraction_by_class(
			samples=train_samples,
			label_to_index=label_to_index,
			fraction=1.0 / 5.0,
			seed=args.seed + 11,
			split_name="train",
		)
		val_samples = subsample_split_fraction_by_class(
			samples=val_samples,
			label_to_index=label_to_index,
			fraction=1.0 / 5.0,
			seed=args.seed + 17,
			split_name="val",
		)
		test_samples = subsample_split_fraction_by_class(
			samples=test_samples,
			label_to_index=label_to_index,
			fraction=1.0 / 5.0,
			seed=args.seed + 23,
			split_name="test",
		)
		print(
			f"[DEBUG] Small-run split sizes | "
			f"train={len(train_samples)}/{original_sizes[0]}, "
			f"val={len(val_samples)}/{original_sizes[1]}, "
			f"test={len(test_samples)}/{original_sizes[2]}"
		)
		if len(train_samples) == 0 or len(val_samples) == 0 or len(test_samples) == 0:
			raise ValueError("Small-run split resulted in an empty split. Increase data or disable --small-run.")

	print_split_class_distribution(
		train_samples=train_samples,
		val_samples=val_samples,
		test_samples=test_samples,
		label_to_index=label_to_index,
	)

	max_spatial_size = args.max_spatial_size if args.max_spatial_size and args.max_spatial_size > 0 else None
	normalization_stats_file = (
		args.normalization_stats_file.resolve()
		if args.normalization_stats_file is not None
		else (output_dir / "flow_normalization_stats.json")
	)

	normalization_mean: tuple[float, float] | None = None
	normalization_std: tuple[float, float] | None = None
	if args.disable_global_normalization:
		print("[DEBUG] Global flow normalization: disabled")
	else:
		if normalization_stats_file.exists():
			normalization_mean, normalization_std, saved_epsilon = load_flow_normalization_stats(normalization_stats_file)
			print(f"[DEBUG] Loaded global normalization stats from {normalization_stats_file}")
			if not math.isclose(saved_epsilon, args.flow_normalization_epsilon, rel_tol=0.0, abs_tol=1e-12):
				print(
					f"[WARN] Stats file epsilon ({saved_epsilon}) differs from --flow-normalization-epsilon "
					f"({args.flow_normalization_epsilon}). Using CLI epsilon for normalization."
				)
		else:
			normalization_mean, normalization_std = compute_global_flow_channel_stats(
				samples=train_samples,
				sample_take_frames=args.sample_take_frames,
				sample_skip_frames=args.sample_skip_frames,
				max_frames=args.max_frames,
				max_spatial_size=max_spatial_size,
			)
			save_flow_normalization_stats(
				stats_path=normalization_stats_file,
				normalization_mean=normalization_mean,
				normalization_std=normalization_std,
				epsilon=args.flow_normalization_epsilon,
			)
			print(f"[DEBUG] Saved global normalization stats to {normalization_stats_file}")
		print(
			"[DEBUG] Global flow normalization stats (train split): "
			f"mean_u={normalization_mean[0]:.6f}, mean_v={normalization_mean[1]:.6f}, "
			f"std_u={normalization_std[0]:.6f}, std_v={normalization_std[1]:.6f}"
		)

	train_dataset = OpticalFlowSequenceDataset(
		train_samples,
		sample_take_frames=args.sample_take_frames,
		sample_skip_frames=args.sample_skip_frames,
		max_frames=args.max_frames,
		augment=(
			args.aug_probability > 0.0
			and (args.aug_noise_std > 0.0 or args.aug_rotation_deg > 0.0 or args.aug_temporal_warp > 0.0)
		),
		augmentation_probability=args.aug_probability,
		noise_std=args.aug_noise_std,
		max_rotation_deg=args.aug_rotation_deg,
		max_temporal_warp=args.aug_temporal_warp,
	)
	val_dataset = OpticalFlowSequenceDataset(
		val_samples,
		sample_take_frames=args.sample_take_frames,
		sample_skip_frames=args.sample_skip_frames,
		max_frames=args.max_frames,
	)
	test_dataset = OpticalFlowSequenceDataset(
		test_samples,
		sample_take_frames=args.sample_take_frames,
		sample_skip_frames=args.sample_skip_frames,
		max_frames=args.max_frames,
	)
        
	print(
		f"[DEBUG] Temporal settings: take={args.sample_take_frames}, skip={args.sample_skip_frames}, "
		f"max_frames={args.max_frames}"
	)
	print(
		f"[DEBUG] Augmentation settings (train only): prob={args.aug_probability}, "
		f"noise_std={args.aug_noise_std}, rotation_deg=+/-{args.aug_rotation_deg}, "
		f"temporal_sampling_warp=+/-{args.aug_temporal_warp * 100:.1f}%"
	)

	device = resolve_device(args.device)
	print_device_debug_info(device)
	print(f"[DEBUG] Max spatial size before model: {max_spatial_size}")
	print(f"[DEBUG] AMP requested: {args.amp}")

	use_pin_memory = bool(args.pin_memory and device.type == "cuda")

	train_loader = DataLoader(
		train_dataset,
		batch_size=args.batch_size,
		shuffle=True,
		num_workers=args.num_workers,
		pin_memory=use_pin_memory,
		collate_fn=collate_variable_length_batch,
	)
	val_loader = DataLoader(
		val_dataset,
		batch_size=args.batch_size,
		shuffle=False,
		num_workers=args.num_workers,
		pin_memory=use_pin_memory,
		collate_fn=collate_variable_length_batch,
	)
	test_loader = DataLoader(
		test_dataset,
		batch_size=args.batch_size,
		shuffle=False,
		num_workers=args.num_workers,
		pin_memory=use_pin_memory,
		collate_fn=collate_variable_length_batch,
	)
	print(
		f"[DEBUG] DataLoader config: batch_size={args.batch_size}, num_workers={args.num_workers}, "
		f"pin_memory={use_pin_memory}"
	)

	checkpoint_payload = None
	if eval_checkpoint_path is not None:
		checkpoint_payload = load_checkpoint_payload(eval_checkpoint_path, device=device)
		checkpoint_label_mapping = checkpoint_payload.get("label_to_index")
		if isinstance(checkpoint_label_mapping, dict):
			checkpoint_label_mapping = {
				str(name): int(index) for name, index in checkpoint_label_mapping.items()
			}
			if checkpoint_label_mapping != label_to_index:
				raise ValueError(
					"Checkpoint label mapping does not match the current flow dataset. "
					f"Checkpoint={checkpoint_label_mapping}, current={label_to_index}"
				)
		saved_args = checkpoint_payload.get("args", {})
		cnn_feature_dim = int(saved_args.get("cnn_feature_dim", args.cnn_feature_dim)) if isinstance(saved_args, dict) else int(args.cnn_feature_dim)
		gru_hidden_size = int(saved_args.get("gru_hidden_size", args.gru_hidden_size)) if isinstance(saved_args, dict) else int(args.gru_hidden_size)
	else:
		cnn_feature_dim = int(args.cnn_feature_dim)
		gru_hidden_size = int(args.gru_hidden_size)

	model = OpticalFlowVideoClassifier(
		num_classes=len(label_to_index),
		cnn_feature_dim=cnn_feature_dim,
		gru_hidden_size=gru_hidden_size,
	).to(device)
	first_param_device = next(model.parameters()).device
	model_params = sum(parameter.numel() for parameter in model.parameters())
	print(f"[DEBUG] Model parameter count: {model_params}")
	print(f"[DEBUG] Model parameters are on device: {first_param_device}")

	use_amp = bool(args.amp and device.type == "cuda")
	scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
	print(f"[DEBUG] AMP enabled: {use_amp}")

	criterion = nn.CrossEntropyLoss()
	best_model_path = output_dir / "best_model.pt"
	history: list[dict[str, float]] = []
	last_epoch_ran = 0
	final_learning_rate: float | None = None
	if checkpoint_payload is not None:
		print(f"[DEBUG] Evaluation-only mode. Loading checkpoint: {eval_checkpoint_path}")
		model.load_state_dict(checkpoint_payload["model_state_dict"])
		best_model_path = eval_checkpoint_path
		best_val_loss = float(checkpoint_payload.get("val_loss", float("nan")))
		best_val_acc = float(checkpoint_payload.get("val_acc", float("nan")))
		last_epoch_ran = int(checkpoint_payload.get("epoch", 0))
	else:
		optimizer = torch.optim.Adam(
			model.parameters(),
			lr=args.learning_rate,
			weight_decay=args.weight_decay,
		)
		scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
		if args.disable_lr_scheduler:
			print("[DEBUG] LR scheduler: disabled")
		else:
			scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
				optimizer,
				mode="min",
				factor=args.lr_scheduler_factor,
				patience=args.lr_scheduler_patience,
				threshold=args.min_delta,
				threshold_mode="abs",
				min_lr=args.lr_scheduler_min_lr,
			)
			print(
				f"[DEBUG] LR scheduler: ReduceLROnPlateau(mode=min, factor={args.lr_scheduler_factor}, "
				f"patience={args.lr_scheduler_patience}, threshold={args.min_delta}, "
				f"min_lr={args.lr_scheduler_min_lr})"
			)

		best_val_loss = float("inf")
		best_val_acc = -1.0
		epochs_without_improvement = 0

		for epoch in range(1, args.epochs + 1):
			last_epoch_ran = epoch
			train_loss, train_acc = run_epoch(
				model=model,
				data_loader=train_loader,
				criterion=criterion,
				optimizer=optimizer,
				device=device,
				max_grad_norm=args.max_grad_norm,
				epoch_index=epoch,
				phase_name="train",
				max_spatial_size=max_spatial_size,
				normalization_mean=normalization_mean,
				normalization_std=normalization_std,
				normalization_epsilon=args.flow_normalization_epsilon,
				use_amp=use_amp,
				scaler=scaler,
			)
			val_loss, val_acc = run_epoch(
				model=model,
				data_loader=val_loader,
				criterion=criterion,
				optimizer=None,
				device=device,
				max_grad_norm=None,
				epoch_index=epoch,
				phase_name="val",
				max_spatial_size=max_spatial_size,
				normalization_mean=normalization_mean,
				normalization_std=normalization_std,
				normalization_epsilon=args.flow_normalization_epsilon,
				use_amp=use_amp,
				scaler=None,
			)

			previous_lr = float(optimizer.param_groups[0]["lr"])
			if scheduler is not None:
				scheduler.step(val_loss)
			current_lr = float(optimizer.param_groups[0]["lr"])
			if current_lr < previous_lr:
				print(
					f"[DEBUG] LR reduced by scheduler: {previous_lr:.6g} -> {current_lr:.6g} "
					f"after val_loss={val_loss:.4f}"
				)

			history.append(
				{
					"epoch": float(epoch),
					"train_loss": train_loss,
					"train_accuracy": train_acc,
					"train_acc": train_acc,
					"val_loss": val_loss,
					"val_accuracy": val_acc,
					"val_acc": val_acc,
					"lr": current_lr,
				}
			)

			print(
				f"[EPOCH {epoch:03d}] "
				f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
				f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
			)

			if val_loss < (best_val_loss - args.min_delta):
				best_val_loss = val_loss
				best_val_acc = val_acc
				epochs_without_improvement = 0
				torch.save(
					{
						"model_state_dict": model.state_dict(),
						"label_to_index": label_to_index,
						"index_to_label": index_to_label,
						"args": vars(args),
						"epoch": epoch,
						"val_loss": val_loss,
						"val_acc": val_acc,
					},
					best_model_path,
				)
			else:
				epochs_without_improvement += 1
				print(
					f"[DEBUG] No val_loss improvement >= {args.min_delta} for {epochs_without_improvement} epoch(s) "
					f"(best_val_loss={best_val_loss:.4f}, patience={args.patience})"
				)
				if epochs_without_improvement >= args.patience:
					print(
						f"[EARLY STOP] Triggered at epoch {epoch} after "
						f"{epochs_without_improvement} epoch(s) without improvement."
					)
					break

		if best_model_path.exists():
			checkpoint = torch.load(best_model_path, map_location=device)
			model.load_state_dict(checkpoint["model_state_dict"])
			checkpoint_val_loss = checkpoint.get("val_loss", float("nan"))
			print(
				f"[DEBUG] Loaded best checkpoint from epoch {checkpoint['epoch']} "
				f"with val_loss={checkpoint_val_loss:.4f}, val_acc={checkpoint['val_acc']:.4f}"
			)

		final_learning_rate = float(optimizer.param_groups[0]["lr"])

	test_loss, test_acc = run_epoch(
		model=model,
		data_loader=test_loader,
		criterion=criterion,
		optimizer=None,
		device=device,
		max_grad_norm=None,
		epoch_index=last_epoch_ran,
		phase_name="test",
		max_spatial_size=max_spatial_size,
		normalization_mean=normalization_mean,
		normalization_std=normalization_std,
		normalization_epsilon=args.flow_normalization_epsilon,
		use_amp=use_amp,
		scaler=None,
	)

	if args.save_prediction_csv:
		eval_rows = predict_dataset_labels(
			model=model,
			data_loader=val_loader,
			device=device,
			max_spatial_size=max_spatial_size,
			normalization_mean=normalization_mean,
			normalization_std=normalization_std,
			normalization_epsilon=args.flow_normalization_epsilon,
			use_amp=use_amp,
			index_to_label=index_to_label,
		)
		test_rows = predict_dataset_labels(
			model=model,
			data_loader=test_loader,
			device=device,
			max_spatial_size=max_spatial_size,
			normalization_mean=normalization_mean,
			normalization_std=normalization_std,
			normalization_epsilon=args.flow_normalization_epsilon,
			use_amp=use_amp,
			index_to_label=index_to_label,
		)
		eval_csv_path = output_dir / "evaluation_predictions.csv"
		test_csv_path = output_dir / "test_predictions.csv"
		write_predictions_csv(eval_csv_path, eval_rows)
		write_predictions_csv(test_csv_path, test_rows)
		print(f"[RESULT] Evaluation predictions: {eval_csv_path}")
		print(f"[RESULT] Test predictions: {test_csv_path}")

	results = {
		"modality": "optical_flow",
		"task_level": "video",
		"model_name": "optical_flow_video",
		"epochs_requested": int(args.epochs),
		"epochs_completed": int(last_epoch_ran),
		"test_loss": test_loss,
		"test_accuracy": test_acc,
		"test_acc": test_acc,
		"best_val_loss": best_val_loss,
		"best_val_accuracy": best_val_acc,
		"best_val_acc": best_val_acc,
		"stopped_epoch": last_epoch_ran,
		"best_model_path": str(best_model_path),
		"evaluation_checkpoint_path": str(best_model_path),
		"evaluation_only": checkpoint_payload is not None,
		"patience": args.patience,
		"min_delta": args.min_delta,
		"lr_scheduler_enabled": not args.disable_lr_scheduler,
		"lr_scheduler_factor": args.lr_scheduler_factor,
		"lr_scheduler_patience": args.lr_scheduler_patience,
		"lr_scheduler_min_lr": args.lr_scheduler_min_lr,
		"final_learning_rate": final_learning_rate,
		"num_train": len(train_samples),
		"num_val": len(val_samples),
		"num_test": len(test_samples),
		"global_flow_normalization": not args.disable_global_normalization,
		"flow_normalization_mean": list(normalization_mean) if normalization_mean is not None else None,
		"flow_normalization_std": list(normalization_std) if normalization_std is not None else None,
		"flow_normalization_epsilon": args.flow_normalization_epsilon,
		"flow_normalization_stats_file": str(normalization_stats_file) if not args.disable_global_normalization else None,
		"label_to_index": label_to_index,
	}
	(output_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
	(output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

	print(f"[RESULT] test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")
	print(f"[RESULT] Best model: {best_model_path}")
	print(f"[RESULT] Metrics: {output_dir / 'metrics.json'}")


if __name__ == "__main__":
	main()
