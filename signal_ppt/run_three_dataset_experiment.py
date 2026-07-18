from __future__ import annotations

import argparse
import json
import pickle
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from torchsig.datasets.datasets import TorchSigIterableDataset


RNG_SEED = 42
SHOT_LEVELS = [5, 20, 50, 100, 200, 500]
TRAIN_POOL_PER_CLASS = 500
TEST_PER_CLASS = 200

RML2018_CLASS_ORDER = [
    "OOK",
    "4ASK",
    "8ASK",
    "BPSK",
    "QPSK",
    "8PSK",
    "16PSK",
    "32PSK",
    "16APSK",
    "32APSK",
    "64APSK",
    "128APSK",
    "16QAM",
    "32QAM",
    "64QAM",
    "128QAM",
    "256QAM",
    "AM-SSB-WC",
    "AM-SSB-SC",
    "AM-DSB-WC",
    "AM-DSB-SC",
    "FM",
    "GMSK",
    "OQPSK",
]


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    display_name: str
    classes: tuple[str, ...]
    kind: str
    snr_target: int | None = None


@dataclass
class ShotResult:
    shot: int
    best_epoch: int
    best_acc: float
    final_acc: float
    history: list[float]
    per_class: dict[str, float]
    confusion_matrix: list[list[int]]


@dataclass
class DatasetResult:
    spec: DatasetSpec
    input_shape: list[int]
    train_pool_per_class: int
    test_per_class: int
    shot_results: list[ShotResult]
    best_shot: int
    best_acc: float
    best_epoch: int
    best_per_class: dict[str, float]
    dominant_confusions: list[dict[str, object]]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rms_normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    scale = float(np.sqrt(np.mean(x.astype(np.float32) ** 2)) + 1e-6)
    return x / scale


def to_channel_first(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x)
    if np.iscomplexobj(arr):
        arr = np.stack([arr.real, arr.imag], axis=0)
    elif arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 2 and arr.shape[0] == 2:
        pass
    elif arr.ndim == 2 and arr.shape[1] == 2:
        arr = arr.T
    else:
        raise ValueError(f"Unsupported sample shape: {arr.shape}")
    return arr.astype(np.float32, copy=False)


def normalize_signal(x: np.ndarray) -> np.ndarray:
    arr = to_channel_first(x)
    return rms_normalize(arr)


class CNN1D(nn.Module):
    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x).squeeze(-1)
        return self.classifier(x)


def build_class_index(classes: Iterable[str]) -> dict[str, int]:
    return {name: idx for idx, name in enumerate(classes)}


def split_train_test(
    samples_by_class: dict[str, list[np.ndarray]],
    train_pool_per_class: int,
    test_per_class: int,
    seed: int,
) -> tuple[list[np.ndarray], list[int], np.ndarray, np.ndarray]:
    x_train: list[np.ndarray] = []
    y_train: list[int] = []
    x_test: list[np.ndarray] = []
    y_test: list[int] = []
    rng = np.random.default_rng(seed)
    class_names = list(samples_by_class.keys())
    class_index = build_class_index(class_names)
    for cls in class_names:
        pool = list(samples_by_class[cls])
        rng.shuffle(pool)
        train = pool[:train_pool_per_class]
        test = pool[train_pool_per_class : train_pool_per_class + test_per_class]
        x_train.extend(train)
        y_train.extend([class_index[cls]] * len(train))
        x_test.extend(test)
        y_test.extend([class_index[cls]] * len(test))
    return x_train, y_train, np.asarray(x_test, dtype=np.float32), np.asarray(y_test, dtype=np.int64)


def train_for_shot(
    shot: int,
    classes: list[str],
    x_train_pool: dict[str, list[np.ndarray]],
    x_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
    seed: int,
    epochs: int = 15,
) -> ShotResult:
    rng = np.random.default_rng(seed + shot * 97)
    class_index = build_class_index(classes)

    train_samples: list[np.ndarray] = []
    train_labels: list[int] = []
    for cls in classes:
        pool = np.asarray(x_train_pool[cls], dtype=np.float32)
        idx = np.arange(len(pool))
        rng.shuffle(idx)
        idx = idx[:shot]
        train_samples.extend(pool[idx])
        train_labels.extend([class_index[cls]] * len(idx))

    x_train = torch.tensor(np.asarray(train_samples, dtype=np.float32), dtype=torch.float32)
    y_train = torch.tensor(np.asarray(train_labels, dtype=np.int64), dtype=torch.long)
    x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    model = CNN1D(in_channels=int(x_train.shape[1]), num_classes=len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    batch_size = min(128, max(16, len(x_train)))
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True, drop_last=False)

    best_acc = -1.0
    best_epoch = -1
    best_pred: np.ndarray | None = None
    history: list[float] = []

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(x_test_tensor), 512):
                xb = x_test_tensor[start : start + 512].to(device, non_blocking=True)
                logits = model(xb)
                preds.append(logits.argmax(dim=1).cpu().numpy())
        pred = np.concatenate(preds, axis=0)
        acc = accuracy_score(y_test, pred)
        history.append(acc * 100.0)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch + 1
            best_pred = pred.copy()

    assert best_pred is not None
    cm = confusion_matrix(y_test, best_pred, labels=list(range(len(classes))))
    per_class = {}
    for cls, cls_idx in class_index.items():
        mask = y_test == cls_idx
        per_class[cls] = float(accuracy_score(y_test[mask], best_pred[mask]) * 100.0)

    return ShotResult(
        shot=shot,
        best_epoch=best_epoch,
        best_acc=float(best_acc * 100.0),
        final_acc=float(history[-1]),
        history=history,
        per_class=per_class,
        confusion_matrix=cm.tolist(),
    )


def load_rml2016(
    root: Path,
    classes: list[str],
    snr_target: int,
    train_pool_per_class: int,
    test_per_class: int,
    seed: int,
) -> tuple[dict[str, list[np.ndarray]], np.ndarray, np.ndarray, list[int]]:
    pkl_path = root / "extract" / "rml2016" / "RML2016.10a_dict_optimized.pkl"
    with open(pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    rng = np.random.default_rng(seed)
    samples_by_class: dict[str, list[np.ndarray]] = {}
    examples: list[np.ndarray] = []
    for cls in classes:
        arr = np.asarray(data[(cls, snr_target)])
        idx = np.arange(arr.shape[0])
        rng.shuffle(idx)
        arr = arr[idx]
        samples = [normalize_signal(sample) for sample in arr[: train_pool_per_class + test_per_class]]
        samples_by_class[cls] = samples
        examples.append(samples[0])

    x_train_pool = {
        cls: samples[:train_pool_per_class] for cls, samples in samples_by_class.items()
    }
    x_train, y_train, x_test, y_test = split_train_test(
        samples_by_class, train_pool_per_class, test_per_class, seed
    )
    return x_train_pool, x_test, y_test, [sample.shape[0] for sample in examples]


def load_rml2018(
    root: Path,
    classes: list[str],
    train_pool_per_class: int,
    test_per_class: int,
    seed: int,
) -> tuple[dict[str, list[np.ndarray]], np.ndarray, np.ndarray, list[int]]:
    h5_path = root / "extract" / "rml2018" / "DEEPSIG_2018_SNR30.hdf5"
    class_to_index = build_class_index(RML2018_CLASS_ORDER)
    rng = np.random.default_rng(seed)
    samples_by_class: dict[str, list[np.ndarray]] = {}
    examples: list[np.ndarray] = []
    with h5py.File(h5_path, "r") as f:
        dset = f["dataset"]
        block_size = dset.shape[0] // len(RML2018_CLASS_ORDER)
        for cls in classes:
            idx = class_to_index[cls]
            block = np.asarray(dset[idx * block_size : (idx + 1) * block_size])
            order = np.arange(block.shape[0])
            rng.shuffle(order)
            block = block[order]
            samples = [normalize_signal(sample) for sample in block[: train_pool_per_class + test_per_class]]
            samples_by_class[cls] = samples
            examples.append(samples[0])

    x_train_pool = {
        cls: samples[:train_pool_per_class] for cls, samples in samples_by_class.items()
    }
    x_train, y_train, x_test, y_test = split_train_test(
        samples_by_class, train_pool_per_class, test_per_class, seed
    )
    return x_train_pool, x_test, y_test, [sample.shape[0] for sample in examples]


def build_torchsig_dataset(
    classes: list[str],
    sample_length: int,
    snr_db: float,
    seed: int,
) -> TorchSigIterableDataset:
    metadata = {
        "num_iq_samples_dataset": sample_length,
        "num_signals_min": 1,
        "num_signals_max": 1,
        "fft_size": 128,
        "fft_stride": 128,
        "sample_rate": 1_000_000,
        "noise_power_db": 0.0,
        "snr_db_min": snr_db,
        "snr_db_max": snr_db,
        "cochannel_overlap_probability": 0.0,
        "signal_duration_in_samples_min": sample_length,
        "signal_duration_in_samples_max": sample_length,
        "bandwidth_min": 250_000,
        "bandwidth_max": 333_333,
        "signal_center_freq_min": -250_000,
        "signal_center_freq_max": 249_999,
        "frequency_min": -250_000,
        "frequency_max": 249_999,
    }

    ds = TorchSigIterableDataset(
        signal_generators=classes,
        metadata=metadata,
        dataset_length=1_000_000,
        seed=seed,
        impairment_level=0,
        output_representation="iq",
        output_spectrogram_fft=None,
        signal_sampling_mode="per_signal",
        target_labels=["class_name"],
    )

    ds.transforms = []
    if hasattr(ds, "component_transforms"):
        ds.component_transforms = []
    for gen in getattr(ds, "signal_generators", []):
        try:
            gen["transforms"] = []
        except Exception:
            pass
    return ds


def load_torchsig(
    classes: list[str],
    train_pool_per_class: int,
    test_per_class: int,
    seed: int,
    snr_db: float,
) -> tuple[dict[str, list[np.ndarray]], np.ndarray, np.ndarray, list[int]]:
    ds = build_torchsig_dataset(classes, sample_length=1024, snr_db=snr_db, seed=seed)
    target_per_class = train_pool_per_class + test_per_class
    samples_by_class: dict[str, list[np.ndarray]] = {cls: [] for cls in classes}
    examples: dict[str, np.ndarray] = {}

    max_steps = target_per_class * len(classes) * 40
    steps = 0
    while any(len(v) < target_per_class for v in samples_by_class.values()):
        if steps >= max_steps:
            raise RuntimeError("TorchSig sampling did not reach the requested class balance")
        x, y = next(ds)
        steps += 1
        cls = str(y)
        if cls not in samples_by_class:
            continue
        sample = normalize_signal(np.asarray(x))
        if cls not in examples:
            examples[cls] = sample
        if len(samples_by_class[cls]) < target_per_class:
            samples_by_class[cls].append(sample)

    rng = np.random.default_rng(seed)
    for cls, pool in samples_by_class.items():
        rng.shuffle(pool)

    x_train_pool = {
        cls: samples[:train_pool_per_class] for cls, samples in samples_by_class.items()
    }
    x_train, y_train, x_test, y_test = split_train_test(
        samples_by_class, train_pool_per_class, test_per_class, seed
    )
    example_shapes = [examples[cls].shape[0] for cls in classes]
    return x_train_pool, x_test, y_test, example_shapes


def dominant_confusions(
    cm: np.ndarray,
    classes: list[str],
    top_k: int = 3,
) -> list[dict[str, object]]:
    pairs: list[tuple[int, int, int]] = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i == j:
                continue
            count = int(cm[i, j])
            if count > 0:
                pairs.append((count, i, j))
    pairs.sort(reverse=True)
    out: list[dict[str, object]] = []
    for count, i, j in pairs[:top_k]:
        out.append(
            {
                "true": classes[i],
                "pred": classes[j],
                "count": count,
            }
        )
    return out


def plot_accuracy_curves(dataset_results: list[DatasetResult], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    palette = ["#0f766e", "#2563eb", "#c2410c"]
    for color, ds in zip(palette, dataset_results):
        shots = [r.shot for r in ds.shot_results]
        accs = [r.best_acc for r in ds.shot_results]
        ax.plot(shots, accs, marker="o", linewidth=2.4, label=ds.spec.display_name, color=color)
        for x, y in zip(shots, accs):
            ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=color)
    ax.set_xscale("log")
    ax.set_xticks(SHOT_LEVELS)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Shots per Class")
    ax.set_ylabel("Best Accuracy (%)")
    ax.set_title("Few-shot Accuracy Across Three Datasets", fontweight="bold")
    ax.grid(True, alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_grid(dataset_results: list[DatasetResult], out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(dataset_results), figsize=(18, 5.6))
    if len(dataset_results) == 1:
        axes = [axes]
    cmap = "Blues"
    for ax, ds in zip(axes, dataset_results):
        best = max(ds.shot_results, key=lambda r: r.best_acc)
        cm = np.asarray(best.confusion_matrix, dtype=np.float32)
        cm_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1e-8, None)
        im = ax.imshow(cm_norm, vmin=0.0, vmax=1.0, cmap=cmap)
        ax.set_xticks(range(len(ds.spec.classes)))
        ax.set_yticks(range(len(ds.spec.classes)))
        ax.set_xticklabels(ds.spec.classes, rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels(ds.spec.classes, fontsize=8)
        ax.set_title(f"{ds.spec.display_name}\n{best.shot}-shot, {best.best_acc:.1f}%", fontsize=10, fontweight="bold")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm_norm[i, j]
                if val > 0.04:
                    ax.text(j, i, f"{val*100:.0f}%", ha="center", va="center", fontsize=7, color="black")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    fig.suptitle("Confusion Matrices at the Best Shot Level", fontweight="bold")
    fig.subplots_adjust(top=0.82, bottom=0.16, wspace=0.25)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_examples(example_map: dict[str, np.ndarray], out_path: Path) -> None:
    fig, axes = plt.subplots(len(example_map), 1, figsize=(10.2, 7.2), sharex=False)
    if len(example_map) == 1:
        axes = [axes]
    for ax, (title, sample) in zip(axes, example_map.items()):
        if sample.shape[0] == 1:
            ax.plot(sample[0], linewidth=1.0, color="#0f766e")
        else:
            ax.plot(sample[0], linewidth=0.9, color="#2563eb", label="ch0")
            ax.plot(sample[1], linewidth=0.9, color="#c2410c", alpha=0.85, label="ch1")
            ax.legend(frameon=False, ncol=2, fontsize=8)
        ax.set_title(f"{title}  shape={tuple(sample.shape)}", fontsize=10)
        ax.grid(True, alpha=0.18)
    fig.suptitle("Representative Normalized Samples", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_dataset(
    spec: DatasetSpec,
    root: Path,
    train_pool_per_class: int,
    test_per_class: int,
    device: torch.device,
    seed: int,
) -> tuple[DatasetResult, dict[str, np.ndarray]]:
    if spec.kind == "rml2016":
        x_train_pool, x_test, y_test, example_shapes = load_rml2016(
            root,
            classes=list(spec.classes),
            snr_target=int(spec.snr_target or 10),
            train_pool_per_class=train_pool_per_class,
            test_per_class=test_per_class,
            seed=seed,
        )
    elif spec.kind == "rml2018":
        x_train_pool, x_test, y_test, example_shapes = load_rml2018(
            root,
            classes=list(spec.classes),
            train_pool_per_class=train_pool_per_class,
            test_per_class=test_per_class,
            seed=seed,
        )
    elif spec.kind == "torchsig":
        x_train_pool, x_test, y_test, example_shapes = load_torchsig(
            classes=list(spec.classes),
            train_pool_per_class=train_pool_per_class,
            test_per_class=test_per_class,
            seed=seed,
            snr_db=float(spec.snr_target or 30),
        )
    else:
        raise ValueError(f"Unknown dataset kind: {spec.kind}")

    example_map = {cls: x_train_pool[cls][0] for cls in spec.classes}
    shot_results: list[ShotResult] = []
    for shot in SHOT_LEVELS:
        result = train_for_shot(
            shot=shot,
            classes=list(spec.classes),
            x_train_pool=x_train_pool,
            x_test=x_test,
            y_test=y_test,
            device=device,
            seed=seed,
        )
        shot_results.append(result)
        print(
            f"[{spec.key}] shot={shot:>3} best={result.best_acc:5.1f}% "
            f"final={result.final_acc:5.1f}% epoch={result.best_epoch}"
        )

    best_overall = max(shot_results, key=lambda r: r.best_acc)
    cm = np.asarray(best_overall.confusion_matrix, dtype=np.int64)
    summary = DatasetResult(
        spec=spec,
        input_shape=[int(example_shapes[0]), int(example_map[spec.classes[0]].shape[1])],
        train_pool_per_class=train_pool_per_class,
        test_per_class=test_per_class,
        shot_results=shot_results,
        best_shot=best_overall.shot,
        best_acc=best_overall.best_acc,
        best_epoch=best_overall.best_epoch,
        best_per_class=best_overall.per_class,
        dominant_confusions=dominant_confusions(cm, list(spec.classes)),
    )
    return summary, example_map


def build_specs() -> list[DatasetSpec]:
    return [
        DatasetSpec(
            key="rml2016",
            display_name="RadioML 2016.10a",
            classes=("BPSK", "QPSK", "QAM16", "AM-DSB", "WBFM"),
            kind="rml2016",
            snr_target=10,
        ),
        DatasetSpec(
            key="rml2018",
            display_name="RadioML 2018.01A SNR30",
            classes=("BPSK", "QPSK", "16QAM", "AM-DSB-WC", "FM"),
            kind="rml2018",
            snr_target=30,
        ),
        DatasetSpec(
            key="torchsig",
            display_name="TorchSig Synthetic",
            classes=("bpsk", "qpsk", "16qam", "am-dsb", "fm"),
            kind="torchsig",
            snr_target=30,
        ),
    ]


def serialize_results(
    dataset_results: list[DatasetResult],
    out_path: Path,
) -> None:
    payload = {
        "seed": RNG_SEED,
        "shot_levels": SHOT_LEVELS,
        "train_pool_per_class": TRAIN_POOL_PER_CLASS,
        "test_per_class": TEST_PER_CLASS,
        "datasets": [],
    }
    for ds in dataset_results:
        payload["datasets"].append(
            {
                "spec": asdict(ds.spec),
                "input_shape": ds.input_shape,
                "train_pool_per_class": ds.train_pool_per_class,
                "test_per_class": ds.test_per_class,
                "best_shot": ds.best_shot,
                "best_acc": ds.best_acc,
                "best_epoch": ds.best_epoch,
                "best_per_class": ds.best_per_class,
                "dominant_confusions": ds.dominant_confusions,
                "shot_results": [asdict(r) for r in ds.shot_results],
            }
        )
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_summary_markdown(dataset_results: list[DatasetResult], out_path: Path) -> None:
    lines = []
    lines.append("# Three-Dataset Experiment Summary")
    lines.append("")
    lines.append(f"- Seed: {RNG_SEED}")
    lines.append(f"- Shot levels: {', '.join(map(str, SHOT_LEVELS))}")
    lines.append(f"- Train pool per class: {TRAIN_POOL_PER_CLASS}")
    lines.append(f"- Test per class: {TEST_PER_CLASS}")
    lines.append("")
    for ds in dataset_results:
        lines.append(f"## {ds.spec.display_name}")
        lines.append(f"- Classes: {', '.join(ds.spec.classes)}")
        lines.append(f"- Input shape: {tuple(ds.input_shape)}")
        lines.append(f"- Best shot: {ds.best_shot}")
        lines.append(f"- Best accuracy: {ds.best_acc:.1f}%")
        lines.append(f"- Best epoch: {ds.best_epoch}")
        lines.append("- Top confusions:")
        for item in ds.dominant_confusions:
            lines.append(
                f"  - {item['true']} -> {item['pred']}: {item['count']}"
            )
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the three-dataset few-shot experiment.")
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Workspace root containing extract/ and outputs/. Defaults to the script directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for figures and JSON. Defaults to workspace-root/outputs/three_dataset.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.workspace_root.resolve()
    out_dir = args.output_dir.resolve() if args.output_dir is not None else root / "outputs" / "three_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(RNG_SEED)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Workspace root: {root}")
    print(f"Output dir: {out_dir}")

    dataset_results: list[DatasetResult] = []
    example_map_for_plot: dict[str, np.ndarray] = {}

    for spec in build_specs():
        print(f"\n=== Running {spec.display_name} ===")
        result, examples = run_dataset(
            spec=spec,
            root=root,
            train_pool_per_class=TRAIN_POOL_PER_CLASS,
            test_per_class=TEST_PER_CLASS,
            device=device,
            seed=RNG_SEED,
        )
        dataset_results.append(result)
        example_map_for_plot[spec.display_name] = examples[spec.classes[0]]

    serialize_results(dataset_results, out_dir / "three_dataset_results.json")
    write_summary_markdown(dataset_results, out_dir / "three_dataset_summary.md")
    plot_accuracy_curves(dataset_results, out_dir / "accuracy_compare.png")
    plot_confusion_grid(dataset_results, out_dir / "confusion_compare.png")
    plot_examples(example_map_for_plot, out_dir / "examples_compare.png")

    print("\nSaved:")
    print(f"- {out_dir / 'three_dataset_results.json'}")
    print(f"- {out_dir / 'three_dataset_summary.md'}")
    print(f"- {out_dir / 'accuracy_compare.png'}")
    print(f"- {out_dir / 'confusion_compare.png'}")
    print(f"- {out_dir / 'examples_compare.png'}")


if __name__ == "__main__":
    main()
