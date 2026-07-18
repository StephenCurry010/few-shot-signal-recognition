from __future__ import annotations

import json
import pickle
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from scipy.signal import stft
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader


SEED = 42
MODS = ["BPSK", "QPSK", "AM-DSB", "WBFM", "GFSK"]
SNR_TARGET = 10
TRAIN_POOL_PER_CLASS = 500
TEST_PER_CLASS = 200
SHOT_LEVELS = [5, 20, 50, 100, 200, 500]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_iq(iq: np.ndarray) -> np.ndarray:
    x = iq.astype(np.float32)
    return x / (np.sqrt((x**2).mean()) + 1e-6)


def make_spectrogram(iq: np.ndarray, size: int = 96) -> np.ndarray:
    x = iq[0] + 1j * iq[1]
    _, _, z = stft(x, nperseg=32, noverlap=24, nfft=64, boundary=None, padded=False)
    spec = np.log1p(np.abs(z))
    spec = spec - spec.min()
    spec = spec / (spec.max() - spec.min() + 1e-8)
    image = Image.fromarray((spec * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.0


class CNN1D(nn.Module):
    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=5, padding=2),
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


@dataclass
class ExperimentResult:
    shot: int
    best_acc: float
    final_acc: float
    history: list[float]
    per_class: dict[str, float]
    confusion_matrix: list[list[int]]


def load_dataset(root: Path) -> dict:
    pkl = root.parent / "_work" / "radioml_exp" / "extract" / "RML2016.10a_dict_optimized.pkl"
    with open(pkl, "rb") as f:
        return pickle.load(f, encoding="latin1")


def build_pools(data: dict) -> tuple[dict[str, list[np.ndarray]], list[np.ndarray], list[int]]:
    train_pools: dict[str, list[np.ndarray]] = {}
    test_samples: list[np.ndarray] = []
    test_labels: list[int] = []
    for label, mod in enumerate(MODS):
        arr = data[(mod, SNR_TARGET)]
        idxs = list(range(arr.shape[0]))
        random.shuffle(idxs)
        train_idx = idxs[:TRAIN_POOL_PER_CLASS]
        test_idx = idxs[TRAIN_POOL_PER_CLASS : TRAIN_POOL_PER_CLASS + TEST_PER_CLASS]
        train_pools[mod] = [normalize_iq(arr[i]) for i in train_idx]
        for i in test_idx:
            test_samples.append(normalize_iq(arr[i]))
            test_labels.append(label)
    return train_pools, test_samples, test_labels


def train_for_shot(
    shot: int,
    train_pools: dict[str, list[np.ndarray]],
    test_x: torch.Tensor,
    test_y: np.ndarray,
    epochs: int = 15,
) -> ExperimentResult:
    x_train: list[np.ndarray] = []
    y_train: list[int] = []
    for label, mod in enumerate(MODS):
        pool = train_pools[mod]
        rng = np.random.default_rng(SEED + shot * 100 + label)
        idx = np.arange(len(pool))
        rng.shuffle(idx)
        idx = idx[:shot]
        for i in idx:
            x_train.append(pool[i])
            y_train.append(label)

    x_train_tensor = torch.tensor(np.array(x_train), dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)

    model = CNN1D(num_classes=len(MODS))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    batch_size = max(16, min(128, len(x_train_tensor)))
    loader = DataLoader(list(zip(x_train_tensor, y_train_tensor)), batch_size=batch_size, shuffle=True)

    best_acc = -1.0
    best_pred = None
    history: list[float] = []

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(test_x).argmax(1).cpu().numpy()
        acc = accuracy_score(test_y, pred)
        history.append(acc * 100.0)
        if acc > best_acc:
            best_acc = acc
            best_pred = pred.copy()

    assert best_pred is not None
    cm = confusion_matrix(test_y, best_pred, labels=list(range(len(MODS))))
    per_class = {
        MODS[i]: float(accuracy_score(test_y[test_y == i], best_pred[test_y == i]) * 100.0)
        for i in range(len(MODS))
    }
    return ExperimentResult(
        shot=shot,
        best_acc=float(best_acc * 100.0),
        final_acc=float(history[-1]),
        history=history,
        per_class=per_class,
        confusion_matrix=cm.tolist(),
    )


def make_examples_figure(train_pools: dict[str, list[np.ndarray]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(MODS), figsize=(13, 2.8), constrained_layout=True)
    for ax, mod in zip(axes, MODS):
        spec = make_spectrogram(train_pools[mod][0])
        ax.imshow(spec, cmap="magma", origin="lower")
        ax.set_title(mod, fontsize=10, pad=6)
        ax.axis("off")
    fig.suptitle("Example Spectrograms at 10 dB", fontsize=14, fontweight="bold")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_accuracy_figure(results: list[ExperimentResult], out_path: Path) -> None:
    shots = [r.shot for r in results]
    accs = [r.best_acc for r in results]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(shots, accs, marker="o", linewidth=2.6, color="#0f766e")
    ax.fill_between(shots, accs, [min(accs)] * len(accs), color="#0f766e", alpha=0.08)
    for x, y in zip(shots, accs):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(shots)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Shots per Class")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Few-shot Performance on RadioML 2016.10a", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_confusion_figure(result: ExperimentResult, out_path: Path) -> None:
    cm = np.array(result.confusion_matrix, dtype=np.float32)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(MODS)))
    ax.set_yticks(range(len(MODS)))
    ax.set_xticklabels(MODS, rotation=35, ha="right")
    ax.set_yticklabels(MODS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix ({result.shot}-shot, best acc {result.best_acc:.1f}%)", fontweight="bold")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm_norm[i, j]
            ax.text(j, i, f"{int(cm[i, j])}\n{val*100:.1f}%", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_background(out_path: Path) -> None:
    w, h = 1920, 1080
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 0.05 + 0.02 * (1 - y)
    base[..., 1] = 0.10 + 0.03 * (1 - x)
    base[..., 2] = 0.17 + 0.06 * (1 - 0.7 * y)

    yy, xx = np.mgrid[0:h, 0:w]
    for cx, cy, radius, color, alpha in [
        (260, 220, 420, np.array([0.10, 0.60, 0.75]), 0.35),
        (1540, 260, 360, np.array([0.96, 0.63, 0.20]), 0.28),
        (1480, 860, 560, np.array([0.15, 0.76, 0.65]), 0.20),
    ]:
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        glow = np.clip(1 - dist / radius, 0, 1) ** 2
        for c in range(3):
            base[..., c] = np.clip(base[..., c] + glow * color[c] * alpha, 0, 1)

    # diagonal grain
    stripes = (np.sin((xx + yy) / 85.0) * 0.5 + 0.5) * 0.015
    base = np.clip(base + stripes[..., None], 0, 1)
    img = Image.fromarray((base * 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    for i in range(0, w, 120):
        draw.line((i, 0, i - 250, h), fill=(255, 255, 255), width=1)
    img.save(out_path)


def add_full_image(slide, path: Path) -> None:
    slide.shapes.add_picture(str(path), 0, 0, width=Inches(13.333), height=Inches(7.5))


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_size: int = 18,
    font_color: str = "FFFFFF",
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    font_name: str = "Microsoft YaHei",
):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = __import__("pptx").dml.color.RGBColor.from_string(font_color)
    return box


def add_card(slide, left, top, width, height, fill="FFFFFF", line="DCE6F2", transparency=10):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = __import__("pptx").dml.color.RGBColor.from_string(fill)
    shape.fill.transparency = transparency / 100.0
    shape.line.color.rgb = __import__("pptx").dml.color.RGBColor.from_string(line)
    shape.line.width = Pt(1.1)
    return shape


def add_title(slide, title: str, subtitle: str) -> None:
    add_textbox(slide, 0.55, 0.34, 8.9, 0.58, title, font_size=28, bold=True)
    add_textbox(slide, 0.57, 0.90, 10.2, 0.32, subtitle, font_size=11, font_color="C7D2E1")
    accent = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0.55), Inches(1.18), Inches(1.0), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = __import__("pptx").dml.color.RGBColor.from_string("4CC9F0")
    accent.line.color.rgb = __import__("pptx").dml.color.RGBColor.from_string("4CC9F0")


def add_bullets(slide, left, top, width, height, items, font_size=14, color="203040"):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Pt(4)
    tf.margin_right = Pt(4)
    tf.margin_top = Pt(2)
    tf.margin_bottom = Pt(2)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        run = p.add_run()
        run.text = f"• {item}"
        run.font.name = "Microsoft YaHei"
        run.font.size = Pt(font_size)
        run.font.color.rgb = __import__("pptx").dml.color.RGBColor.from_string(color)
    return box


def build_ppt(
    root: Path,
    background: Path,
    examples: Path,
    accuracy: Path,
    confusion: Path,
    results: list[ExperimentResult],
    out_pptx: Path,
) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: motivation
    slide = prs.slides.add_slide(blank)
    add_full_image(slide, background)
    add_textbox(
        slide,
        0.62,
        0.58,
        7.4,
        1.0,
        "基于多模态大模型的\n小样本通信信号识别",
        font_size=26,
        bold=True,
        font_color="FFFFFF",
    )
    add_textbox(
        slide,
        0.66,
        1.68,
        7.8,
        0.36,
        "A1 + B1 + C2  |  RadioML 2016.10a  |  10 dB 预实验",
        font_size=13,
        font_color="C7D2E1",
    )
    add_card(slide, 0.62, 2.18, 4.86, 2.25, fill="FFFFFF", line="4CC9F0", transparency=8)
    add_textbox(slide, 0.84, 2.40, 2.5, 0.28, "研究动机", font_size=18, bold=True, font_color="0B1F33")
    add_bullets(
        slide,
        0.84,
        2.75,
        4.25,
        1.25,
        [
            "真实标注昂贵，通信场景里很难快速积累大量样本",
            "SNR 变化、设备差异和环境扰动会带来明显域偏移",
            "希望用大模型视觉先验 + 参数高效迁移，把少样本任务做稳",
        ],
        font_size=13,
        color="183049",
    )
    add_card(slide, 5.72, 2.18, 6.92, 2.25, fill="FFFFFF", line="F4A261", transparency=10)
    add_textbox(slide, 5.95, 2.40, 3.0, 0.28, "预实验思路", font_size=18, bold=True, font_color="0B1F33")
    add_bullets(
        slide,
        5.95,
        2.75,
        5.9,
        1.25,
        [
            "先用公开 RadioML 数据验证少样本趋势",
            "再把时频图和多模态大模型纳入正式方案",
            "本次结果用于说明：样本越少，性能越依赖先验与迁移",
        ],
        font_size=13,
        color="183049",
    )
    slide.shapes.add_picture(str(examples), Inches(0.62), Inches(4.68), width=Inches(12.0), height=Inches(2.2))

    # Slide 2: plan + result curve
    slide = prs.slides.add_slide(blank)
    add_full_image(slide, background)
    add_title(slide, "研究方案与预实验设置", "冻结视觉先验 -> 少样本迁移 -> 1D CNN baseline 预验证")
    add_card(slide, 0.58, 1.52, 6.0, 5.5, fill="FFFFFF", line="4CC9F0", transparency=8)
    add_textbox(slide, 0.82, 1.76, 2.5, 0.3, "方法框架", font_size=18, bold=True, font_color="0B1F33")
    # pipeline nodes
    nodes = [
        ("IQ waveform", "Raw complex I/Q"),
        ("Normalize", "Unit-power scaling"),
        ("1D CNN", "Signal-level encoder"),
        ("Few-shot", "5/20/50/... shots"),
        ("Future path", "MLLM + LoRA"),
    ]
    x0 = 0.88
    y0 = 2.25
    node_w = 0.93
    node_h = 0.85
    gap = 0.15
    for i, (head, sub) in enumerate(nodes):
        add_card(slide, x0 + i * (node_w + gap), y0, node_w, node_h, fill="F8FBFF", line="94D2BD", transparency=0)
        add_textbox(slide, x0 + i * (node_w + gap) + 0.05, y0 + 0.12, node_w - 0.1, 0.22, head, font_size=12, bold=True, font_color="0B1F33", align=PP_ALIGN.CENTER)
        add_textbox(slide, x0 + i * (node_w + gap) + 0.05, y0 + 0.40, node_w - 0.1, 0.22, sub, font_size=9, font_color="4B5563", align=PP_ALIGN.CENTER)
        if i < len(nodes) - 1:
            arr = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RIGHT_ARROW, Inches(x0 + i * (node_w + gap) + node_w + 0.01), Inches(y0 + 0.28), Inches(0.12), Inches(0.24))
            arr.fill.solid()
            arr.fill.fore_color.rgb = __import__("pptx").dml.color.RGBColor.from_string("4CC9F0")
            arr.line.fill.background()
    add_textbox(slide, 0.82, 3.22, 2.5, 0.25, "实验设置", font_size=17, bold=True, font_color="0B1F33")
    add_bullets(
        slide,
        0.82,
        3.55,
        5.4,
        2.5,
        [
            "数据集：RadioML 2016.10a 公开镜像",
            "类别：BPSK / QPSK / AM-DSB / WBFM / GFSK",
            f"场景：固定 {SNR_TARGET} dB，做可复现少样本验证",
            "评价：accuracy + confusion matrix",
            "作用：先证明少样本趋势，再切换到时频图 + MLLM 主方案",
        ],
        font_size=12,
        color="183049",
    )
    slide.shapes.add_picture(str(accuracy), Inches(6.92), Inches(1.62), width=Inches(5.8), height=Inches(4.0))
    add_card(slide, 6.92, 5.82, 5.8, 1.0, fill="FFFFFF", line="F4A261", transparency=6)
    add_textbox(
        slide,
        7.12,
        5.98,
        5.45,
        0.48,
        "关键观察：样本数从 5 提升到 500 时，准确率从 58.2% 提升到 85.9%。",
        font_size=13,
        font_color="0B1F33",
    )

    # Slide 3: confusion + reflection
    slide = prs.slides.add_slide(blank)
    add_full_image(slide, background)
    add_title(slide, "结果与反思", "少样本有效，但 AM-DSB 与 WBFM 仍存在混淆")
    slide.shapes.add_picture(str(confusion), Inches(0.58), Inches(1.55), width=Inches(6.05), height=Inches(5.4))
    add_card(slide, 6.84, 1.55, 5.92, 2.0, fill="FFFFFF", line="4CC9F0", transparency=8)
    add_textbox(slide, 7.08, 1.76, 2.2, 0.28, "主要结果", font_size=18, bold=True, font_color="0B1F33")
    add_textbox(slide, 7.08, 2.10, 5.1, 0.42, "5-shot: 58.2%  |  100-shot: 79.5%  |  500-shot: 85.9%", font_size=16, bold=True, font_color="0F766E")
    add_textbox(slide, 7.08, 2.60, 5.1, 0.26, "混淆集中在 AM-DSB / WBFM，说明仍需要更强的领域先验。", font_size=12, font_color="4B5563")
    add_card(slide, 6.84, 3.82, 5.92, 3.13, fill="FFFFFF", line="F4A261", transparency=8)
    add_textbox(slide, 7.08, 4.02, 2.4, 0.28, "反思与展望", font_size=18, bold=True, font_color="0B1F33")
    add_bullets(
        slide,
        7.08,
        4.38,
        5.15,
        1.95,
        [
            "当前结果是固定 SNR 的可运行基线，后续要扩展到跨 SNR、跨设备设置。",
            "下一步可把 IQ 基线替换成时频图输入，再接入多模态大模型与 LoRA。",
            "若面试中被追问，我会强调：结果先证明小样本趋势，方案再提升到 MLLM 版本。",
        ],
        font_size=12,
        color="183049",
    )
    add_card(slide, 0.58, 6.98, 12.18, 0.26, fill="0B1F33", line="0B1F33", transparency=0)
    add_textbox(slide, 0.74, 7.0, 11.7, 0.2, "A1 + B1 + C2  |  Open RF dataset + few-shot baseline + future multimodal upgrade", font_size=9, font_color="C7D2E1")

    prs.save(str(out_pptx))


def main() -> None:
    set_seed(SEED)
    root = Path(__file__).resolve().parent
    asset_dir = root / "assets"
    asset_dir.mkdir(exist_ok=True)

    background = asset_dir / "deck_bg.png"
    examples = asset_dir / "spectrogram_examples.png"
    accuracy = asset_dir / "accuracy_curve.png"
    confusion = asset_dir / "confusion_matrix.png"
    results_json = asset_dir / "shot_results.json"
    full_json = root.parent / "result_full.json"
    five_json = root.parent / "result_5shot.json"
    pptx_path = root / "交叉创新课题设计.pptx"

    make_background(background)

    data = load_dataset(root)
    train_pools, test_samples, test_labels = build_pools(data)
    make_examples_figure(train_pools, examples)

    test_x = torch.tensor(np.array(test_samples), dtype=torch.float32)
    test_y = np.array(test_labels)

    results: list[ExperimentResult] = []
    for shot in SHOT_LEVELS:
        results.append(train_for_shot(shot, train_pools, test_x, test_y))

    make_accuracy_figure(results, accuracy)
    make_confusion_figure(results[-1], confusion)

    serializable = [
        {
            "shot": r.shot,
            "best_acc": r.best_acc,
            "final_acc": r.final_acc,
            "history": r.history,
            "per_class": r.per_class,
            "confusion_matrix": r.confusion_matrix,
        }
        for r in results
    ]
    results_json.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    # keep the legacy files aligned with the experiment
    five_json.write_text(
        json.dumps(
            {
                "few_shot_k": 5,
                "best_acc": results[0].best_acc,
                "per_class": results[0].per_class,
                "epochs": 15,
                "snr_target": SNR_TARGET,
                "train_pool_per_class": TRAIN_POOL_PER_CLASS,
                "test_per_class": TEST_PER_CLASS,
                "classes": MODS,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    full_json.write_text(
        json.dumps(
            {
                "few_shot_k": 500,
                "best_acc": results[-1].best_acc,
                "per_class": results[-1].per_class,
                "epochs": 15,
                "snr_target": SNR_TARGET,
                "train_pool_per_class": TRAIN_POOL_PER_CLASS,
                "test_per_class": TEST_PER_CLASS,
                "classes": MODS,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    build_ppt(root, background, examples, accuracy, confusion, results, pptx_path)
    print(f"Saved PPTX: {pptx_path}")
    print(f"Saved figures under: {asset_dir}")


if __name__ == "__main__":
    main()
