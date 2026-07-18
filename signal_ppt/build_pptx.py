from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


MODS = ["BPSK", "QPSK", "AM-DSB", "WBFM", "GFSK"]


def add_textbox(slide, left, top, width, height, text, font_size=16, color="FFFFFF", bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = "Microsoft YaHei"
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)
    return box


def add_bullets(slide, left, top, width, height, items, font_size=13, color="203040"):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(5)
        run = p.add_run()
        run.text = f"• {item}"
        run.font.name = "Microsoft YaHei"
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor.from_string(color)
    return box


def add_card(slide, left, top, width, height, fill="FFFFFF", line="D8E3F0"):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(fill)
    shape.line.color.rgb = RGBColor.from_string(line)
    shape.line.width = Pt(1.1)
    return shape


def add_full_bg(slide, bg_path: Path):
    slide.shapes.add_picture(str(bg_path), 0, 0, width=Inches(13.333), height=Inches(7.5))


def add_title(slide, title, subtitle):
    add_textbox(slide, 0.58, 0.34, 8.8, 0.62, title, font_size=27, bold=True)
    add_textbox(slide, 0.6, 0.95, 11.0, 0.28, subtitle, font_size=11, color="C7D2E1")
    bar = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0.58), Inches(1.2), Inches(1.0), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = RGBColor.from_string("4CC9F0")
    bar.line.color.rgb = RGBColor.from_string("4CC9F0")


def main():
    root = Path(__file__).resolve().parent
    asset = root / "assets"
    bg = asset / "deck_bg.png"
    examples = asset / "spectrogram_examples.png"
    accuracy = asset / "accuracy_curve.png"
    confusion = asset / "confusion_matrix.png"
    results = json.loads((asset / "shot_results.json").read_text(encoding="utf-8"))

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1
    slide = prs.slides.add_slide(blank)
    add_full_bg(slide, bg)
    add_textbox(slide, 0.62, 0.55, 7.8, 1.0, "基于多模态大模型的\n小样本通信信号识别", font_size=26, bold=True)
    add_textbox(slide, 0.66, 1.72, 8.0, 0.3, "A1 + B1 + C2  |  RadioML 2016.10a  |  10 dB 预实验", font_size=13, color="C7D2E1")
    add_card(slide, 0.62, 2.12, 5.0, 2.35)
    add_textbox(slide, 0.84, 2.34, 2.0, 0.28, "研究动机", font_size=18, color="0B1F33", bold=True)
    add_bullets(
        slide,
        0.84,
        2.68,
        4.4,
        1.35,
        [
            "真实标注昂贵，通信场景里很难快速积累大量样本",
            "SNR 波动和设备差异会带来明显域偏移",
            "希望用大模型视觉先验 + 参数高效迁移，把少样本任务做稳",
        ],
        font_size=13,
        color="183049",
    )
    add_card(slide, 5.82, 2.12, 6.9, 2.35, fill="FFFDF8", line="F4A261")
    add_textbox(slide, 6.04, 2.34, 2.0, 0.28, "预实验思路", font_size=18, color="0B1F33", bold=True)
    add_bullets(
        slide,
        6.04,
        2.68,
        5.8,
        1.35,
        [
            "先用公开 RadioML 数据验证少样本趋势",
            "再把时频图和多模态大模型纳入正式方案",
            "本次结果用于说明：样本越少，性能越依赖先验与迁移",
        ],
        font_size=13,
        color="183049",
    )
    slide.shapes.add_picture(str(examples), Inches(0.62), Inches(4.72), width=Inches(12.0), height=Inches(2.14))

    # Slide 2
    slide = prs.slides.add_slide(blank)
    add_full_bg(slide, bg)
    add_title(slide, "研究方案与预实验设置", "冻结视觉先验 -> 少样本迁移 -> 1D CNN baseline 预验证")
    add_card(slide, 0.58, 1.54, 6.05, 5.45)
    add_textbox(slide, 0.82, 1.78, 2.1, 0.28, "方法框架", font_size=18, color="0B1F33", bold=True)
    nodes = [
        ("IQ waveform", "Raw complex I/Q"),
        ("Normalize", "Unit-power scaling"),
        ("1D CNN", "Signal-level encoder"),
        ("Few-shot", "5/20/50/... shots"),
        ("Future path", "MLLM + LoRA"),
    ]
    x0, y0, node_w, node_h, gap = 0.86, 2.28, 0.95, 0.82, 0.14
    for i, (head, sub) in enumerate(nodes):
        add_card(slide, x0 + i * (node_w + gap), y0, node_w, node_h, fill="F8FBFF", line="A8DADC")
        add_textbox(slide, x0 + i * (node_w + gap) + 0.03, y0 + 0.10, node_w - 0.06, 0.18, head, font_size=11, color="0B1F33", bold=True, align=PP_ALIGN.CENTER)
        add_textbox(slide, x0 + i * (node_w + gap) + 0.03, y0 + 0.38, node_w - 0.06, 0.18, sub, font_size=9, color="4B5563", align=PP_ALIGN.CENTER)
        if i < len(nodes) - 1:
            arrow = slide.shapes.add_shape(
                MSO_AUTO_SHAPE_TYPE.RIGHT_ARROW,
                Inches(x0 + i * (node_w + gap) + node_w + 0.015),
                Inches(y0 + 0.27),
                Inches(0.12),
                Inches(0.24),
            )
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = RGBColor.from_string("4CC9F0")
            arrow.line.color.rgb = RGBColor.from_string("4CC9F0")
    add_textbox(slide, 0.82, 3.25, 2.0, 0.28, "实验设置", font_size=17, color="0B1F33", bold=True)
    add_bullets(
        slide,
        0.82,
        3.56,
        5.25,
        2.25,
        [
            "数据集：RadioML 2016.10a 公开镜像",
            f"类别：{', '.join(MODS)}",
            "场景：固定 10 dB，做可复现少样本验证",
            "评价：accuracy + confusion matrix",
            "作用：先证明少样本趋势，再切换到时频图 + MLLM 主方案",
        ],
        font_size=12,
        color="183049",
    )
    slide.shapes.add_picture(str(accuracy), Inches(6.92), Inches(1.63), width=Inches(5.8), height=Inches(4.0))
    add_card(slide, 6.92, 5.8, 5.8, 1.03, fill="FFFDF8", line="F4A261")
    add_textbox(
        slide,
        7.1,
        5.99,
        5.45,
        0.4,
        "关键观察：样本数从 5 提升到 500 时，准确率从 58.2% 提升到 85.9%。",
        font_size=13,
        color="0B1F33",
    )

    # Slide 3
    slide = prs.slides.add_slide(blank)
    add_full_bg(slide, bg)
    add_title(slide, "结果与反思", "少样本有效，但 AM-DSB 与 WBFM 仍存在混淆")
    slide.shapes.add_picture(str(confusion), Inches(0.58), Inches(1.56), width=Inches(6.05), height=Inches(5.4))
    add_card(slide, 6.84, 1.56, 5.92, 2.0)
    add_textbox(slide, 7.08, 1.77, 2.0, 0.25, "主要结果", font_size=18, color="0B1F33", bold=True)
    add_textbox(slide, 7.08, 2.11, 5.15, 0.32, "5-shot: 58.2%  |  100-shot: 79.5%  |  500-shot: 85.9%", font_size=16, color="0F766E", bold=True)
    add_textbox(slide, 7.08, 2.58, 5.15, 0.24, "混淆集中在 AM-DSB / WBFM，说明仍需要更强的领域先验。", font_size=12, color="4B5563")
    add_card(slide, 6.84, 3.84, 5.92, 3.1, fill="FFFDF8", line="F4A261")
    add_textbox(slide, 7.08, 4.04, 2.2, 0.25, "反思与展望", font_size=18, color="0B1F33", bold=True)
    add_bullets(
        slide,
        7.08,
        4.38,
        5.1,
        2.0,
        [
            "当前结果是固定 SNR 的可运行基线，后续要扩展到跨 SNR、跨设备设置。",
            "下一步可把 IQ 基线替换成时频图输入，再接入多模态大模型与 LoRA。",
            "如果面试被追问，我会强调：结果先证明少样本趋势，方案再升级到 MLLM 版本。",
        ],
        font_size=12,
        color="183049",
    )
    footer = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0.58), Inches(7.0), Inches(12.18), Inches(0.24))
    footer.fill.solid()
    footer.fill.fore_color.rgb = RGBColor.from_string("0B1F33")
    footer.line.color.rgb = RGBColor.from_string("0B1F33")
    add_textbox(slide, 0.78, 7.01, 11.8, 0.16, "A1 + B1 + C2  |  Open RF dataset + few-shot baseline + future multimodal upgrade", font_size=9, color="C7D2E1")

    out = root / "交叉创新课题设计.pptx"
    prs.save(str(out))
    print(out)


if __name__ == "__main__":
    main()
