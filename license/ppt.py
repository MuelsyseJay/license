#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成幻灯片用的示意图（使用 matplotlib + PIL）
运行： python generate_images.py
会在当前目录生成 images/ 文件夹，包含 slide01..slide10 的 PNG 文件
"""

import os
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Circle
from PIL import Image, ImageDraw, ImageFont

OUTDIR = "images"
os.makedirs(OUTDIR, exist_ok=True)

# 尝试加载常用中文字体路径（若不存在会退回默认字体）
def get_font(size=20):
    # 尝试几种常见路径
    candidates = [
        "fonts/platech.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def save_fig(fig, path, dpi=150):
    fig.tight_layout(pad=0.5)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# Slide 1: Pipeline 流程图
def slide_pipeline(path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis('off')

    boxes = [
        ("输入图像", 0.5, 2.5),
        ("检测 (YOLOv5)\nbbox + 4 pts", 3.2, 2.5),
        ("透视校正\n四点变换", 5.5, 2.5),
        ("识别 (CRNN/Transformer)\n字符序列输出", 8.0, 2.5),
    ]
    for text, x, y in boxes:
        rect = FancyBboxPatch((x - 1.2, y - 0.6), 2.4, 1.2, boxstyle="round,pad=0.1", fc="#F2F7FF", ec="#3A7BD5")
        ax.add_patch(rect)
        ax.text(x, y, text, fontsize=12, ha='center', va='center')

    # arrows
    for x1, x2 in [(1.7, 2.7), (4.7, 5.7), (7.2, 7.8)]:
        arr = FancyArrowPatch((x1, 2.5), (x2, 2.5), arrowstyle='-|>', mutation_scale=20, lw=1.5, color="#333")
        ax.add_patch(arr)

    ax.set_title("系统总体流程（Pipeline）", fontsize=16)
    save_fig(fig, path)


# Slide 2: Data & Annotation visualization (示意)
def slide_data(path):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].axis('off')
    # 绘制示例图片与 bbox + 4 corner
    w, h = 320, 200
    axs[0].set_xlim(0, w)
    axs[0].set_ylim(0, h)
    axs[0].invert_yaxis()
    axs[0].add_patch(Rectangle((0, 0), w, h, facecolor="#EEE"))
    # 模拟车牌框
    bbox = (70, 80, 220, 115)  # x1,y1,x2,y2
    axs[0].add_patch(Rectangle((bbox[0], bbox[1]), bbox[2]-bbox[0], bbox[3]-bbox[1], edgecolor='r', lw=2, fill=False))
    # 四点
    pts = [(80, 85), (210, 78), (222, 103), (88, 110)]
    for i, p in enumerate(pts):
        axs[0].add_patch(Circle(p, radius=3, color='yellow'))
        axs[0].text(p[0]+5, p[1], f"P{i}", color='black', fontsize=10)
    axs[0].text(160, 20, "示例图：bbox + 4 个角点", ha='center')

    # 右侧柱状图 (样本分布)
    axs[1].bar(["单层", "双层"], [820, 180], color=["#4C9F70", "#F2A541"])
    axs[1].set_title("训练集中单/双层车牌比例")
    axs[1].set_ylabel("样本数")
    save_fig(fig, path)


# Slide 3: Detection architecture
def slide_detection_arch(path):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis('off')
    # draw big backbone, neck, head
    components = [("Backbone\n(CSP, Conv)", 1.5), ("Neck\n(FPN/PAN)", 4.5), ("Head\n(anchors, bbox, lm)", 7.5)]
    for name, cx in components:
        rect = FancyBboxPatch((cx - 1.1, 1.2), 2.2, 1.2, boxstyle="round", fc="#FFF7E6", ec="#C07A00")
        ax.add_patch(rect)
        ax.text(cx, 1.8, name, ha='center', va='center', fontsize=12)

    # multi-scale arrows / outputs
    ax.arrow(1.5, 1.2, 1.6, 0, head_width=0.1, head_length=0.15, fc='k', ec='k')
    ax.arrow(4.5, 1.2, 1.6, 0, head_width=0.1, head_length=0.15, fc='k', ec='k')

    # draw small feature maps
    ax.text(1.5, 0.4, "P3: 80x80\n(小目标)", ha='center')
    ax.text(4.5, 0.4, "P4: 40x40\n(中等目标)", ha='center')
    ax.text(7.5, 0.4, "P5: 20x20\n(大目标)", ha='center')

    # formula text
    ax.text(1.5, 3.4, "BBox 解码（示意）：\nbx = sigmoid(tx) + gx\nbw = anchor_w * exp(tw)", fontsize=11, ha='center')
    ax.set_title("检测模型结构（示意）", fontsize=16)
    save_fig(fig, path)


# Slide 4: Recognition architecture (CRNN)
def slide_recognition_arch(path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')
    # Boxes for CNN -> collapse -> RNN -> CTC
    names = [("CNN\n(特征提取)", 1.8), ("Collapse\n(height pooling)", 4.0), ("BiLSTM\n(序列建模)", 6.2), ("FC + Softmax\n(字符概率)", 8.4)]
    for name, cx in names:
        rect = FancyBboxPatch((cx - 1.0, 1.0), 2.0, 1.0, boxstyle="round", fc="#E8F8F5")
        ax.add_patch(rect)
        ax.text(cx, 1.5, name, ha='center', va='center', fontsize=11)

    for i in range(len(names)-1):
        ax.arrow(names[i][1]+0.9, 1.5, names[i+1][1]-(names[i][1]+0.9), 0, head_width=0.08, head_length=0.12, color='k')

    ax.text(5.3, 0.2, "CTC 解码示意：去除连续重复 & blank -> 字符串", fontsize=11, ha='center')
    ax.set_title("识别模型（CRNN）结构示意", fontsize=16)
    save_fig(fig, path)


# Slide 5: Loss curves (synthetic)
def slide_loss(path):
    epochs = np.arange(1, 101)
    box_loss = np.exp(-0.03*epochs) + 0.02*np.random.rand(len(epochs))
    obj_loss = np.exp(-0.02*epochs) + 0.03*np.random.rand(len(epochs))
    cls_loss = np.exp(-0.04*epochs) + 0.01*np.random.rand(len(epochs))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(epochs, box_loss, label='box_loss')
    ax.plot(epochs, obj_loss, label='obj_loss')
    ax.plot(epochs, cls_loss, label='cls_loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.set_title("训练损失曲线（示例，合成数据）")
    save_fig(fig, path)


# Slide 6: Optimization details (lr schedule)
def slide_optimization(path):
    steps = np.linspace(0, 1, 200)
    # warmup + cosine
    warmup = 0.05
    lr0 = 0.01
    lrs = []
    for t in steps:
        if t < warmup:
            lrs.append(lr0 * (t/warmup))
        else:
            # cosine
            tt = (t - warmup) / (1 - warmup)
            lrs.append(0.5 * lr0 * (1 + math.cos(math.pi * tt)))
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(steps * 100, lrs)
    ax.set_xlabel('Training %')
    ax.set_ylabel('Learning Rate')
    ax.set_title('学习率策略：Warmup + Cosine Annealing（示意）')
    save_fig(fig, path)


# Slide 7: Deployment flow
def slide_deploy(path):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')
    nodes = [("PyTorch (.pt)", 1.5), ("ONNX (.onnx)", 4.0), ("TensorRT (.trt)\nGPU", 6.5), ("Edge\n(OpenVINO/NCNN)", 9.0)]
    for name, x in nodes:
        rect = FancyBboxPatch((x - 1.2, 1.0), 2.4, 1.0, boxstyle="round", fc="#FFF0F0", ec="#B03A2E")
        ax.add_patch(rect)
        ax.text(x, 1.5, name, ha='center', va='center', fontsize=11)
    for i in range(len(nodes)-1):
        ax.arrow(nodes[i][1]+1.0, 1.5, nodes[i+1][1]-(nodes[i][1]+1.0)-0.1, 0, head_width=0.08, head_length=0.12, color='k')
    ax.text(5.0, 2.7, "导出 / 简化 / 优化：onnx-simplifier, FP16, INT8(QAT), TensorRT", ha='center')
    ax.set_title("部署流程示意", fontsize=16)
    save_fig(fig, path)


# Slide 8: Example results visualization (simulated)
def slide_results(path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.set_xlim(0, 800)
    ax.set_ylim(0, 450)
    ax.axis('off')
    ax.add_patch(Rectangle((0, 0), 800, 450, facecolor="#F7F7F7"))
    # simulate car and plate boxes
    car_box = (50, 120, 750, 370)
    ax.add_patch(Rectangle((car_box[0], car_box[1]), car_box[2]-car_box[0], car_box[3]-car_box[1], edgecolor='#444', lw=1.2))
    # two plates
    p1 = (120, 260, 300, 305)
    p2 = (520, 240, 660, 290)
    ax.add_patch(Rectangle((p1[0], p1[1]), p1[2]-p1[0], p1[3]-p1[1], edgecolor='r', lw=2))
    ax.text(p1[0]+5, p1[1]-10, "粤A·12345 (0.98)", color='red', fontsize=12)
    ax.add_patch(Rectangle((p2[0], p2[1]), p2[2]-p2[0], p2[3]-p2[1], edgecolor='lime', lw=2))
    ax.text(p2[0]+5, p2[1]-10, "苏B·9K7H2 (0.94)", color='green', fontsize=12)
    ax.set_title("示例推理结果（检测 + 识别）", fontsize=14)
    save_fig(fig, path)


# Slide 9: Failure cases (3 examples)
def slide_failures(path):
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    texts = [
        ("远距且分辨率低\n→ 漏检/识别错误", "#FFDAB9"),
        ("强透视/极角度\n→ 角点回归错误", "#FFE4E1"),
        ("遮挡/污损\n→ 字符错读/缺失", "#E6E6FA"),
    ]
    for ax, (t, color) in zip(axs, texts):
        ax.axis('off')
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=color))
        ax.text(0.5, 0.6, t, ha='center', va='center', fontsize=14)
        # small visualization: box + distorted plate
        ax.add_patch(Rectangle((0.15, 0.2, 0.7, 0.25), transform=ax.transAxes, fill=False, edgecolor='r', lw=2))
        ax.text(0.5, 0.35, "示意图", ha='center', transform=ax.transAxes)
    fig.suptitle("失败案例与原因（示意）", fontsize=16)
    save_fig(fig, path)


# Slide 10: Conclusion & next steps
def slide_conclusion(path):
    W, H = 1200, 675
    img = Image.new("RGB", (W, H), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font_title = get_font(36)
    font = get_font(22)
    draw.text((80, 60), "总结与未来方向", font=font_title, fill=(30, 30, 30))
    bullets = [
        "• 数据增强为核心：透视 / 污损 / 低分辨率模拟",
        "• 多任务损失平衡：使用 CIoU + SmoothL1(landmarks) + Uncertainty weighting",
        "• 识别层改进：attention decoder / 语法约束后处理",
        "• 部署优化：ONNX -> TensorRT (FP16)；必要时 QAT + Distillation",
    ]
    y = 140
    for b in bullets:
        draw.text((120, y), b, font=font, fill=(50, 50, 50))
        y += 60
    img.save(path)


# Generate all slides
if __name__ == "__main__":
    print("生成 images/slide01_pipeline.png ...")
    slide_pipeline(os.path.join(OUTDIR, "slide01_pipeline.png"))
    print("生成 images/slide02_data.png ...")
    slide_data(os.path.join(OUTDIR, "slide02_data.png"))
    print("生成 images/slide03_detection_arch.png ...")
    slide_detection_arch(os.path.join(OUTDIR, "slide03_detection_arch.png"))
    print("生成 images/slide04_recognition_arch.png ...")
    slide_recognition_arch(os.path.join(OUTDIR, "slide04_recognition_arch.png"))
    print("生成 images/slide05_loss.png ...")
    slide_loss(os.path.join(OUTDIR, "slide05_loss.png"))
    print("生成 images/slide06_optimization.png ...")
    slide_optimization(os.path.join(OUTDIR, "slide06_optimization.png"))
    print("生成 images/slide07_deploy.png ...")
    slide_deploy(os.path.join(OUTDIR, "slide07_deploy.png"))
    print("生成 images/slide08_results.png ...")
    slide_results(os.path.join(OUTDIR, "slide08_results.png"))
    print("生成 images/slide09_failures.png ...")
    slide_failures(os.path.join(OUTDIR, "slide09_failures.png"))
    print("生成 images/slide10_conclusion.png ...")
    slide_conclusion(os.path.join(OUTDIR, "slide10_conclusion.png"))
    print("全部生成完毕，图片保存在 images/ 目录。")