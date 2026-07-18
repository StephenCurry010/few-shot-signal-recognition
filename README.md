# Few-Shot Wireless Signal Recognition with MLLM

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-ee4c2c)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

交叉创新课题：基于多模态大模型的小样本宽带信号检测与识别

## 课题组合

- **A2**: 基于时频图的宽带信号检测与识别
- **B1**: 大语言模型 / 多模态大模型
- **C2**: 小样本学习

## 核心思路

将无线信号的时频图视为"图像"，借助多模态大模型（MLLM）的视觉先验知识，通过 LoRA 进行参数高效微调，在少量标注样本条件下实现稳定的信号调制识别。

## 实验成果

### 三数据集对比实验

在同一套 few-shot 方法下，对比三个公开/合成数据集的性能差异：

| Dataset | Input | Classes | Best (500-shot) | Key Challenge |
|---------|-------|---------|-----------------|---------------|
| RadioML 2016.10a | 2 x 128 IQ | BPSK, QPSK, QAM16, AM-DSB, WBFM | **84.4%** | Short sequence, AM-DSB vs WBFM confusion |
| RadioML 2018 SNR30 | 1 x 1024 | BPSK, QPSK, 16QAM, AM-DSB-WC, FM | **94.4%** | Long sequence helps, QPSK vs 16QAM boundary |
| TorchSig Synthetic | 2 x 1024 IQ | bpsk, qpsk, 16qam, am-dsb, fm | **97.7%** | Clean distribution, highest ceiling |

### Few-Shot Accuracy Curve

| Shot | 2016.10a | 2018 SNR30 | TorchSig |
|------|---------:|-----------:|---------:|
| 5    | 38.7%    | 39.5%      | 29.6%    |
| 20   | 45.2%    | 39.3%      | 46.5%    |
| 50   | 63.6%    | 36.6%      | 63.6%    |
| 100  | 81.0%    | 66.0%      | 73.0%    |
| 200  | 83.2%    | 92.2%      | 87.1%    |
| 500  | 84.4%    | 94.4%      | 97.7%    |

核心结论：**少样本识别的瓶颈不只是"模型不够大"，更是数据本身的可分性、序列长度、SNR 和类定义共同决定的。**

## 项目结构

```
.
├── _work/
│   ├── dataset/              # 数据集生成与处理
│   │   ├── generate_RML2016.10a.py
│   │   ├── generate_RML2016.04c.py
│   │   ├── generate_alphabet_dataset.py
│   │   └── ...
│   ├── radioml_cldnn/        # CNN/LSTM baseline 模型
│   └── radioml_exp/          # 实验数据与提取
├── signal_ppt/
│   ├── signal_ppt.html       # 面试答辩 PPT (HTML)
│   ├── run_three_dataset_experiment.py
│   ├── render_three_dataset_plots.py
│   ├── three_dataset_results.json
│   ├── three_dataset_summary.md
│   └── assets/               # 可视化图表
├── README.md
└── requirements.txt
```

## 快速开始

### 环境配置

```bash
pip install torch torchvision torchaudio
pip install numpy matplotlib scipy scikit-learn
```

### 运行三数据集实验

```bash
cd signal_ppt
python run_three_dataset_experiment.py
```

### 生成可视化图表

```bash
python render_three_dataset_plots.py
```

### 查看 PPT

用浏览器打开 `signal_ppt/signal_ppt.html`，按 `→` / `←` 切换幻灯片，`F` 全屏。

## 技术要点

1. **冻结视觉主干**：保留通用视觉表征，只微调任务相关层，减少小样本过拟合
2. **LoRA 低秩适配**：只更新少量低秩矩阵，训练成本低、迭代快
3. **结构化 Prompt + Few-shot**：引导模型关注时频能量脊、突发结构等稳定特征
4. **因果约束设计**：显式冻结视觉编码器，避免模型过拟合到训练集特有的噪声模式

## 局限与展望

1. 实时性：MLLM 推理开销高，边缘部署需量化/蒸馏
2. 域偏移：跨设备、跨场景分布变化会削弱泛化，需引入域自适应
3. 后续方向：扩展 2018 原生 24 类、加入同频干扰、接入时频图多模态分支

## License

MIT
