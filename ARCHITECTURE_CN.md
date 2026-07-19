# 技术架构 — histone-peak-ai

## 概述

`histone_peak_ai` 是一个基于 PyTorch 的 2D 峰检测器，用于组蛋白翻译后修饰（PTM）LC-MS/MS 数据。它从 MS1 扫描中检测肽段变体（未修饰基线 + 修饰形式如乙酰化、甲基化），并输出每个峰的起止保留时间。

## 两阶段检测

### 阶段一：基线发现（无需模型）

对内置肽段库中的每个肽段组：

1. 从分子式计算基线（仅 propionyl [+56]）前体 m/z
2. 在整个 RT 范围内提取 EIC（提取离子色谱图）
3. 通过平滑和信噪比过滤找到峰顶（最大强度点）
4. 峰顶 RT 成为该肽段所有变体的参考点

### 阶段二：变体确认（模型）

对库中的每个修饰变体：

1. 估算变体 RT = 基线_RT + 库中的 RT 偏移
2. 以 (变体_RT, 变体_m/z) 为中心构建 2D 热力图
3. 计算上下文特征：[mz_offset, rt_offset, mod_type_code, is_baseline]
4. 运行 CNN 模型 → sigmoid → 概率分数
5. 若概率 ≥ 阈值（0.5）：峰确认存在

### 阶段三：边界提取（EIC）

对每个模型确认的峰：

1. 在预测 RT 中心附近（±120s 窗口）提取 EIC
2. 找到峰顶（最高强度扫描）
3. 从峰顶向左走，直到强度降到峰顶的 5% 以下（或开始上升）
4. 从峰顶向右走，直到相同条件
5. 限制宽度在 3s~120s 之间
6. 通过梯形积分计算峰面积

## 模块参考

### model.py — 神经网络

**`PeakMultiOutput`**（26,530 参数）

```
输入:  heatmap  (batch, 1, 180, 200) — RT x m/z 强度图谱
       context  (batch, 4) — [mz_offset_norm, rt_offset_norm, mod_type_code, is_baseline]

输出:  binary_logit  (batch,) — 是否存在峰值？（原始 logit）
       rt_offset     (batch,) — RT 偏移预测（bins）
```

架构：
```
共享 2D CNN 编码器:
  Conv2d(1, 16, 3, pad=1) → BN → ReLU
  Conv2d(16, 32, 3, pad=1) → BN → ReLU → MaxPool(2) → Dropout2d(0.3)
  Conv2d(32, 32, 3, pad=1) → BN → ReLU → MaxPool(2) → Dropout2d(0.3)
  Conv2d(32, 32, 3, pad=1) → BN → ReLU → MaxPool(2) → Dropout2d(0.3)
  AdaptiveAvgPool2d(1) → (batch, 32)

上下文编码器:
  Linear(4, 16) → ReLU → Dropout(0.3) → Linear(16, 16) → ReLU

融合:
  Concat(CNN[32], Context[16]) → Linear(48, 32) → ReLU → Dropout(0.3)

二分类头:
  Linear(32, 16) → ReLU → Dropout(0.3) → Linear(16, 1)

RT 回归头:
  Linear(32, 16) → ReLU → Dropout(0.3) → Linear(16, 1)
```

训练：`BCEWithLogitsLoss(pos_weight)` + `0.5 * HuberLoss(delta=1.0)`，AdamW (lr=1e-3, wd=1e-4)，CosineAnnealingLR。基于验证损失早停（patience=15）。最佳模型在 epoch 61。

### peptide_library.py — 内置肽段库

硬编码的 9 个组蛋白肽段、41 个变体的库。每个 `PeptideVariant` 存储：
- 蛋白、肽段序列、修饰字符串、肽段注释
- 分子式、电荷
- 前体 m/z（从分子式自动计算）
- `is_baseline` 标志（仅 propionyl [+56] 时为 true）
- `rt_offset_min`（相对基线的中位 RT 偏移，从训练数据计算）
- `mod_type_code`（0=基线, 1=[+42], 2=[+70], 3=[+28], 4=混合）

`build_library()` 返回 `List[PeptideGroup]`，每个组有基线和所有变体。

### predict_mzml.py — 预测流程

`predict_mzml(model, scans, config)`：
1. 加载肽段库
2. 对每个肽段组：通过 EIC 扫描找到基线 RT（`_find_baseline_rt()`）
3. 对每个变体：构建热力图（`_make_heatmap()`），计算上下文，运行模型
4. 对确认的峰：提取 EIC 边界（`extract_eic()` + `detect_peak_boundaries()`）
5. 返回 `List[PeakBoundary]`

无需 CSV 注释文件。mzML 文件是唯一输入。

### peak_boundary.py — EIC 边界检测

- `extract_eic(scans, target_mz, mz_tol_ppm, rt_center, rt_window)` — 为目标 m/z 提取 (rt_array, intensity_array)
- `detect_peak_boundaries(rt_arr, int_arr, apex_hint, threshold_ratio)` — 从 EIC 找峰的起止。从峰顶向左/右走，直到强度降到 threshold_ratio（默认 5%）以下或开始上升。返回 (rt_start, rt_end, rt_apex, apex_intensity, peak_area)。

### dataset.py — 训练数据集

**`AnchorBasedDataset`** 产生 (heatmap, label, context, rt_offset_target) 元组。

每个注释：
1. **1 个正样本** — 以注释点为中心
2. **N 个负样本**（默认 3）— 随机 RT + 随机化上下文（防止捷径学习）
3. **2 个 RT 抖动** — ±10s
4. **2 个 m/z 抖动** — ±0.05 Da

热力图：±60s RT × ±2.0 Da m/z 窗口，分箱到 180×200，log1p 归一化。

上下文：`[mz_offset/50, rt_offset/3600, mod_type_code/4, is_baseline]`

### train.py — 训练流程

严格的基于 CSV 的数据拆分：
- 训练 CSV → `train/` mzML 文件（12 个文件，3,914 个样本）
- 验证 CSV → `val/` mzML 文件（6 个文件，2,493 个样本）
- 测试 CSV → 训练期间从不加载

多进程 mzML 加载（8 个 worker），16 个 DataLoader worker。保存最佳检查点。

### evaluate_boundaries.py — 评估流程

在 CSV 引用的 mzML 文件上运行模型（与训练/验证拆分逻辑相同），然后提取峰边界。报告每个文件和整体的 TP/FP/FN/精确率/召回率/F1。

### csv_reader.py — 注释解析

解析 Skyline CSV 导出文件。关键数据结构：
- `AnnotatedPrecursor` — 一行注释（蛋白、肽段、修饰、m/z、RT、电荷、偏移）
- `PrecursorGroup` — 按（文件、肽段）分组，识别基线

### mzml_reader.py — mzML 加载

双策略读取器：
1. pymzML（快速，标准）
2. lxml iterparse（大文件/损坏文件的回退）

仅筛选 MS1 扫描，应用 min_intensity 阈值。

### cli.py — 命令行接口

三个子命令：
- `predict` — 仅 mzML → 峰边界 CSV（使用内置肽段库）
- `train` — 训练 CSV + 验证 CSV + mzML 目录 → model.pt
- `evaluate-boundaries` — CSV + mzML 目录 → 边界 CSV + 指标

## 数据流

### 预测流程（无需 CSV）

```
mzML 文件 ──→ read_ms1_scans() ──→ MS1Scan[]
                                      │
                 peptide_library.build_library()
                                      │
            对每个肽段组:
              ├─ _find_baseline_rt()  → 基线 RT
              │
            对每个变体:
              ├─ _make_heatmap(rt=基线_RT + 偏移, mz=变体_mz)
              ├─ model.forward(heatmap, context) → 概率
              ├─ if 概率 >= 阈值:
              │     ├─ extract_eic() → (rt_arr, int_arr)
              │     ├─ detect_peak_boundaries() → (start, end, apex)
              │     └─ PeakBoundary
              │
            write_boundaries_csv()
```

### 训练流程

```
MS1_modifications_train.csv ──→ read_annotations() ──→ AnnotatedPrecursor[]
MS1_modifications_val.csv   ──→ read_annotations() ──→ AnnotatedPrecursor[]
                                                                │
train/ mzML 文件 ──→ read_ms1_scans() ──→ MS1Scan[][]
val/   mzML 文件 ──→ read_ms1_scans() ──→ MS1Scan[][]
                                                                │
                                        group_annotations_by_precursor()
                                        add_offset_features_to_annotations()
                                                                │
                                        AnchorBasedDataset(train)
                                        AnchorBasedDataset(val)
                                                                │
                                DataLoader + PeakMultiOutput()
                                                                │
                            BCEWithLogitsLoss + HuberLoss + AdamW
                                                                │
                                            model.pt (最佳 epoch)
```

## 架构决策

### 为什么两阶段（基线发现 + 模型确认）？

未修饰（仅 propionyl）基线峰是最强的变体，存在于每个样本中。通过先扫描全色谱图找到基线 m/z，我们获得了稳健的 RT 锚点，无需注释 CSV。模型然后确认每个修饰变体是否确实存在于预期的偏移位置。

### 为什么内置肽段库？

组蛋白 PTM 分析针对的是一组固定的已知肽段和修饰。硬编码库（分子式、电荷、RT 偏移）消除了预测时需要用户提供注释文件的需求，使工具可以用一条命令运行。

### 为什么在热力图上使用 2D CNN？

MS1 数据本质上是二维的（RT x m/z）。CNN 保留了空间结构 — 相邻峰存在相互作用，网络可以根据局部上下文学习区分真实峰与噪声。

### 为什么使用随机化负上下文？

负样本使用随机上下文特征，防止模型仅通过识别基线上下文（is_baseline=1.0 且偏移为零）来分类负样本，避免捷径学习。

### 为什么基于 EIC 的边界检测？

模型确认峰存在但不直接输出边界。提取 EIC 并从峰顶向下走到 5% 强度阈值是一种稳健、可解释的方法，与分析人员手动定义峰边界的方式一致。

## 模型详情

- **参数量**：26,530
- **检查点大小**：~199 KB
- **训练**：72 个 epoch（patience=15 早停），最佳在 epoch 61
- **硬件**：NVIDIA RTX 3070, CUDA 12.8
- **训练时间**：~30 分钟
- **推理时间**：~3s/mzML 文件（加载后）
