# histone-peak-ai

用于组蛋白翻译后修饰（PTM）LC-MS/MS 数据的 PyTorch 2D 峰检测器。从 MS1 扫描中检测未修饰和修饰的肽变体，输出每个峰的起止保留时间，供人工积分使用。

## 功能特性

- **预测时无需注释 CSV** — 内置肽段库覆盖 9 个组蛋白肽段、41 个修饰变体
- **两阶段检测**：先扫描色谱图找到未修饰（仅 propionyl）基线峰，再用 CNN 模型确认每个修饰变体
- **峰边界输出**：提取 EIC（提取离子色谱图），确定每个确认峰的起止 RT
- **上下文感知 CNN**：修饰类型、m/z 偏移、RT 偏移特征引导网络
- **严格的训练/验证/测试拆分**：基于 CSV 的数据划分；测试集在训练期间从不接触

## 安装

```bash
uv sync
```

PyTorch 加速方式自动选择：Linux 使用 CUDA 12.8 版，macOS/Windows 使用 CPU 版。如需修改，编辑 `pyproject.toml` 中的 `[tool.uv.sources]`。

## 数据准备

### 第一步：将原始文件转换为 mzML

使用 [ProteoWizard msconvert](https://proteowizard.sourceforge.io/) 将 `.raw` / `.d` / `.wiff` 文件转换为 mzML：

```bash
msconvert *.raw --mzML --filter "peakPicking true 1-1" --filter "zeroSamples removeExtra" -o ./rawdata/
```

关键选项：
- `--mzML` — 输出 mzML 格式
- `--filter "peakPicking true 1-1"` — 仅中心化 MS1（不需要 MS2）
- `--filter "zeroSamples removeExtra"` — 移除零强度采样点，减小文件体积

将转换后的 `.mzML` 文件放在一个目录中，例如 `rawdata/`。

### 第二步：准备注释 CSV（仅训练/评估需要）

> **预测（`predict` 子命令）不需要 CSV。** 本节仅适用于训练和评估。

注释 CSV 是 **Skyline 导出**的文件。在 Skyline 中，使用 `File > Export > Report`，选择包含以下列的报告，导出为 CSV。

**必需列**（表头名称必须完全一致）：

| 列名 | 描述 | 示例 |
|------|------|------|
| `File Path` | mzML 文件路径（完整路径或文件名） | `Ref11075_HJ_QC0_01092025.mzML` |
| `File Name` | 源文件名 | `Ref11075_HJ_QC0_01092025.raw` |
| `Protein Name` | 蛋白标识符 | `H3_3-8` |
| `Peptide Sequence` | 未修饰肽段序列 | `TKQTAR` |
| `Peptide Modified Sequence` | Skyline 括号表示法 | `TK[+56]QTAR` |
| `Peptide Note` | 变体标签 | `H3_3_8_K4_un` |
| `Precursor Charge` | 前体电荷态（整数） | `2` |
| `Peptide Retention Time` | 保留时间（**分钟**） | `24.05` |
| `Molecule Formula` | 分子式（用于计算 m/z） | `C31H57N11O11` |
| `Isotope Label Type` | 必须包含 `light` 行 | `light` |

**可选列**：

| 列名 | 描述 | 示例 |
|------|------|------|
| `Replicate Name` | 重复标识符 | `QC0` |

**过滤规则**：
- 仅处理 `Isotope Label Type == "light"` 的行
- 按 `(protein, peptide, peptide_note, charge, file_name)` 去重
- 修饰数量受配置 `min_mods`（默认 1）和 `max_mods`（默认 3）过滤

**CSV 示例行**（简略）：

```csv
File Path,File Name,Protein Name,Peptide Sequence,Peptide Modified Sequence,Peptide Note,Precursor Charge,Peptide Retention Time,Molecule Formula,Isotope Label Type
Ref11075_HJ_QC0_01092025.mzML,Ref11075_HJ_QC0_01092025.raw,H3_3-8,TKQTAR,TK[+56]QTAR,H3_3_8_K4_un,2,24.05,C31H57N11O11,light
Ref11075_HJ_QC0_01092025.mzML,Ref11075_HJ_QC0_01092025.raw,H3_3-8,TKQTAR,TK[+70]QTAR,H3_3_8_K4_me1,2,35.55,C32H59N11O11,light
```

### 第三步：目录结构

按如下方式组织数据：

```
project_root/
├── rawdata/                    # 所有 mzML 文件
│   ├── sample1.mzML
│   ├── sample2.mzML
│   └── ...
├── train.csv                   # 训练注释 CSV
├── val.csv                     # 验证注释 CSV
├── test.csv                    # 测试注释 CSV（训练时不使用）
├── config.yaml                 # 可选配置文件
├── model.pt                    # 训练后的模型
└── src/hmrt_ai/                # 源代码
```

**mzML 文件查找逻辑**：训练/评估代码从 CSV 的 `File Path` 列读取文件名，然后在两个位置查找：
1. `--train-dir` / `--data-dir` 指定的目录（如 `data/train/`）
2. 如未找到，回退到 `<data_dir>/../rawdata/`

可以将 mzML 文件符号链接到各拆分目录中，也可以全部放在 `rawdata/` 里，代码会自动找到。

## 快速开始

### 预测（最常用）

检测 mzML 文件中所有组蛋白峰并输出峰边界：

```bash
uv run histone-peak-ai predict \
    -i ./rawdata/sample.mzML \
    -m model.pt \
    -o predictions.csv
```

或对整个目录的 mzML 文件进行预测：

```bash
uv run histone-peak-ai predict \
    -i ./rawdata/ \
    -m model.pt \
    -o predictions.csv
```

### 训练

从带注释的数据训练新模型：

```bash
uv run histone-peak-ai train \
    --train-dir ./rawdata \
    --train-csv ./train.csv \
    --val-csv ./val.csv \
    -o model.pt \
    --epochs 100 \
    --patience 15 \
    --batch-size 32 \
    --lr 0.001
```

如果省略 `--val-csv`，会从训练 CSV 文件名中替换 `train` 为 `val` 自动推断。如果省略 `--val-dir`，默认为 `<train-dir>/../val/`。

### 评估（与人工注释对比）

在 CSV 拆分上评估模型，将预测与注释进行对比：

```bash
uv run histone-peak-ai evaluate-boundaries \
    --data-dir ./rawdata \
    -i ./test.csv \
    -m model.pt \
    -o boundaries.csv
```

此命令输出峰边界和检测指标（TP/FP/FN、精确率、召回率、F1）。

## 输出格式

输出 CSV（`-o predictions.csv`）包含以下列：

| 列名 | 描述 | 示例 |
|------|------|------|
| `Protein` | 蛋白标识符 | `H3_3-8` |
| `Peptide` | 未修饰肽段序列 | `TKQTAR` |
| `Modification` | 括号表示法 | `TK[+56]QTAR` |
| `Peptide Note` | 变体标签 | `H3_3_8_K4_un` |
| `Replicate` | 重复名称（取自 mzML 文件名） | `Ref11075_HJ_QC0_01092025` |
| `Precursor m/z` | 计算的前体 m/z | `380.7192` |
| `Charge` | 前体电荷 | `2` |
| `Is Baseline` | `yes` 或 `no` | `yes` |
| `RT Start (s)` | 峰起始保留时间（秒） | `1442.8` |
| `RT Apex (s)` | 峰顶点保留时间（秒） | `1444.6` |
| `RT End (s)` | 峰结束保留时间（秒） | `1447.2` |
| `Peak Width (s)` | RT End - RT Start | `4.4` |
| `Peak Intensity` | 顶点强度 | `575389696` |
| `Peak Area` | 梯形积分面积 | `1584640573` |
| `Model Score` | 模型概率（0-1） | `1.0000` |
| `Annotated RT (s)` | 预期 RT（predict 模式下为 0.0） | `0.0` |
| `RT Start (min)` | 峰起始（分钟） | `24.047` |
| `RT Apex (min)` | 峰顶点（分钟） | `24.077` |
| `RT End (min)` | 峰结束（分钟） | `24.120` |

**输出示例行**：

```csv
Protein,Peptide,Modification,Peptide Note,Replicate,Precursor m/z,Charge,Is Baseline,RT Start (s),RT Apex (s),RT End (s),Peak Width (s),Peak Intensity,Peak Area,Model Score,Annotated RT (s),RT Start (min),RT Apex (min),RT End (min)
H3_3-8,TKQTAR,TK[+56]QTAR,H3_3_8_K4_un,Ref11075_HJ_QC0_01092025,380.7192,2,yes,1442.8,1444.6,1447.2,4.4,575389696,1584640573,1.0000,0.0,24.047,24.077,24.120
H3_3-8,TKQTAR,TK[+70]QTAR,H3_3_8_K4_me1,Ref11075_HJ_QC0_01092025,387.7271,2,no,2152.2,2156.1,2156.4,4.2,1078522,2187037,1.0000,0.0,35.870,35.935,35.940
```

在 predict 模式下，`Annotated RT (s)` 始终为 `0.0`（无真实值）。在 evaluate-boundaries 模式下，该列包含 CSV 中的注释 RT。

## CLI 参考

### `predict` — 从 mzML 检测峰（无需 CSV）

| 参数 | 简写 | 默认值 | 描述 |
|------|------|--------|------|
| `--input` | `-i` | *（必填）* | 输入 .mzML 文件或目录 |
| `--model` | `-m` | `model.pt` | 训练好的模型检查点 |
| `--output` | `-o` | stdout | 输出 CSV 路径 |
| `--config` | `-c` | *（无）* | 配置 YAML 路径 |
| `--threshold` | | `0.5` | 模型概率阈值 |
| `--threshold-ratio` | | `0.05` | EIC 强度比例（峰起止，5%） |
| `--mz-tol-ppm` | | `10.0` | EIC 提取的 m/z 容差 |
| `--rt-window` | | `120.0` | EIC 提取的 RT 窗口（秒） |
| `--no-cuda` | | | 强制 CPU |

### `train` — 训练新模型

| 参数 | 简写 | 默认值 | 描述 |
|------|------|--------|------|
| `--train-dir` | | *（必填）* | 包含训练 mzML 文件的目录 |
| `--train-csv` | | *（必填）* | 训练 CSV 文件 |
| `--val-csv` | | *（自动）* | 验证 CSV（省略时从训练 CSV 文件名自动推断） |
| `--val-dir` | | *（自动）* | 验证 mzML 目录（默认 `<train-dir>/../val/`） |
| `--output` | `-o` | `model.pt` | 输出模型路径 |
| `--config` | `-c` | *（无）* | 配置 YAML 路径 |
| `--epochs` | | `100` | 最大训练轮数 |
| `--batch-size` | | `32` | 训练批次大小 |
| `--lr` | | `1e-3` | 学习率 |
| `--patience` | | `15` | 早停耐心值 |
| `--no-cuda` | | | 强制 CPU |

### `evaluate-boundaries` — 带真实值评估

| 参数 | 简写 | 默认值 | 描述 |
|------|------|--------|------|
| `--data-dir` | | *（必填）* | 包含 mzML 文件的目录 |
| `--input` | `-i` | *（必填）* | CSV 文件（val 或 test） |
| `--model` | `-m` | `model.pt` | 训练好的模型检查点 |
| `--output` | `-o` | stdout | 输出 CSV 路径 |
| `--config` | `-c` | *（无）* | 配置 YAML 路径 |
| `--threshold` | | `0.5` | 模型概率阈值 |
| `--threshold-ratio` | | `0.05` | EIC 强度比例 |
| `--mz-tol-ppm` | | `10.0` | m/z 容差 |
| `--rt-window` | | `120.0` | RT 窗口（秒） |
| `--no-cuda` | | | 强制 CPU |

## 配置文件

创建 `config.yaml` 以覆盖默认值（完整注释示例见 `config.yaml`）：

```yaml
mz_bins: 200
rt_bins: 180
rt_patch_sec: 60.0
mz_patch_da: 2.0
min_intensity: 1000.0
hidden_dim: 16
dropout: 0.3
negative_ratio: 3
rt_jitter: 10.0
mz_jitter: 0.05
```

### 关键配置参数

| 参数 | 默认值 | 描述 |
|------|--------|------|
| `mz_bins` | `200` | 热力图中 m/z 的 bin 数量 |
| `rt_bins` | `180` | 热力图中 RT 的 bin 数量 |
| `rt_patch_sec` | `60.0` | RT 图谱的半高（秒） |
| `mz_patch_da` | `2.0` | m/z 图谱的半高（Da） |
| `min_intensity` | `1000.0` | 最小扫描强度阈值 |
| `hidden_dim` | `16` | 隐藏层维度 |
| `dropout` | `0.3` | Dropout 率 |
| `negative_ratio` | `3` | 每个正样本对应的负样本比例 |
| `rt_jitter` | `10.0` | RT 数据增强抖动量（秒） |
| `mz_jitter` | `0.05` | m/z 数据增强抖动量（Da） |

## 内置肽段库

9 个组蛋白肽段，41 个变体（基线 + 修饰形式）：

| 蛋白 | 肽段 | 变体数 | 关键修饰 |
|------|------|--------|----------|
| H3_3-8 | TKQTAR | 5 | un, me1, me2, me3, ac (K4) |
| H3_9-17 | KSTGGKAPR | 7 | unun, me1un, me2un, me3un, acun, acac, acme1 (K9K14) |
| H3_18-26 | KQLATKAAR | 4 | unun, acun, unac, acac (K18K23) |
| H3_27-40 | KSAPATGGVKKPHR | 9 | un, me1, me2, me3, ac, me1me1, me1me2, me2me, unme3 (K27K36K37) |
| H3.3_27-40 | KSAPSTGGVKKPHR | 2 | un, me1 (K27K36K37) |
| H3_54-63 | YQKSTELLIR | 2 | un, ac (K56) |
| H3_73-83 | EIAQDFKTDLR | 3 | un, me1, me2 (K79) |
| H4_4-17 | GKGGKGLGKGGAKR | 5 | un, 1ac, 2ac, 3ac, 4ac (K5K8K12K16) |
| H4_20-23 | KVLR | 4 | un, me, me2, me3 (K20) |

**修饰质量代码**（Skyline 括号表示法）：
- `+56` = Propionyl（样品制备标记，存在于所有 K 残基上 — 基线）
- `+42` = 乙酰化或三甲基化
- `+70` = Propionyl + 甲基化（单甲基化）
- `+28` = 二甲基化

每个变体存储：分子式、电荷、前体 m/z（从分子式自动计算）、相对基线的 RT 偏移、修饰类型代码。

## 模型检查

检查模型是否过拟合或死记硬背数据：

```bash
uv run python scripts/inspect_model.py model.pt
```

输出每层权重统计、特征重要性（heatmap vs context）、以及不同修饰类型的上下文敏感性。

## 依赖

| 包 | 版本 |
|-----|------|
| torch | >=2.0 |
| pymzml | >=2.6.1 |
| lxml | >=6.1 |
| numpy | >=2.0 |
| pandas | >=2.0 |
| pyyaml | >=6.0 |
| scikit-learn | >=1.5 |
| scipy | >=1.14 |
| matplotlib | >=3.8 |
| tqdm | >=4.66.5 |

需要 Python 3.11+。

## 许可证

私有项目 — 保留所有权利。
