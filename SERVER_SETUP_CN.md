# 服务器部署与训练指南

## 前置条件

- uv: https://docs.astral.sh/uv/getting-started/installation/
- 支持 CUDA 12.8 的 GPU（可选，支持 CPU 回退）
- 约 500 MB 磁盘空间用于模型检查点 + 训练数据

## 步骤 1：传输项目

将 `histone_peak_ai/` 目录（排除 `model.pt`）复制到服务器：

```bash
# 从本地机器
cd histone_peak_ai
scp -r src/ user@server:~/histone_peak_ai/
scp pyproject.toml config.yaml user@server:~/histone_peak_ai/
```

## 步骤 2：在服务器上安装依赖

在服务器上安装 uv（如尚未安装）：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.shims/env  # 或重启终端
```

### 同步环境

```bash
cd ~/histone_peak_ai
uv sync
```

在 Linux 上，`pyproject.toml` 会自动解析到 CUDA 12.8 的 PyTorch 索引。
在 macOS/Windows 上，会自动回退到 CPU 版本。

验证 GPU 是否可用：

```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

预期输出：`CUDA: True`

如需 GPU 支持，请安装 CUDA 版本的 PyTorch：

```bash
pip install torch>=2.0 --index-url https://download.pytorch.org/whl/cu121
```

## 步骤 3：准备数据

将数据放在服务器目录中：

```bash
# 将所有 .mzML 文件放入单个目录
mkdir -p ~/histone_peak_ai/data/
# 上传 .mzML 文件
# 上传 Skyline 标注 CSV
ls ~/histone_peak_ai/data/
# 预期结果: file1.mzML, file2.mzML, ..., MS1_modifications.csv
```

## 步骤 4：查看/修改配置

如有需要，请编辑 `config.yaml`。推荐用于 GPU 训练的设置：

```yaml
# 推荐用于良好性能（根据数据量大小约需 1-4 小时）
hidden_dim: 64
dropout: 0.2
negative_ratio: 3
rt_jitter: 10.0
mz_jitter: 0.05
```

默认 `hidden_dim: 64` 生成的模型约包含 ~416K 参数（检查点约 ~1.5 MB），适用于组蛋白 PTM 峰检测。

## 步骤 5：训练

```bash
cd ~/histone_peak_ai

# GPU 训练（默认，如果可用则使用 CUDA）
histone-peak-ai train \
    -d ./data/ \
    -i ./data/MS1_modifications.csv \
    -o model.pt \
    --epochs 50 \
    --patience 10

# CPU 训练（如果没有 GPU，添加 --no-cuda）
histone-peak-ai train \
    -d ./data/ \
    -i ./data/MS1_modifications.csv \
    -o model.pt \
    --epochs 50 \
    --patience 10 \
    --no-cuda
```

### 训练选项

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `-d, --dir` | *（必需）* | 包含 `.mzML` 文件的目录 |
| `-i, --input` | *（必需）* | Skyline 标注 CSV |
| `-o, --output` | `model.pt` | 输出检查点路径 |
| `-c, --config` | `hmrt_ai_config.yaml` | 配置 YAML 路径 |
| `--epochs` | `50` | 最大训练轮数 |
| `--batch-size` | `32` | 批次大小 |
| `--lr` | `1e-3` | 学习率 |
| `--val-split` | `0.2` | 验证集分割比例 |
| `--patience` | `10` | 早停耐心值 |
| `--no-cuda` | False | 强制使用 CPU 训练 |

### 预期训练输出

```
XX files, XXX annotations
  Precursor groups: XX
  Baseline: XXX, Modified: XXX
Dataset: XXXX samples
  Baseline: XXXX, Modified: XXXX
Train: XXXX, Val: XXXX
Train labels: XXX positive, XXX negative
Using device: cuda

Starting training...
Epoch 1/50 [Train]: ...
  Epoch 1: loss=... | val=... acc=... f1=... rt_mae=...s
    -> Saved best model (val_loss=...)
...
  Epoch 15: loss=... | val=... acc=... f1=... rt_mae=...s
Early stopping at epoch 15 (patience=10)

Training complete in XXXs. Best val_loss: ...
```

### 监控训练进度

- **val_loss**：应下降并趋于稳定（通常为 0.15-0.35）
- **f1**：应上升（典型范围 0.85-0.98）
- **rt_mae**：RT 预测误差（秒），典型范围 1.0-5.0s
- 如果 val_loss 在 10 轮后仍未下降，尝试增加 `--patience`

## 步骤 6：验证模型

训练完成后，验证检查点：

```python
python -c "
import torch
cp = torch.load('model.pt', map_location='cpu', weights_only=False)
sd = cp['model_state_dict']
n_params = sum(p.numel() for p in sd.values())
print(f'Model type: PeakMultiOutput')
print(f'Parameters: {n_params:,}')
print(f'Epoch: {cp.get(\"epoch\")}')
print(f'Val loss: {cp.get(\"val_loss\"):.4f}')
import os
print(f'File size: {os.path.getsize(\"model.pt\"):,} bytes')
"
```

预期值：
- `Parameters`：~416K（`hidden_dim=64` 时）
- `File size`：~1.5 MB
- `Epoch`：保存最佳模型时的训练轮数
- `Val loss`：通常为 0.15-0.35

## 步骤 7：运行预测

```bash
# 单文件预测，输出到 CSV
histone-peak-ai predict \
    -i ./data/sample.mzML \
    -m model.pt \
    -c ./data/MS1_modifications.csv \
    -o predictions.csv \
    --threshold 0.4

# 使用 JSON 格式输出进行预测
histone-peak-ai predict \
    -i ./data/sample.mzML \
    -m model.pt \
    -c ./data/MS1_modifications.csv \
    -o predictions.json \
    --format json

# 使用 TSV 格式输出进行预测
histone-peak-ai predict \
    -i ./data/sample.mzML \
    -m model.pt \
    -c ./data/MS1_modifications.csv \
    -o predictions.tsv \
    --format tsv

# 预览预测结果但不保存
histone-peak-ai predict \
    -i ./data/sample.mzML \
    -m model.pt \
    -c ./data/MS1_modifications.csv
```

### 预测选项

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `-i, --input` | *（必需）* | 输入 `.mzML` 文件 |
| `-m, --model` | *（必需）* | 已训练的模型检查点 |
| `-c, --csv` | `MS1_modifications.csv` | Skyline 标注 CSV |
| `-o, --output` | stdout | 输出文件路径 |
| `--format` | `csv` | 输出格式：csv、json、tsv |
| `--threshold` | `0.4` | 峰概率阈值 |

### 输出 CSV 格式

```
Peptide,Modification,Precursor m/z,Charge,RT_window_start(s),RT_window_end(s),Score,Peak_m/z,Peak_RT(s)
TKQTAR,Propionyl;Acetyl,XXX.XXXX,2,XXX.X,XXX.X,0.XXXX,XXX.XXXX,XXX.X
```

## 故障排除

### 显存不足（CUDA）

减小批次大小：

```bash
histone-peak-ai train -d ./data/ -i annotations.csv --batch-size 16
```

### pymzml 产生过多警告

这是正常现象 — pymzml 会发出弃用警告。训练仍会正常工作。

### 立即触发早停

如果训练在 1-2 轮后停止：
- 检查标注是否与 mzML 文件匹配（相同的肽段，相似的 RT）
- 验证 `--val-split` 是否过大
- 尝试减小 `--patience`

### F1 分数较低（< 0.80）

- 增加 `--epochs`（可能需要更多数据来学习模式）
- 增加 `--patience`（模型可能需要更多时间收敛）
- 检查标注是否同时包含基线和修饰变体
- 增加 `negative_ratio` 以获得更多训练多样性

### 训练速度慢

- 使用 `--batch-size 64`（如果 GPU 有内存）
- 确保 CUDA 正常工作（`--no-cuda` 会非常慢）
- `hidden_dim=64` 配合 50 轮在现代 GPU 上通常需要 1-4 小时

### 预测未找到任何峰

- 降低 `--threshold`（尝试 `0.3`）
- 检查 CSV 标注是否与 mzML 文件匹配
- 验证模型是否使用相似数据训练的
