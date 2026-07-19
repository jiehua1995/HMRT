# Server Setup and Training Guide

## Prerequisites

- uv: https://docs.astral.sh/uv/getting-started/installation/
- CUDA-capable GPU with driver supporting CUDA 12.8 (optional, CPU fallback available)
- ~500 MB disk for model checkpoint + training data

## Step 1: Transfer Project

Copy the `histone_peak_ai/` directory (excluding `model.pt`) to the server:

```bash
# From local machine
cd histone_peak_ai
scp -r src/ user@server:~/histone_peak_ai/
scp pyproject.toml config.yaml user@server:~/histone_peak_ai/
```

## Step 2: Install Dependencies on Server

Install uv on the server if not already installed (Linux/macOS):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.shims/env  # or restart terminal
```

### Sync environment

```bash
cd ~/histone_peak_ai
uv sync
```

On Linux, `pyproject.toml` automatically resolves to the CUDA 12.8 PyTorch index.
On macOS/Windows, it falls back to CPU builds.

Verify GPU availability:

```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

Expected output: `CUDA: True`

```bash
cd ~/histone_peak_ai
pip install -e .
```

For GPU support, install the CUDA version of PyTorch:

```bash
pip install torch>=2.0 --index-url https://download.pytorch.org/whl/cu121
```

## Step 3: Prepare Data

Place your data in the server directory:

```bash
# Put all .mzML files in a single directory
mkdir -p ~/histone_peak_ai/data/
# Upload .mzML files
# Upload Skyline annotations CSV
ls ~/histone_peak_ai/data/
# Expected: file1.mzML, file2.mzML, ..., MS1_modifications.csv
```

## Step 4: Review/Modify Config

Edit `config.yaml` if needed. Recommended settings for GPU training:

```yaml
# Recommended for good performance (takes ~1-4 hours depending on data size)
hidden_dim: 64
dropout: 0.2
negative_ratio: 3
rt_jitter: 10.0
mz_jitter: 0.05
```

Default `hidden_dim: 64` produces a model with ~416K parameters (~1.5 MB checkpoint), suitable for histone PTM peak detection.

## Step 5: Train

```bash
cd ~/histone_peak_ai

# GPU training (default, uses CUDA if available)
histone-peak-ai train \
    -d ./data/ \
    -i ./data/MS1_modifications.csv \
    -o model.pt \
    --epochs 50 \
    --patience 10

# CPU training (add --no-cuda if no GPU)
histone-peak-ai train \
    -d ./data/ \
    -i ./data/MS1_modifications.csv \
    -o model.pt \
    --epochs 50 \
    --patience 10 \
    --no-cuda
```

### Training Options

| Option | Default | Description |
|--------|---------|-------------|
| `-d, --dir` | *(required)* | Directory with `.mzML` files |
| `-i, --input` | *(required)* | Skyline annotations CSV |
| `-o, --output` | `model.pt` | Output checkpoint path |
| `-c, --config` | `hmrt_ai_config.yaml` | Config YAML path |
| `--epochs` | `50` | Max training epochs |
| `--batch-size` | `32` | Batch size |
| `--lr` | `1e-3` | Learning rate |
| `--val-split` | `0.2` | Validation split ratio |
| `--patience` | `10` | Early stopping patience |
| `--no-cuda` | False | Force CPU training |

### Expected Training Output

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

### Monitoring Training

- **val_loss**: Should decrease and stabilize (typically 0.15-0.35)
- **f1**: Should increase (typical range 0.85-0.98)
- **rt_mae**: RT prediction error in seconds (typical range 1.0-5.0s)
- If val_loss doesn't decrease after 10 epochs, try increasing `--patience`

## Step 6: Validate Model

After training, verify the checkpoint:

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

Expected values:
- `Parameters`: ~416K (for `hidden_dim=64`)
- `File size`: ~1.5 MB
- `Epoch`: training epoch where best model was saved
- `Val loss`: typically 0.15-0.35

## Step 7: Run Prediction

```bash
# Single file prediction, output to CSV
histone-peak-ai predict \
    -i ./data/sample.mzML \
    -m model.pt \
    -c ./data/MS1_modifications.csv \
    -o predictions.csv \
    --threshold 0.4

# Predict with JSON output
histone-peak-ai predict \
    -i ./data/sample.mzML \
    -m model.pt \
    -c ./data/MS1_modifications.csv \
    -o predictions.json \
    --format json

# Predict with TSV output
histone-peak-ai predict \
    -i ./data/sample.mzML \
    -m model.pt \
    -c ./data/MS1_modifications.csv \
    -o predictions.tsv \
    --format tsv

# Preview predictions without saving
histone-peak-ai predict \
    -i ./data/sample.mzML \
    -m model.pt \
    -c ./data/MS1_modifications.csv
```

### Prediction Options

| Option | Default | Description |
|--------|---------|-------------|
| `-i, --input` | *(required)* | Input `.mzML` file |
| `-m, --model` | *(required)* | Trained model checkpoint |
| `-c, --csv` | `MS1_modifications.csv` | Skyline annotations CSV |
| `-o, --output` | stdout | Output file path |
| `--format` | `csv` | Output format: csv, json, tsv |
| `--threshold` | `0.4` | Peak probability threshold |

### Output CSV Format

```
Peptide,Modification,Precursor m/z,Charge,RT_window_start(s),RT_window_end(s),Score,Peak_m/z,Peak_RT(s)
TKQTAR,Propionyl;Acetyl,XXX.XXXX,2,XXX.X,XXX.X,0.XXXX,XXX.XXXX,XXX.X
```

## Troubleshooting

### Out of Memory (CUDA)

Reduce batch size:

```bash
histone-peak-ai train -d ./data/ -i annotations.csv --batch-size 16
```

### Too Many Warnings from pymzml

This is normal — pymzml emits deprecation warnings. Training will still work.

### Early Stopping Triggered Immediately

If training stops after 1-2 epochs:
- Check that annotations match the mzML files (same peptides, similar RT)
- Verify `--val-split` is not too large
- Try reducing `--patience`

### Low F1 Score (< 0.80)

- Increase `--epochs` (may need more data to learn patterns)
- Increase `--patience` (model may need more time to converge)
- Check that annotations include both baseline and modified variants
- Increase `negative_ratio` for more training diversity

### Slow Training

- Use `--batch-size 64` (if GPU has memory)
- Ensure CUDA is working (`--no-cuda` will be very slow)
- `hidden_dim=64` with 50 epochs typically takes 1-4 hours on a modern GPU

### Prediction Finds No Peaks

- Lower `--threshold` (try `0.3`)
- Check that the CSV annotations match the mzML file
- Verify the model was trained with similar data
