# histone-peak-ai

PyTorch 2D peak picker for histone post-translational modification (PTM) LC-MS/MS data. Detects unmodified and modified peptide variants from MS1 scans, outputs peak start/end retention times for manual integration.

## Features

- **No annotation CSV needed for prediction** — built-in peptide library covers 9 histone peptides and 41 modification variants
- **Two-stage detection**: first finds the unmodified (propionyl-only) baseline peak by scanning the chromatogram, then uses a CNN model to confirm each modified variant
- **Peak boundary output**: extracts EIC (Extracted Ion Chromatogram) and determines peak start/end RT for each confirmed peak
- **Context-aware CNN**: modification type, m/z offset, and RT offset features guide the network
- **Strict train/val/test split**: CSV-based data partitioning; test set never touched during training

## Installation

```bash
uv sync
```

PyTorch acceleration is auto-selected: CUDA 12.8 on Linux, CPU on macOS/Windows. Edit `[tool.uv.sources]` in `pyproject.toml` to change.

## Data Preparation

### Step 1: Convert Raw Files to mzML

Use [ProteoWizard msconvert](https://proteowizard.sourceforge.io/) to convert `.raw` / `.d` / `.wiff` files to mzML:

```bash
msconvert *.raw --mzML --filter "peakPicking true 1-1" --filter "zeroSamples removeExtra" -o ./rawdata/
```

Key options:
- `--mzML` — output mzML format
- `--filter "peakPicking true 1-1"` — centroid MS1 only (MS2 not needed)
- `--filter "zeroSamples removeExtra"` — remove zero-intensity samples for smaller files

Place converted `.mzML` files in a directory, e.g. `rawdata/`.

### Step 2: Prepare Annotation CSV (training/evaluation only)

> **Prediction (`predict` subcommand) does NOT need a CSV.** This section is only for training and evaluation.

The annotation CSV is a **Skyline export**. In Skyline, use `File > Export > Report` and select a report that includes the columns below. Export as CSV.

**Required columns** (exact header names):

| Column | Description | Example |
|--------|-------------|---------|
| `File Path` | Path to the mzML file (full path or basename) | `Ref11075_HJ_QC0_01092025.mzML` |
| `File Name` | Source file name | `Ref11075_HJ_QC0_01092025.raw` |
| `Protein Name` | Protein identifier | `H3_3-8` |
| `Peptide Sequence` | Unmodified peptide sequence | `TKQTAR` |
| `Peptide Modified Sequence` | Skyline bracket notation | `TK[+56]QTAR` |
| `Peptide Note` | Variant label | `H3_3_8_K4_un` |
| `Precursor Charge` | Integer charge state | `2` |
| `Peptide Retention Time` | RT in **minutes** | `24.05` |
| `Molecule Formula` | Chemical formula (for m/z computation) | `C31H57N11O11` |
| `Isotope Label Type` | Must contain `light` rows | `light` |

**Optional column**:

| Column | Description | Example |
|--------|-------------|---------|
| `Replicate Name` | Replicate identifier | `QC0` |

**Filtering rules**:
- Only rows where `Isotope Label Type == "light"` are processed
- Rows are deduplicated by `(protein, peptide, peptide_note, charge, file_name)`
- Modification count filtered by config `min_mods` (default 1) and `max_mods` (default 3)

**Example CSV rows** (abbreviated):

```csv
File Path,File Name,Protein Name,Peptide Sequence,Peptide Modified Sequence,Peptide Note,Precursor Charge,Peptide Retention Time,Molecule Formula,Isotope Label Type
Ref11075_HJ_QC0_01092025.mzML,Ref11075_HJ_QC0_01092025.raw,H3_3-8,TKQTAR,TK[+56]QTAR,H3_3_8_K4_un,2,24.05,C31H57N11O11,light
Ref11075_HJ_QC0_01092025.mzML,Ref11075_HJ_QC0_01092025.raw,H3_3-8,TKQTAR,TK[+70]QTAR,H3_3_8_K4_me1,2,35.55,C32H59N11O11,light
```

### Step 3: Directory Structure

Organize your data as follows:

```
project_root/
├── rawdata/                    # All mzML files
│   ├── sample1.mzML
│   ├── sample2.mzML
│   └── ...
├── train.csv                   # Training annotation CSV
├── val.csv                     # Validation annotation CSV
├── test.csv                    # Test annotation CSV (never used in training)
├── config.yaml                 # Optional config
├── model.pt                    # Trained model (after training)
└── src/hmrt_ai/                # Source code
```

**mzML file resolution**: The training/evaluation code reads the `File Path` column from the CSV and looks for each mzML file in two locations:
1. The `--train-dir` / `--data-dir` directory (e.g. `data/train/`)
2. Falls back to `<data_dir>/../rawdata/` if not found

You can either symlink mzML files into split directories, or just keep everything in `rawdata/` and the code will find them.

## Quick Start

### Predict (most common usage)

Detect all histone peaks in an mzML file and output peak boundaries:

```bash
uv run histone-peak-ai predict \
    -i ./rawdata/sample.mzML \
    -m model.pt \
    -o predictions.csv
```

Or predict on all mzML files in a directory:

```bash
uv run histone-peak-ai predict \
    -i ./rawdata/ \
    -m model.pt \
    -o predictions.csv
```

### Train

Train a new model from annotated data:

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

If `--val-csv` is omitted, it is inferred by replacing `train` with `val` in the train CSV filename. If `--val-dir` is omitted, it defaults to `<train-dir>/../val/`.

### Evaluate (with ground-truth comparison)

Evaluate the model on a CSV split and compare predictions with annotations:

```bash
uv run histone-peak-ai evaluate-boundaries \
    --data-dir ./rawdata \
    -i ./test.csv \
    -m model.pt \
    -o boundaries.csv
```

This outputs peak boundaries and detection metrics (TP/FP/FN, precision, recall, F1).

## Output Format

The output CSV (`-o predictions.csv`) has the following columns:

| Column | Description | Example |
|--------|-------------|---------|
| `Protein` | Protein identifier | `H3_3-8` |
| `Peptide` | Unmodified peptide sequence | `TKQTAR` |
| `Modification` | Bracket notation | `TK[+56]QTAR` |
| `Peptide Note` | Variant label | `H3_3_8_K4_un` |
| `Replicate` | Replicate name (from mzML filename) | `Ref11075_HJ_QC0_01092025` |
| `Precursor m/z` | Computed precursor m/z | `380.7192` |
| `Charge` | Precursor charge | `2` |
| `Is Baseline` | `yes` or `no` | `yes` |
| `RT Start (s)` | Peak start retention time (seconds) | `1442.8` |
| `RT Apex (s)` | Peak apex retention time (seconds) | `1444.6` |
| `RT End (s)` | Peak end retention time (seconds) | `1447.2` |
| `Peak Width (s)` | RT End - RT Start | `4.4` |
| `Peak Intensity` | Apex intensity | `575389696` |
| `Peak Area` | Trapezoidal integration area | `1584640573` |
| `Model Score` | Model probability (0-1) | `1.0000` |
| `Annotated RT (s)` | Expected RT (0.0 in predict mode) | `0.0` |
| `RT Start (min)` | Peak start (minutes) | `24.047` |
| `RT Apex (min)` | Peak apex (minutes) | `24.077` |
| `RT End (min)` | Peak end (minutes) | `24.120` |

**Example output rows**:

```csv
Protein,Peptide,Modification,Peptide Note,Replicate,Precursor m/z,Charge,Is Baseline,RT Start (s),RT Apex (s),RT End (s),Peak Width (s),Peak Intensity,Peak Area,Model Score,Annotated RT (s),RT Start (min),RT Apex (min),RT End (min)
H3_3-8,TKQTAR,TK[+56]QTAR,H3_3_8_K4_un,Ref11075_HJ_QC0_01092025,380.7192,2,yes,1442.8,1444.6,1447.2,4.4,575389696,1584640573,1.0000,0.0,24.047,24.077,24.120
H3_3-8,TKQTAR,TK[+70]QTAR,H3_3_8_K4_me1,Ref11075_HJ_QC0_01092025,387.7271,2,no,2152.2,2156.1,2156.4,4.2,1078522,2187037,1.0000,0.0,35.870,35.935,35.940
```

In predict mode, `Annotated RT (s)` is always `0.0` (no ground truth available). In evaluate-boundaries mode, it contains the annotated RT from the CSV.

## CLI Reference

### `predict` — Detect peaks from mzML (no CSV needed)

| Parameter | Short | Default | Description |
|-----------|-------|---------|-------------|
| `--input` | `-i` | *(required)* | Input .mzML file or directory |
| `--model` | `-m` | `model.pt` | Trained model checkpoint |
| `--output` | `-o` | stdout | Output CSV path |
| `--config` | `-c` | *(none)* | Config YAML path |
| `--threshold` | | `0.5` | Model probability threshold |
| `--threshold-ratio` | | `0.05` | EIC intensity ratio for peak start/end (5%) |
| `--mz-tol-ppm` | | `10.0` | m/z tolerance for EIC extraction |
| `--rt-window` | | `120.0` | RT window for EIC extraction (seconds) |
| `--no-cuda` | | | Force CPU |

### `train` — Train a new model

| Parameter | Short | Default | Description |
|-----------|-------|---------|-------------|
| `--train-dir` | | *(required)* | Directory containing train mzML files |
| `--train-csv` | | *(required)* | Train CSV file |
| `--val-csv` | | *(auto)* | Validation CSV (inferred from train CSV name if omitted) |
| `--val-dir` | | *(auto)* | Val mzML directory (defaults to `<train-dir>/../val/`) |
| `--output` | `-o` | `model.pt` | Output model path |
| `--config` | `-c` | *(none)* | Config YAML path |
| `--epochs` | | `100` | Max training epochs |
| `--batch-size` | | `32` | Training batch size |
| `--lr` | | `1e-3` | Learning rate |
| `--patience` | | `15` | Early stopping patience |
| `--no-cuda` | | | Force CPU |

### `evaluate-boundaries` — Evaluate with ground truth

| Parameter | Short | Default | Description |
|-----------|-------|---------|-------------|
| `--data-dir` | | *(required)* | Directory containing mzML files |
| `--input` | `-i` | *(required)* | CSV file (val or test) |
| `--model` | `-m` | `model.pt` | Trained model checkpoint |
| `--output` | `-o` | stdout | Output CSV path |
| `--config` | `-c` | *(none)* | Config YAML path |
| `--threshold` | | `0.5` | Model probability threshold |
| `--threshold-ratio` | | `0.05` | EIC intensity ratio |
| `--mz-tol-ppm` | | `10.0` | m/z tolerance |
| `--rt-window` | | `120.0` | RT window (seconds) |
| `--no-cuda` | | | Force CPU |

## Configuration

Create `config.yaml` to override defaults (see `config.yaml` for a fully commented example):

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

### Key Config Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `mz_bins` | `200` | Number of m/z bins in heatmap |
| `rt_bins` | `180` | Number of RT bins in heatmap |
| `rt_patch_sec` | `60.0` | Half-width of RT patch (seconds) |
| `mz_patch_da` | `2.0` | Half-width of m/z patch (Da) |
| `min_intensity` | `1000.0` | Minimum scan intensity threshold |
| `hidden_dim` | `16` | Hidden layer dimension |
| `dropout` | `0.3` | Dropout rate |
| `negative_ratio` | `3` | Negative samples per positive |
| `rt_jitter` | `10.0` | RT augmentation jitter (seconds) |
| `mz_jitter` | `0.05` | m/z augmentation jitter (Da) |

## Built-in Peptide Library

9 histone peptides, 41 variants (baseline + modified forms):

| Protein | Peptide | Variants | Key modifications |
|---------|---------|----------|-------------------|
| H3_3-8 | TKQTAR | 5 | un, me1, me2, me3, ac (K4) |
| H3_9-17 | KSTGGKAPR | 7 | unun, me1un, me2un, me3un, acun, acac, acme1 (K9K14) |
| H3_18-26 | KQLATKAAR | 4 | unun, acun, unac, acac (K18K23) |
| H3_27-40 | KSAPATGGVKKPHR | 9 | un, me1, me2, me3, ac, me1me1, me1me2, me2me, unme3 (K27K36K37) |
| H3.3_27-40 | KSAPSTGGVKKPHR | 2 | un, me1 (K27K36K37) |
| H3_54-63 | YQKSTELLIR | 2 | un, ac (K56) |
| H3_73-83 | EIAQDFKTDLR | 3 | un, me1, me2 (K79) |
| H4_4-17 | GKGGKGLGKGGAKR | 5 | un, 1ac, 2ac, 3ac, 4ac (K5K8K12K16) |
| H4_20-23 | KVLR | 4 | un, me, me2, me3 (K20) |

**Modification mass codes** (Skyline bracket notation):
- `+56` = Propionyl (sample-prep label, present on all K residues — baseline)
- `+42` = Acetyl or Trimethyl
- `+70` = Propionyl + Methyl (monomethyl)
- `+28` = Dimethyl

Each variant stores: molecular formula, charge, precursor m/z (computed from formula), RT offset from baseline, and modification type code.

## Model Inspection

Check if the model is overfitting or memorizing data:

```bash
uv run python scripts/inspect_model.py model.pt
```

This reports weight statistics per layer, feature importance (heatmap vs context), and context sensitivity across modification types.

## Dependencies

| Package | Version |
|---------|---------|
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

Python 3.11+ required.

## License

Private project — all rights reserved.
