# Technical Architecture — histone-peak-ai

## Overview

`histone_peak_ai` is a PyTorch-based 2D peak picker for histone post-translational modification (PTM) LC-MS/MS data. It detects peptide variants (unmodified baselines + modified forms like acetylation, methylation) from MS1 scans and outputs peak start/end retention times.

## Two-Stage Detection

### Stage 1: Baseline Discovery (no model needed)

For each peptide group in the built-in library:

1. Compute the baseline (propionyl-only [+56]) precursor m/z from the molecular formula
2. Extract the EIC (Extracted Ion Chromatogram) across the full RT range
3. Find the apex (maximum intensity point) with smoothing and SNR filtering
4. The apex RT becomes the reference point for all variants of this peptide

### Stage 2: Variant Confirmation (model-based)

For each modified variant in the library:

1. Estimate variant RT = baseline_RT + library_RT_offset
2. Build a 2D heatmap centered on (variant_RT, variant_m/z)
3. Compute context features: [mz_offset, rt_offset, mod_type_code, is_baseline]
4. Run the CNN model → sigmoid → probability score
5. If probability ≥ threshold (0.5): peak confirmed

### Stage 3: Boundary Extraction (EIC-based)

For each model-confirmed peak:

1. Extract EIC around the predicted RT center (±120s window)
2. Find apex (highest intensity scan)
3. Walk left from apex until intensity drops below 5% of apex (or starts rising again)
4. Walk right from apex until same condition
5. Clamp to minimum 3s / maximum 120s width
6. Compute peak area via trapezoidal integration

## Module Reference

### model.py — Neural Network

**`PeakMultiOutput`** (26,530 params)

```
Input:  heatmap  (batch, 1, 180, 200) — RT x m/z intensity patch
        context  (batch, 4) — [mz_offset_norm, rt_offset_norm, mod_type_code, is_baseline]

Output: binary_logit  (batch,) — peak exists? (raw logit)
        rt_offset     (batch,) — RT offset prediction in bins
```

Architecture:
```
Shared 2D CNN Encoder:
  Conv2d(1, 16, 3, pad=1) → BN → ReLU
  Conv2d(16, 32, 3, pad=1) → BN → ReLU → MaxPool(2) → Dropout2d(0.3)
  Conv2d(32, 32, 3, pad=1) → BN → ReLU → MaxPool(2) → Dropout2d(0.3)
  Conv2d(32, 32, 3, pad=1) → BN → ReLU → MaxPool(2) → Dropout2d(0.3)
  AdaptiveAvgPool2d(1) → (batch, 32)

Context Encoder:
  Linear(4, 16) → ReLU → Dropout(0.3) → Linear(16, 16) → ReLU

Fusion:
  Concat(CNN[32], Context[16]) → Linear(48, 32) → ReLU → Dropout(0.3)

Binary Head:
  Linear(32, 16) → ReLU → Dropout(0.3) → Linear(16, 1)

RT Regression Head:
  Linear(32, 16) → ReLU → Dropout(0.3) → Linear(16, 1)
```

Training: `BCEWithLogitsLoss(pos_weight)` + `0.5 * HuberLoss(delta=1.0)`, AdamW (lr=1e-3, wd=1e-4), CosineAnnealingLR. Early stopping on val loss (patience=15). Best model at epoch 61.

### peptide_library.py — Built-in Peptide Library

Hardcoded library of 9 histone peptides and 41 variants. Each `PeptideVariant` stores:
- Protein, peptide sequence, modification string, peptide note
- Molecular formula, charge
- Precursor m/z (auto-computed from formula)
- `is_baseline` flag (true for propionyl-only [+56])
- `rt_offset_min` (median RT offset from baseline, computed from training data)
- `mod_type_code` (0=baseline, 1=[+42], 2=[+70], 3=[+28], 4=mixed)

`build_library()` returns `List[PeptideGroup]`, each group having a baseline and all variants.

### predict_mzml.py — Prediction Pipeline

`predict_mzml(model, scans, config)`:
1. Load peptide library
2. For each peptide group: find baseline RT via EIC scan (`_find_baseline_rt()`)
3. For each variant: build heatmap (`_make_heatmap()`), compute context, run model
4. For confirmed peaks: extract EIC boundaries (`extract_eic()` + `detect_peak_boundaries()`)
5. Return `List[PeakBoundary]`

No CSV annotation file needed. The mzML file is the only input.

### peak_boundary.py — EIC Boundary Detection

- `extract_eic(scans, target_mz, mz_tol_ppm, rt_center, rt_window)` — Extract (rt_array, intensity_array) for a target m/z
- `detect_peak_boundaries(rt_arr, int_arr, apex_hint, threshold_ratio)` — Find peak start/end from EIC. Walks left/right from apex until intensity drops below threshold_ratio (default 5%) or starts rising. Returns (rt_start, rt_end, rt_apex, apex_intensity, peak_area).

### dataset.py — Training Dataset

**`AnchorBasedDataset`** generates (heatmap, label, context, rt_offset_target) tuples.

Per annotation:
1. **1 positive** — centered on annotation point
2. **N negatives** (default 3) — random RT with randomized context (prevents shortcut learning)
3. **2 RT jitter** — ±10s around annotation
4. **2 m/z jitter** — ±0.05 Da around annotation

Heatmap: ±60s RT × ±2.0 Da m/z window, binned to 180×200, log1p normalized.

Context: `[mz_offset/50, rt_offset/3600, mod_type_code/4, is_baseline]`

### train.py — Training Pipeline

Strict CSV-based data split:
- Train CSV → `train/` mzML files (12 files, 3,914 samples)
- Val CSV → `val/` mzML files (6 files, 2,493 samples)
- Test CSV → never loaded during training

Multiprocessing mzML loading (8 workers), 16 DataLoader workers. Saves best checkpoint + top-3 checkpoints.

### evaluate_boundaries.py — Evaluation Pipeline

Runs model on CSV-referenced mzML files (same as train/val split logic), then extracts peak boundaries. Reports TP/FP/FN/precision/recall/F1 per file and overall.

### csv_reader.py — Annotation Parsing

Parses Skyline CSV exports. Key data structures:
- `AnnotatedPrecursor` — one annotation row (protein, peptide, modification, m/z, RT, charge, offsets)
- `PrecursorGroup` — groups annotations by (file, peptide), identifies baseline

### mzml_reader.py — mzML Loading

Dual-strategy reader:
1. pymzML (fast, standard)
2. lxml iterparse (fallback for large/malformed files)

Filters MS1 scans only, applies min_intensity threshold.

### cli.py — Command-Line Interface

Three subcommands:
- `predict` — mzML only → peak boundaries CSV (uses built-in peptide library)
- `train` — train CSV + val CSV + mzML dir → model.pt
- `evaluate-boundaries` — CSV + mzML dir → boundaries CSV + metrics

## Data Flow

### Prediction Flow (no CSV needed)

```
mzML file ──→ read_ms1_scans() ──→ MS1Scan[]
                                        │
                   peptide_library.build_library()
                                        │
              For each peptide group:
                ├─ _find_baseline_rt()  → baseline_RT
                │
              For each variant:
                ├─ _make_heatmap(rt=baseline_RT + offset, mz=variant_mz)
                ├─ model.forward(heatmap, context) → probability
                ├─ if prob >= threshold:
                │     ├─ extract_eic() → (rt_arr, int_arr)
                │     ├─ detect_peak_boundaries() → (start, end, apex)
                │     └─ PeakBoundary
                │
              write_boundaries_csv()
```

### Training Flow

```
MS1_modifications_train.csv ──→ read_annotations() ──→ AnnotatedPrecursor[]
MS1_modifications_val.csv   ──→ read_annotations() ──→ AnnotatedPrecursor[]
                                                                  │
train/ mzML files ──→ read_ms1_scans() ──→ MS1Scan[][]
val/   mzML files ──→ read_ms1_scans() ──→ MS1Scan[][]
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
                                              model.pt (best epoch)
```

## Architecture Decisions

### Why two-stage (baseline discovery + model confirmation)?

The unmodified (propionyl-only) baseline peak is the most intense variant and present in every sample. By scanning the full chromatogram for the baseline m/z first, we get a robust RT anchor without needing annotation CSVs. The model then confirms whether each modified variant actually exists at the expected offset location.

### Why a built-in peptide library?

Histone PTM analysis targets a fixed set of known peptides and modifications. Hardcoding the library (formulas, charges, RT offsets) eliminates the need for user-provided annotation files at prediction time, making the tool usable as a one-command pipeline.

### Why 2D CNN on heatmap?

MS1 data is naturally 2D (RT x m/z). A CNN preserves spatial structure — nearby peaks interact, and the network can learn to distinguish true peaks from noise based on local context. This is more powerful than extracting a single point value.

### Why randomized negative context?

Negative samples use random context features to prevent the model from learning to classify negatives simply by recognizing baseline context (is_baseline=1.0 with zero offsets).

### Why EIC-based boundary detection?

The model confirms peak existence but doesn't directly output boundaries. Extracting the EIC and walking down from the apex to the 5% intensity threshold is a robust, interpretable method that matches how analysts manually define peak boundaries.

## Model Details

- **Parameters**: 26,530
- **Checkpoint size**: ~199 KB
- **Training**: 72 epochs (early stopped at patience=15), best at epoch 61
- **Hardware**: NVIDIA RTX 3070, CUDA 12.8
- **Training time**: ~30 min
- **Inference time**: ~3s per mzML file (after loading)
