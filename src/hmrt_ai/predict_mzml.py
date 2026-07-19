"""Prediction pipeline: mzML only -> detect all histone peaks -> output boundaries.

No CSV annotation file needed. The built-in peptide library provides all
peptide variants (m/z, RT offsets, modification types). The pipeline:

  1. Read mzML scans
  2. For each peptide group, search for the baseline (unmodified) peak
     by scanning the EIC across the full RT range for the baseline m/z
  3. Once baseline RT is found, use the model to confirm each variant
     by generating heatmaps at baseline_RT + rt_offset and scoring them
  4. For each model-confirmed peak, extract EIC boundaries (start/end)

Usage:
  histone-peak-ai predict \\
    -i sample.mzML \\
    -m model.pt \\
    -o predictions.csv
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from hmrt_ai.config import load_config
from hmrt_ai.model import PeakMultiOutput, count_parameters
from hmrt_ai.mzml_reader import read_ms1_scans, MS1Scan, extract_rt_window
from hmrt_ai.peak_boundary import (
    extract_eic,
    detect_peak_boundaries,
    PeakBoundary,
    write_boundaries_csv,
    print_boundaries_table,
)
from hmrt_ai.peptide_library import PeptideGroup, PeptideVariant, build_library
from hmrt_ai.dataset import AnchorBasedDataset


def _find_baseline_rt(
    scans: List[MS1Scan],
    target_mz: float,
    mz_tol_ppm: float = 10.0,
    min_peak_intensity: float = 5e4,
    min_snr: float = 3.0,
) -> Optional[Tuple[float, float]]:
    """Find the baseline peak retention time by scanning the full chromatogram.

    Extracts the extracted-ion chromatogram (EIC) for the given target m/z
    across all MS1 scans, smooths it, and identifies the most intense peak
    apex that satisfies the minimum intensity and signal-to-noise thresholds.

    Args:
        scans: List of MS1 scan objects, each containing retention time, m/z
            array, and intensity array.
        target_mz: Target precursor m/z to extract the EIC for.
        mz_tol_ppm: Mass tolerance in parts-per-million for m/z matching.
            Defaults to 10.0.
        min_peak_intensity: Minimum (smoothed) peak intensity required to
            accept a peak. Defaults to 5e4.
        min_snr: Minimum signal-to-noise ratio required to accept a peak.
            Defaults to 3.0.

    Returns:
        A tuple ``(rt_apex, apex_intensity)`` where ``rt_apex`` is the
        retention time (in seconds) of the most intense peak apex and
        ``apex_intensity`` is the raw intensity at that apex. Returns
        ``None`` if no qualifying peak is found.
    """
    delta_mz = target_mz * (mz_tol_ppm / 1e6)
    mz_low = target_mz - delta_mz
    mz_high = target_mz + delta_mz

    rts = []
    ints = []
    for scan in scans:
        mask = (scan.mz_array >= mz_low) & (scan.mz_array <= mz_high)
        if np.any(mask):
            rts.append(scan.retention_time_sec)
            ints.append(float(np.max(scan.intensity_array[mask])))
        else:
            rts.append(scan.retention_time_sec)
            ints.append(0.0)

    if not rts:
        return None

    rt_arr = np.array(rts)
    int_arr = np.array(ints)

    # Smooth with a moving average (5-point)
    if len(int_arr) > 5:
        kernel = np.ones(5) / 5.0
        int_smooth = np.convolve(int_arr, kernel, mode='same')
    else:
        int_smooth = int_arr

    # Find all local maxima above threshold
    max_int = np.max(int_smooth)
    if max_int < min_peak_intensity:
        return None

    # Noise estimate (median of non-zero values)
    nonzero = int_arr[int_arr > 0]
    if len(nonzero) == 0:
        return None
    noise = np.median(nonzero)
    if noise == 0:
        noise = 1.0

    if max_int / noise < min_snr:
        return None

    # Find the apex
    apex_idx = np.argmax(int_smooth)
    rt_apex = float(rt_arr[apex_idx])
    apex_intensity = float(int_arr[apex_idx])

    return (rt_apex, apex_intensity)


def _make_heatmap(
    scans: List[MS1Scan],
    rt_center: float,
    mz_center: float,
    rt_patch_sec: float = 60.0,
    mz_patch_da: float = 2.0,
    num_rt_bins: int = 180,
    num_mz_bins: int = 200,
) -> np.ndarray:
    """Build a 2D heatmap (RT x m/z) centered on (rt_center, mz_center).

    Extracts an RT/mz window from the provided scans, bins the ion
    intensities into a 2D grid, normalizes intensities to [0, 1], and applies
    a log1p transform for dynamic range compression.

    Args:
        scans: List of MS1 scan objects to build the heatmap from.
        rt_center: Retention time (in seconds) of the patch center.
        mz_center: m/z value of the patch center.
        rt_patch_sec: Half-width of the retention-time window in seconds.
            Defaults to 60.0.
        mz_patch_da: Half-width of the m/z window in Daltons. Defaults to 2.0.
        num_rt_bins: Number of bins along the retention-time axis. Defaults
            to 180.
        num_mz_bins: Number of bins along the m/z axis. Defaults to 200.

    Returns:
        A 2D ``np.ndarray`` of shape ``(num_rt_bins, num_mz_bins)`` with
        log1p-normalized intensity values in the range [0, 1]. Returns an
        all-zeros array if no ions fall within the window.
    """
    rt_lo = rt_center - rt_patch_sec
    rt_hi = rt_center + rt_patch_sec
    mz_lo = mz_center - mz_patch_da
    mz_hi = mz_center + mz_patch_da

    rt_tol = (rt_patch_sec * 2) / num_rt_bins
    mz_tol = (mz_patch_da * 2) / num_mz_bins

    window = extract_rt_window(scans, rt_center, rt_patch_sec)

    all_rt, all_mz, all_int = [], [], []
    for s in window:
        if len(s.mz_array) == 0:
            continue
        n = len(s.mz_array)
        all_rt.append(np.full(n, s.retention_time_sec, dtype=np.float32))
        all_mz.append(s.mz_array)
        all_int.append(s.intensity_array)

    h = np.zeros((num_rt_bins, num_mz_bins), dtype=np.float32)
    if all_rt:
        all_rt = np.concatenate(all_rt)
        all_mz = np.concatenate(all_mz)
        all_int = np.concatenate(all_int)

        mz_mask = (all_mz >= mz_lo) & (all_mz <= mz_hi)
        rt_mask = (all_rt >= rt_lo) & (all_rt <= rt_hi)
        combined = mz_mask & rt_mask

        if combined.any():
            r = all_rt[combined]
            m = all_mz[combined]
            i = all_int[combined]
            rb = np.clip(((r - rt_lo) / rt_tol).astype(np.int32), 0, num_rt_bins - 1)
            mb = np.clip(((m - mz_lo) / mz_tol).astype(np.int32), 0, num_mz_bins - 1)
            np.maximum.at(h, (rb, mb), np.minimum(i / 1e9, 1.0))
            h = np.log1p(h * 1000) / np.log1p(1000)

    return h


@torch.no_grad()
def predict_mzml(
    model: PeakMultiOutput,
    scans: List[MS1Scan],
    config: dict,
    threshold: float = 0.5,
    mz_tol_ppm: float = 10.0,
    threshold_ratio: float = 0.05,
    rt_window: float = 120.0,
) -> Tuple[List[PeakBoundary], List[Tuple[str, str]]]:
    """Detect all histone peaks in an mzML file using the trained model.

    For each peptide group in the built-in library, this function locates
    the baseline (unmodified) peak by scanning the EIC across the full RT
    range, then scores every variant by building a heatmap at
    ``baseline_RT + rt_offset`` and running it through the model. Peaks
    whose model probability exceeds the threshold are confirmed, and their
    EIC boundaries (start/end) are extracted.

    Args:
        model: Trained ``PeakMultiOutput`` model used to score candidate
            peaks.
        scans: List of MS1 scan objects parsed from the mzML file.
        config: Configuration dictionary with keys such as ``rt_patch_sec``,
            ``mz_patch_da``, ``rt_bins``, ``mz_bins``, and ``max_rt_sec``.
        threshold: Minimum model probability for a peak to be accepted.
            Defaults to 0.5.
        mz_tol_ppm: Mass tolerance in parts-per-million for EIC extraction
            and baseline search. Defaults to 10.0.
        threshold_ratio: Fraction of the apex intensity used to define peak
            boundaries during EIC edge detection. Defaults to 0.05.
        rt_window: Half-width of the RT window (in seconds) used when
            extracting the EIC for boundary detection. Defaults to 120.0.

    Returns:
        A list of ``PeakBoundary`` objects, one per model-confirmed peak,
        containing peptide identity, modification, m/z, charge, RT apex,
        start/end boundaries, peak width, intensity, area, and model score.
    """
    device = next(model.parameters()).device
    library = build_library()

    rt_patch_sec = config.get("rt_patch_sec", 60.0)
    mz_patch_da = config.get("mz_patch_da", 2.0)
    num_rt_bins = config.get("rt_bins", 180)
    num_mz_bins = config.get("mz_bins", 200)
    max_rt_sec = config.get("max_rt_sec", 3600.0)

    # mz_offset normalization (must match training)
    mz_offset_norm_div = 50.0
    rt_offset_norm_div = 3600.0

    results: List[PeakBoundary] = []
    skipped: List[Tuple[str, str, str]] = []  # (peptide_note, reason)

    for group in tqdm(library, desc="  Scoring peptides", unit="pep", ncols=80, leave=False):
        if group.baseline is None:
            skipped.append((group.protein, "no baseline variant"))
            continue

        baseline = group.baseline

        # Step 1: Find baseline peak RT
        found = _find_baseline_rt(scans, baseline.precursor_mz, mz_tol_ppm)
        if found is None:
            skipped.append((baseline.peptide_note, "baseline peak not found"))
            continue
        baseline_rt_sec, baseline_intensity = found
        baseline_rt_min = baseline_rt_sec / 60.0

        replicate = ""
        mz_offset_base = 0.0
        rt_offset_base_sec = 0.0

        # Step 2: Score each variant (including baseline itself)
        for variant in group.variants:
            rt_offset_sec = variant.rt_offset_min * 60.0
            rt_center = baseline_rt_sec + rt_offset_sec

            if rt_center < 0 or rt_center > max_rt_sec:
                skipped.append((variant.peptide_note, "RT out of range"))
                continue

            # Build heatmap
            heatmap = _make_heatmap(
                scans, rt_center, variant.precursor_mz,
                rt_patch_sec, mz_patch_da, num_rt_bins, num_mz_bins,
            )

            # Context features (must match training normalization)
            mz_offset = variant.precursor_mz - baseline.precursor_mz
            ctx = np.array([
                mz_offset / mz_offset_norm_div,
                rt_offset_sec / rt_offset_norm_div,
                variant.mod_type_code / 4.0,
                1.0 if variant.is_baseline else 0.0,
            ], dtype=np.float32)

            x = torch.from_numpy(heatmap).unsqueeze(0).unsqueeze(0).float().to(device)
            c = torch.from_numpy(ctx).unsqueeze(0).to(device)

            binary_logit, rt_offset_pred = model(x, c)
            prob = float(torch.sigmoid(binary_logit).item())

            if prob < threshold:
                skipped.append((variant.peptide_note, f"score {prob:.3f} < {threshold}"))
                continue

            # Step 3: Extract EIC boundaries
            rt_arr, int_arr = extract_eic(
                scans, variant.precursor_mz, mz_tol_ppm, rt_center, rt_window
            )

            if len(rt_arr) == 0:
                skipped.append((variant.peptide_note, "no EIC signal"))
                continue

            rt_start, rt_end, rt_apex, apex_int, area = detect_peak_boundaries(
                rt_arr, int_arr,
                apex_hint=rt_center,
                threshold_ratio=threshold_ratio,
            )

            results.append(PeakBoundary(
                peptide=variant.peptide,
                modification=variant.modification,
                peptide_note=variant.peptide_note,
                replicate=replicate,
                protein=variant.protein,
                precursor_mz=variant.precursor_mz,
                charge=variant.charge,
                is_baseline=variant.is_baseline,
                rt_apex_sec=rt_apex,
                rt_start_sec=rt_start,
                rt_end_sec=rt_end,
                peak_width_sec=rt_end - rt_start,
                peak_intensity=apex_int,
                peak_area=area,
                model_score=prob,
                annotated_rt_sec=0.0,
            ))

    return results, skipped


def run_prediction(args) -> None:
    """CLI entry point for running peak prediction on mzML file(s).

    Loads configuration and model, discovers input mzML files (supporting a
    single file, a glob, or a directory), runs ``predict_mzml`` on each,
    aggregates the detected peaks, and writes results to a CSV file or
    prints them to stdout. Also reports summary peak-width statistics.

    Args:
        args: Parsed command-line arguments namespace. Expected attributes
            include ``config`` (optional config path), ``model`` (path to
            model checkpoint), ``input`` (path to mzML file or directory),
            ``output`` (optional output CSV path), ``threshold`` (model
            probability threshold), ``threshold_ratio`` (EIC boundary
            ratio), ``mz_tol_ppm`` (m/z tolerance), ``rt_window`` (EIC RT
            window), and ``no_cuda`` (flag to disable GPU).

    Returns:
        ``None``. Results are written to ``args.output`` if provided,
        otherwise printed to stdout. The function returns early with a
        message if no peaks are detected.
    """
    from hmrt_ai.predict import load_model

    config = load_config(args.config) if args.config else {}
    config["max_rt_sec"] = 3600.0
    config.setdefault("mz_bins", 200)
    config.setdefault("rt_bins", 180)
    config.setdefault("min_intensity", 1000.0)
    config.setdefault("hidden_dim", 16)
    config.setdefault("dropout", 0.3)

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu"
    )

    # ── Information ──
    print(f"\n{'='*60}")
    print(f"  PREDICTION")
    print(f"{'='*60}")
    print(f"  Device       : {device}")
    print(f"  Model        : {args.model}")
    model, loaded_config = load_model(args.model, device)
    print(f"  Parameters   : {count_parameters(model):,}")
    print(f"  Threshold    : {args.threshold}")
    print(f"  EIC ratio    : {args.threshold_ratio}")
    print(f"  m/z tol (ppm): {args.mz_tol_ppm}")
    print(f"  RT window    : {args.rt_window}s")

    # Support multiple mzML files via -i (glob or directory)
    input_paths: List[Path] = []
    if args.input.is_dir():
        input_paths = sorted(args.input.glob("*.mzML"))
    else:
        input_paths = [args.input]

    if not input_paths:
        print(f"No mzML files found at {args.input}")
        sys.exit(1)

    library = build_library()
    n_baseline = sum(1 for g in library if g.baseline is not None)
    n_modified = sum(len(g.variants) for g in library) - n_baseline
    print(f"  Input files  : {len(input_paths)}")
    print(f"  Peptide lib  : {len(library)} peptides "
          f"({n_baseline} baseline, {n_modified} modified)")
    print(f"{'='*60}")

    all_results: List[PeakBoundary] = []

    for mzml_path in input_paths:
        # ── Loading ──
        print(f"\n{'─'*60}")
        print(f"  File: {mzml_path.name}")
        print(f"{'─'*60}")

        t0 = time.time()
        scans = read_ms1_scans(mzml_path, config)
        t_load = time.time() - t0
        print(f"  Loaded {len(scans):,} MS1 scans ({t_load:.1f}s)")

        config["max_rt_sec"] = max(s.retention_time_sec for s in scans) * 1.1

        # ── Detection ──
        t0 = time.time()
        results, skipped = predict_mzml(
            model=model,
            scans=scans,
            config=config,
            threshold=args.threshold,
            mz_tol_ppm=args.mz_tol_ppm,
            threshold_ratio=args.threshold_ratio,
            rt_window=args.rt_window,
        )
        t_pred = time.time() - t0

        # Add replicate name from filename
        fname = mzml_path.stem
        for r in results:
            r.replicate = fname

        n_base = sum(1 for r in results if r.is_baseline)
        n_mod = len(results) - n_base
        print(f"  Detected {len(results)} peaks "
              f"(baseline={n_base}, modified={n_mod}) in {t_pred:.1f}s")

        if skipped:
            print(f"  Skipped {len(skipped)} variants:")
            for note, reason in skipped:
                print(f"    {note:<40} ({reason})")

        all_results.extend(results)

    # ── Summary ──
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")

    if not all_results:
        print("  No peaks detected!")
        return

    n_base_total = sum(1 for r in all_results if r.is_baseline)
    n_mod_total = len(all_results) - n_base_total
    print(f"  Total peaks  : {len(all_results)}")
    print(f"  Baseline     : {n_base_total}")
    print(f"  Modified     : {n_mod_total}")
    print(f"{'='*60}")

    if args.output:
        write_boundaries_csv(all_results, str(args.output))
    else:
        print_boundaries_table(all_results)
