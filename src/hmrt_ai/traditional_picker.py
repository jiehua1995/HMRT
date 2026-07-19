"""Traditional peak picker for histone peptide variant detection.

Strategy:
  1. For each precursor group, locate the unmodified (baseline) peak
     by searching MS1 scans within the Skyline-predicted RT window
     for a peak at the predicted m/z (± 10 ppm tolerance).
  2. Once baseline is found, predict modified variants using known
     mass offsets (m/z) and RT offset patterns.
  3. Score each detected peak by signal-to-noise ratio (SNR).
"""
from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from hmrt_ai.csv_reader import (
    AnnotatedPrecursor,
    PrecursorGroup,
    group_annotations_by_precursor,
    add_offset_features_to_annotations,
    read_annotations,
)


# --- Constants ---
MZ_TOLERANCE_PPM = 10.0          # m/z search tolerance in ppm
RT_WINDOW_MIN = 3.0              # RT search window around predicted RT (min)
SNR_THRESHOLD = 5.0              # Minimum signal-to-noise ratio
MIN_INTENSITY = 10000.0          # Minimum peak intensity to consider


# ---------------------------------------------------------------------------
# Peak search
# ---------------------------------------------------------------------------

def _find_closest_scan_by_rt(
    scans: List,
    rt_target_sec: float,
    rt_window_sec: float,
) -> List:
    """Return scans whose retention time is within ``rt_window_sec`` of ``rt_target_sec``.

    Supports both dict format (old) and MS1Scan dataclass (new).

    Args:
        scans: A list of scan objects or dicts, each exposing a
            ``retention_time_sec`` attribute or key.
        rt_target_sec: Target retention time in seconds to search around.
        rt_window_sec: Half-width of the retention-time search window in
            seconds. Scans with ``|rt - rt_target_sec| <= rt_window_sec``
            are returned.

    Returns:
        A list of scans (in their original order) that fall within the
        specified retention-time window. Returns an empty list if none match.
    """
    result = []
    for s in scans:
        if hasattr(s, 'retention_time_sec'):
            rt = s.retention_time_sec
        elif isinstance(s, dict):
            rt = s.get("retention_time_sec", 0)
        else:
            continue
        if abs(rt - rt_target_sec) <= rt_window_sec:
            result.append(s)
    return result


def _find_peak_in_scan(
    mz_array: np.ndarray,
    intensity_array: np.ndarray,
    mz_target: float,
    ppm: float = MZ_TOLERANCE_PPM,
) -> Optional[Tuple[float, float]]:
    """Find the most intense peak within ``ppm`` tolerance of ``mz_target``.

    Searches the provided m/z and intensity arrays for the peak with the
    highest intensity that falls within the given ppm tolerance of the
    target m/z. If no peak is found at the initial tolerance, the window is
    progressively widened (2x, then 5x) before giving up. Peaks with intensity
    below 100 are discarded.

    Args:
        mz_array: 1-D array of m/z values from a single scan.
        intensity_array: 1-D array of intensity values corresponding to
            ``mz_array``.
        mz_target: Target m/z value to search around.
        ppm: Mass tolerance in parts-per-million used to define the search
            window. Defaults to :data:`MZ_TOLERANCE_PPM`.

    Returns:
        A tuple ``(mz, intensity)`` of the most intense matching peak as
        floats, or ``None`` if no peak satisfies the tolerance and minimum
        intensity requirements.
    """
    mz_tol_da = mz_target * ppm / 1e6
    mask = (mz_array >= mz_target - mz_tol_da) & (mz_array <= mz_target + mz_tol_da)

    if not np.any(mask):
        # Relax to 2x tolerance
        mz_tol_da *= 2
        mask = (mz_array >= mz_target - mz_tol_da) & (mz_array <= mz_target + mz_tol_da)

    if not np.any(mask):
        # Find closest peak anyway (within 5x tolerance)
        mz_tol_da *= 2.5
        mask = (mz_array >= mz_target - mz_tol_da) & (mz_array <= mz_target + mz_tol_da)

    if not np.any(mask):
        return None

    local_int = intensity_array[mask]
    idx_local = np.argmax(local_int)
    local_mz = mz_array[mask][idx_local]
    local_int = local_int[idx_local]

    if local_int < 100:
        return None

    return float(local_mz), float(local_int)


def _estimate_noise(
    mz_array: np.ndarray,
    intensity_array: np.ndarray,
    mz_target: float,
    ppm: float = MZ_TOLERANCE_PPM,
) -> float:
    """Estimate local noise level around ``mz_target``.

    Noise is estimated as the 20th percentile of intensities in a local
    m/z window of ±200 Da around the target, excluding the tight ppm search
    window (so the true peak does not inflate the noise floor). If no points
    fall in that local window, falls back to the global 20th percentile of
    all intensities in the scan.

    Args:
        mz_array: 1-D array of m/z values from a single scan.
        intensity_array: 1-D array of intensity values corresponding to
            ``mz_array``.
        mz_target: Target m/z value around which to estimate noise.
        ppm: Mass tolerance in parts-per-million defining the excluded
            search window around ``mz_target``. Defaults to
            :data:`MZ_TOLERANCE_PPM`.

    Returns:
        Estimated noise intensity as a float.
    """
    mz_tol_da = mz_target * ppm / 1e6
    # Search a local m/z window of ±200 Da around target
    window_low = mz_target - 200
    window_high = mz_target + 200
    # Exclude the tight search window
    local_mask = (
        (mz_array > window_low) & (mz_array < window_high)
        & (
            (mz_array < mz_target - mz_tol_da)
            | (mz_array > mz_target + mz_tol_da)
        )
    )

    if np.any(local_mask):
        local_int = intensity_array[local_mask]
        return float(np.percentile(local_int, 20))

    # Fallback: use global 20th percentile
    return float(np.percentile(intensity_array, 20))


def _calculate_snr(peak_intensity: float, noise: float) -> float:
    """Compute the signal-to-noise ratio (SNR).

    Args:
        peak_intensity: Intensity of the detected peak.
        noise: Estimated noise level (e.g. from :func:`_estimate_noise`).

    Returns:
        The ratio ``peak_intensity / noise``. Returns positive infinity if
        ``noise`` is below 1 (to avoid division by near-zero values).
    """
    if noise < 1:
        return float("inf")
    return peak_intensity / noise


# ---------------------------------------------------------------------------
# Baseline detection
# ---------------------------------------------------------------------------

def detect_baseline_peak(
    scans: List[Dict[str, Any]],
    ann: AnnotatedPrecursor,
) -> Optional[Dict[str, Any]]:
    """Find the baseline (unmodified) peak for an annotation.

    Searches MS1 scans within the predicted retention-time window for a peak
    at the predicted m/z. Among all candidate peaks, the one with the highest
    intensity is selected, provided it exceeds :data:`MIN_INTENSITY`. Noise
    and SNR are then estimated for the selected peak.

    Args:
        scans: List of MS1 scans (either dicts or dataclass objects) to
            search. Each scan must expose m/z arrays, intensity arrays,
            a scan number, and a retention time.
        ann: The annotated precursor whose baseline peak is to be detected.
            Provides the predicted m/z and retention time.

    Returns:
        A dict with detection details containing the keys ``scan_number``,
        ``rt_sec``, ``mz_found``, ``intensity``, ``rt_window_scans``,
        ``snr``, and ``detected`` (bool, True if SNR meets
        :data:`SNR_THRESHOLD`). Returns ``None`` if no qualifying peak is
        found.
    """
    rt_target = ann.retention_time_sec
    rt_window = RT_WINDOW_MIN * 60.0
    mz_target = ann.precursor_mz

    window_scans = _find_closest_scan_by_rt(scans, rt_target, rt_window)
    if not window_scans:
        window_scans = _find_closest_scan_by_rt(scans, rt_target, 5.0 * 60)

    best_peak = None
    best_intensity = 0

    for scan in window_scans:
        if hasattr(scan, 'mz_array'):
            mz_arr = scan.mz_array
            int_arr = scan.intensity_array
            scan_num = scan.scan_number
            rt_sec = scan.retention_time_sec
        else:
            mz_arr = np.asarray(scan["mz_array"], dtype=np.float64)
            int_arr = np.asarray(scan["intensity_array"], dtype=np.float64)
            scan_num = scan.get("scan_number", 0)
            rt_sec = scan["retention_time_sec"]
        result = _find_peak_in_scan(mz_arr, int_arr, mz_target)
        if result is not None:
            mz_found, intensity = result
            if intensity > best_intensity:
                best_intensity = intensity
                best_peak = {
                    "scan_number": scan_num,
                    "rt_sec": rt_sec,
                    "mz_found": mz_found,
                    "intensity": intensity,
                    "rt_window_scans": len(window_scans),
                }

    if best_peak is None or best_intensity < MIN_INTENSITY:
        return None

    first = window_scans[0]
    if hasattr(first, 'mz_array'):
        noise = _estimate_noise(first.mz_array, first.intensity_array, mz_target)
    else:
        noise = _estimate_noise(
            np.asarray(first["mz_array"], dtype=np.float64),
            np.asarray(first["intensity_array"], dtype=np.float64),
            mz_target,
        )
    snr = _calculate_snr(best_intensity, noise)

    best_peak["snr"] = round(snr, 2)
    best_peak["detected"] = snr >= SNR_THRESHOLD

    return best_peak


# ---------------------------------------------------------------------------
# Variant detection
# ---------------------------------------------------------------------------

def predict_variant_peak(
    scans: List[Dict[str, Any]],
    group: PrecursorGroup,
    variant_ann: AnnotatedPrecursor,
    baseline_peak: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Predict the peak location for a modified variant.

    Uses baseline实测 RT + median RT offset for this modification type
    (computed across all files) to predict the variant's RT.
    This is more robust than using per-annotation offsets which can be
    noisy due to Skyline prediction errors.

    If baseline was NOT found, falls back to the annotation's predicted RT.

    Args:
        scans: List of MS1 scans (either dicts or dataclass objects) to
            search. Each scan must expose m/z arrays, intensity arrays,
            a scan number, and a retention time.
        group: The precursor group containing median RT offsets used to
            translate the baseline RT into a predicted variant RT.
        variant_ann: The annotated precursor for the modified variant to
            detect. Provides the target m/z and a fallback predicted RT.
        baseline_peak: Detection result dict for the corresponding
            baseline peak (from :func:`detect_baseline_peak`), or ``None``
            if the baseline was not found.

    Returns:
        A dict with detection details containing the keys ``scan_number``,
        ``rt_sec``, ``mz_found``, ``intensity``, ``is_predicted``, ``snr``,
        and ``detected`` (bool, True if SNR meets :data:`SNR_THRESHOLD`).
        When a baseline peak is available, also includes
        ``rt_offset_from_baseline`` and ``mz_offset_from_baseline``.
        Returns ``None`` if no qualifying peak is found.
    """
    if baseline_peak and group.median_rt_offsets:
        med_offset = group.median_rt_offsets.get(variant_ann.peptide_note)
        if med_offset is not None:
            rt_pred = baseline_peak["rt_sec"] + med_offset
        else:
            rt_pred = variant_ann.retention_time_sec
    else:
        rt_pred = variant_ann.retention_time_sec

    mz_target = variant_ann.precursor_mz
    rt_window = RT_WINDOW_MIN * 60.0

    window_scans = _find_closest_scan_by_rt(scans, rt_pred, rt_window)
    if not window_scans:
        window_scans = _find_closest_scan_by_rt(scans, rt_pred, 5.0 * 60)

    best_peak = None
    best_intensity = 0

    for scan in window_scans:
        if hasattr(scan, 'mz_array'):
            mz_arr = scan.mz_array
            int_arr = scan.intensity_array
            scan_num = scan.scan_number
            rt_sec = scan.retention_time_sec
        else:
            mz_arr = np.asarray(scan["mz_array"], dtype=np.float64)
            int_arr = np.asarray(scan["intensity_array"], dtype=np.float64)
            scan_num = scan.get("scan_number", 0)
            rt_sec = scan["retention_time_sec"]
        result = _find_peak_in_scan(mz_arr, int_arr, mz_target)
        if result is not None:
            mz_found, intensity = result
            if intensity > best_intensity:
                best_intensity = intensity
                best_peak = {
                    "scan_number": scan_num,
                    "rt_sec": rt_sec,
                    "mz_found": mz_found,
                    "intensity": intensity,
                    "is_predicted": baseline_peak is not None,
                }

    if best_peak is None or best_intensity < MIN_INTENSITY:
        return None

    first = window_scans[0]
    if hasattr(first, 'mz_array'):
        noise = _estimate_noise(first.mz_array, first.intensity_array, mz_target)
    else:
        noise = _estimate_noise(
            np.asarray(first["mz_array"], dtype=np.float64),
            np.asarray(first["intensity_array"], dtype=np.float64),
            mz_target,
        )
    snr = _calculate_snr(best_intensity, noise)
    best_peak["snr"] = round(snr, 2)
    best_peak["detected"] = snr >= SNR_THRESHOLD

    if baseline_peak:
        best_peak["rt_offset_from_baseline"] = (
            best_peak["rt_sec"] - baseline_peak["rt_sec"]
        )
        best_peak["mz_offset_from_baseline"] = (
            best_peak["mz_found"] - baseline_peak["mz_found"]
        )

    return best_peak


# ---------------------------------------------------------------------------
# Main detection pipeline
# ---------------------------------------------------------------------------

def print_detection_summary(
    results: List[Tuple[AnnotatedPrecursor, Dict[str, Any]]],
) -> None:
    """Print a summary table of detected peaks to stdout.

    Reports the total number of precursors, how many were detected (SNR
    above threshold), and a per-precursor table with peptide, modification,
    baseline-found status, detection status, and SNR.

    Args:
        results: A list of ``(annotation, result_dict)`` tuples as produced
            by :func:`detect_baseline_peak` and :func:`predict_variant_peak`.
            Each result dict is expected to contain ``detected``, ``snr``,
            and ``is_baseline`` keys.

    Returns:
        None. Output is written to stdout.
    """
    total = len(results)
    detected = sum(1 for _, r in results if r.get("detected", False))
    undetected = total - detected

    print(f"\n{'=' * 80}")
    print(f"Peak Detection Summary")
    print(f"{'=' * 80}")
    print(f"Total precursors: {total}")
    print(f"Detected (SNR >= {SNR_THRESHOLD}): {detected} ({detected / total * 100:.1f}%)")
    print(f"Not detected: {undetected}")

    print(
        f"\n{'Peptide':<15} {'Modification':<20} "
        f"{'Baseline Found':<15} {'Detected':<10} {'SNR':>8}"
    )
    print("-" * 80)
    for ann, res in results:
        if res.get("detected"):
            status = "YES"
            snr_str = f"{res['snr']:6.1f}"
        else:
            status = "NO "
            snr_str = f"{'---':>8}"
        print(
            f"{ann.peptide:<15} {ann.modification:<20} "
            f"{'YES' if res.get('is_baseline') else '---':<15} "
            f"{status:<10} {snr_str}"
        )

    print(f"{'=' * 80}")


def write_results_csv(
    results: List[Tuple[AnnotatedPrecursor, Dict[str, Any]]],
    output_path: str,
) -> None:
    """Write detection results to a CSV file.

    Each row contains peptide, note, modification, precursor m/z, charge,
    predicted RT, found RT, found m/z, intensity, SNR, and detection status.

    Args:
        results: A list of ``(annotation, result_dict)`` tuples as produced
            by :func:`detect_baseline_peak` and :func:`predict_variant_peak`.
            Each result dict is expected to contain ``rt_sec``,
            ``mz_found``, ``intensity``, ``snr``, and ``detected`` keys.
        output_path: Path to the output CSV file to be (over)written.

    Returns:
        None. A confirmation message is printed to stdout after writing.
    """
    with open(output_path, "w") as f:
        f.write(
            "Peptide,Note,Modification,Precursor m/z,Charge,"
            "Predicted RT(s),Found RT(s),m/z Found,Intensity,SNR,Detected\n"
        )
        for ann, res in results:
            detected = res.get("detected", False)
            f.write(
                f"{ann.peptide},{ann.peptide_note},{ann.modification},{ann.precursor_mz:.4f},"
                f"{ann.charge},{ann.retention_time_sec:.1f},"
                f"{res.get('rt_sec', 'N/A')},{res.get('mz_found', 'N/A'):.4f},"
                f"{res.get('intensity', 0):.0f},{res.get('snr', 0):.2f},"
                f"{'True' if detected else 'False'}\n"
            )
    print(f"\nWrote {len(results)} results to {output_path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import pickle
    import time

    parser = argparse.ArgumentParser(description="Traditional peak picker")
    parser.add_argument("mzml_file", help="Path to mzML or .pkl file")
    parser.add_argument("--csv", required=True, help="Path to Skyline CSV")
    parser.add_argument("--output", default=None, help="Output CSV path")
    parser.add_argument("--snr-threshold", type=float, default=SNR_THRESHOLD, help="SNR threshold")
    parser.add_argument("--cached", action="store_true", help="Input is pre-cached .pkl")
    parser.add_argument("--all", action="store_true", help="Process all 6 files")
    args = parser.parse_args()

    globals()["SNR_THRESHOLD"] = args.snr_threshold

    # Load scan data
    scan_dir = Path("scan_cache")
    pkl_files = list(scan_dir.glob("*.pkl"))
    
    if args.all:
        files_to_process = pkl_files if pkl_files else [Path(args.mzml_file)]
    else:
        files_to_process = [Path(args.mzml_file)]
    
    # Read annotations ONCE, group once
    print("Reading annotations...")
    annotations = read_annotations(args.csv, {})
    groups = group_annotations_by_precursor(annotations)
    add_offset_features_to_annotations(annotations, groups)
    print(f"  Loaded {len(annotations)} annotations, {len(groups)} groups")
    
    all_results: List[Tuple[AnnotatedPrecursor, Dict[str, Any]]] = []
    total_baseline = 0
    total_baseline_found = 0
    
    # Normalize pkl filenames to match .raw keys in groups dict
    # e.g. "Ref11075_HJ_5A_rep1_01092025.mzML.pkl" -> "Ref11075_HJ_5A_rep1_01092025.raw"
    _pkl_to_raw = {}
    _raw_to_pkl = {}
    for p in files_to_process:
        stem = p.stem
        if stem.endswith(".mzML"):
            base = stem[:-5]  # remove .mzML
        else:
            base = stem       # just .pkl
        raw_name = base + ".raw"
        _pkl_to_raw[p.name] = raw_name
        _raw_to_pkl[raw_name] = p.name
    
    for pkl_path in files_to_process:
        start = time.time()
        print(f"\n{'='*60}")
        print(f"Processing: {pkl_path.name}")
        print(f"{'='*60}")
        
        if args.cached or pkl_path.suffix == ".pkl":
            with open(pkl_path, "rb") as f:
                scans = pickle.load(f)
        else:
            from hmrt_ai.mzml_reader import read_ms1_scans
            scans = read_ms1_scans(pkl_path, {})
        
        raw_name = _pkl_to_raw.get(pkl_path.name, pkl_path.name)
        file_groups = groups.get(raw_name, [])
        print(f"  Loaded {len(scans)} MS1 scans, {len(file_groups)} groups for this file")
        
        # Find baseline peaks for THIS file's groups
        baseline_lookup: Dict[str, Dict[str, Any]] = {}
        for group in file_groups:
            if group.baseline:
                result = detect_baseline_peak(scans, group.baseline)
                if result:
                    key = f"{raw_name}_{group.peptide}"
                    baseline_lookup[key] = result
        
        total_baseline += len([g for g in file_groups if g.baseline])
        total_baseline_found += len(baseline_lookup)
        
        # Detect all peaks (baseline + variants)
        for group in file_groups:
            key = f"{raw_name}_{group.peptide}"
            baseline_peak = baseline_lookup.get(key)
            
            # Baseline peak
            if group.baseline and baseline_peak:
                all_results.append((group.baseline, baseline_peak))
            
            # Variant peaks
            if group.baseline:
                for variant in group.variants:
                    if variant.peptide_note == group.baseline.peptide_note:
                        continue  # Skip baseline variant (already added)
                    
                    peak = predict_variant_peak(
                        scans, group, variant, baseline_peak
                    )
                    if peak:
                        all_results.append((variant, peak))
        
        elapsed = time.time() - start
        print(f"  Done in {elapsed:.1f}s ({len(baseline_lookup)} baselines found)")
    
    print_detection_summary(all_results)
    print(f"Total baselines searched: {total_baseline}, found: {total_baseline_found}")

    if args.output:
        write_results_csv(all_results, args.output)
