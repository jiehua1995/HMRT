"""Peak boundary detection: extract EIC and determine start/end times.

After the model confirms a peak exists, this module:
  1. Extracts the EIC (Extracted Ion Chromatogram) around the precursor m/z
  2. Finds the peak apex (highest intensity point)
  3. Walks left/right until intensity drops below a threshold ratio
  4. Returns peak_start, peak_end, peak_apex, peak_intensity
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .mzml_reader import MS1Scan


@dataclass
class PeakBoundary:
    """Container for a single detected peak boundary result.

    Holds the peptide metadata, retention-time boundaries, intensity/area
    measurements, and the model score associated with one detected peak.

    Attributes:
        peptide: Peptide sequence string.
        modification: Modification name (e.g., ``"H3K4me3"``).
        peptide_note: Free-text note describing the peptide, if any.
        replicate: Replicate identifier for the run.
        protein: Protein name the peptide maps to.
        precursor_mz: Precursor m/z value (monoisotopic).
        charge: Precursor charge state.
        is_baseline: Whether this peptide is a baseline standard.
        rt_apex_sec: Retention time of the peak apex, in seconds.
        rt_start_sec: Retention time of the peak start, in seconds.
        rt_end_sec: Retention time of the peak end, in seconds.
        peak_width_sec: Peak width (``rt_end - rt_start``), in seconds.
        peak_intensity: Apex intensity of the peak.
        peak_area: Integrated peak area (trapezoidal).
        model_score: Confidence score from the peak-detection model.
        annotated_rt_sec: Annotated (expected) retention time, in seconds.
    """

    peptide: str
    modification: str
    peptide_note: str
    replicate: str
    protein: str
    precursor_mz: float
    charge: int
    is_baseline: bool
    rt_apex_sec: float
    rt_start_sec: float
    rt_end_sec: float
    peak_width_sec: float
    peak_intensity: float
    peak_area: float
    model_score: float
    annotated_rt_sec: float


def extract_eic(
    scans: List[MS1Scan],
    target_mz: float,
    mz_tol_ppm: float = 10.0,
    rt_center: float = 0.0,
    rt_window: float = 120.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract the Extracted Ion Chromatogram (EIC) for a target m/z.

    Iterates over the provided MS1 scans, keeping those whose retention time
    falls within ``[rt_center - rt_window, rt_center + rt_window]``. For each
    retained scan, the most intense ion whose m/z falls within the tolerance
    window around ``target_mz`` is recorded (zero if no matching ion).

    Args:
        scans: List of MS1 scans to search.
        target_mz: Target precursor m/z to extract the EIC for.
        mz_tol_ppm: m/z tolerance in parts-per-million used to build the
            acceptance window around ``target_mz``. Defaults to ``10.0``.
        rt_center: Center retention time (seconds) around which to window the
            extraction. Defaults to ``0.0``.
        rt_window: Half-width (seconds) of the retention-time window around
            ``rt_center``. Defaults to ``120.0``.

    Returns:
        A tuple ``(rt_array, intensity_array)`` of two ``numpy.ndarray``
        values sorted by retention time. Both arrays are empty when no scans
        fall within the retention-time window.
    """
    delta_mz = target_mz * (mz_tol_ppm / 1e6)
    mz_low = target_mz - delta_mz
    mz_high = target_mz + delta_mz

    rt_lo = rt_center - rt_window
    rt_hi = rt_center + rt_window

    rts = []
    ints = []
    for scan in scans:
        if scan.retention_time_sec < rt_lo or scan.retention_time_sec > rt_hi:
            continue
        mask = (scan.mz_array >= mz_low) & (scan.mz_array <= mz_high)
        if not np.any(mask):
            rts.append(scan.retention_time_sec)
            ints.append(0.0)
        else:
            rts.append(scan.retention_time_sec)
            ints.append(float(np.max(scan.intensity_array[mask])))

    if not rts:
        return np.array([]), np.array([])

    rt_arr = np.array(rts)
    int_arr = np.array(ints)

    sort_idx = np.argsort(rt_arr)
    return rt_arr[sort_idx], int_arr[sort_idx]


def detect_peak_boundaries(
    rt_arr: np.ndarray,
    int_arr: np.ndarray,
    apex_hint: float = 0.0,
    threshold_ratio: float = 0.05,
    min_width_sec: float = 3.0,
    max_width_sec: float = 120.0,
) -> Tuple[float, float, float, float, float]:
    """Detect peak start/end retention times from an EIC array pair.

    Algorithm:
      1. Find apex (max intensity), using apex_hint as initial guess.
      2. Walk left from apex until intensity < threshold_ratio * apex_intensity
         or until the intensity starts increasing again.
      3. Walk right from apex until the same condition is met.
      4. Clamp the resulting width to ``[min_width_sec, max_width_sec]``.

    Args:
        rt_arr: 1-D array of retention times (seconds), ascending.
        int_arr: 1-D array of intensities aligned with ``rt_arr``.
        apex_hint: Optional retention-time hint (seconds) used to localize the
            apex search. When ``<= 0``, the global maximum is used. Defaults
            to ``0.0``.
        threshold_ratio: Fraction of the apex intensity used as the lower
            bound for walking the peak shoulders. Defaults to ``0.05``.
        min_width_sec: Minimum acceptable peak width (seconds); narrower peaks
            are expanded symmetrically around the apex. Defaults to ``3.0``.
        max_width_sec: Maximum acceptable peak width (seconds); wider peaks
            are narrowed symmetrically around the apex. Defaults to ``120.0``.

    Returns:
        Tuple ``(rt_start, rt_end, rt_apex, apex_intensity, peak_area)`` where
        all values are floats in seconds (``peak_area`` is the trapezoidally
        integrated area). Returns ``(0.0, 0.0, 0.0, 0.0, 0.0)`` when the input
        arrays are empty or the apex intensity is zero.
    """
    if len(rt_arr) == 0 or np.max(int_arr) == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0)

    # Find apex: closest point to apex_hint, then max in neighborhood
    if apex_hint > 0:
        idx_hint = np.argmin(np.abs(rt_arr - apex_hint))
        search_radius = max(5, len(rt_arr) // 10)
        lo = max(0, idx_hint - search_radius)
        hi = min(len(rt_arr), idx_hint + search_radius + 1)
        local_max_idx = lo + np.argmax(int_arr[lo:hi])
    else:
        local_max_idx = np.argmax(int_arr)

    apex_intensity = int_arr[local_max_idx]
    rt_apex = rt_arr[local_max_idx]

    if apex_intensity == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0)

    threshold = apex_intensity * threshold_ratio

    # Walk left
    left_idx = local_max_idx
    while left_idx > 0:
        if int_arr[left_idx - 1] < threshold:
            break
        if int_arr[left_idx - 1] > int_arr[left_idx]:
            break
        left_idx -= 1

    # Walk right
    right_idx = local_max_idx
    while right_idx < len(int_arr) - 1:
        if int_arr[right_idx + 1] < threshold:
            break
        if int_arr[right_idx + 1] > int_arr[right_idx]:
            break
        right_idx += 1

    rt_start = rt_arr[left_idx]
    rt_end = rt_arr[right_idx]

    # Clamp width
    width = rt_end - rt_start
    if width < min_width_sec and len(rt_arr) > 2:
        # Expand symmetrically around apex
        half_min = min_width_sec / 2.0
        rt_start = max(rt_arr[0], rt_apex - half_min)
        rt_end = min(rt_arr[-1], rt_apex + half_min)
    elif width > max_width_sec:
        half_max = max_width_sec / 2.0
        rt_start = rt_apex - half_max
        rt_end = rt_apex + half_max

    # Peak area (trapezoidal integration)
    mask = (rt_arr >= rt_start) & (rt_arr <= rt_end)
    if np.sum(mask) >= 2:
        peak_area = float(np.trapezoid(int_arr[mask], rt_arr[mask]))
    else:
        peak_area = 0.0

    return (float(rt_start), float(rt_end), float(rt_apex),
            float(apex_intensity), float(peak_area))


def detect_all_peaks(
    scans: List[MS1Scan],
    annotations: List,
    model_results: List[Tuple[object, float, float]],
    mz_tol_ppm: float = 10.0,
    rt_window: float = 120.0,
    threshold_ratio: float = 0.05,
) -> List[PeakBoundary]:
    """Detect peak boundaries for all model-confirmed peaks.

    For each model result, extracts the EIC around the annotated retention
    time, runs boundary detection, and assembles a :class:`PeakBoundary`
    record combining annotation metadata with the detected boundary metrics.

    Args:
        scans: MS1 scans from the mzML file.
        annotations: List of ``AnnotatedPrecursor`` objects providing peptide
            metadata and expected retention times.
        model_results: List of ``(annotation, score, rt_offset_pred)`` tuples
            produced by the peak-detection model. Only the annotation and
            score are consumed here.
        mz_tol_ppm: m/z tolerance (ppm) for EIC extraction. Defaults to ``10.0``.
        rt_window: Half-width (seconds) of the RT window around each
            annotation for EIC extraction. Defaults to ``120.0``.
        threshold_ratio: Intensity ratio used to determine peak start/end
            shoulders. Defaults to ``0.05``.

    Returns:
        List of :class:`PeakBoundary` results, one per model-confirmed peak
        for which a non-empty EIC could be extracted. Entries with empty EICs
        are skipped.
    """
    results = []

    for ann, score, rt_offset_pred in model_results:
        rt_center = ann.retention_time_sec

        rt_arr, int_arr = extract_eic(
            scans, ann.precursor_mz, mz_tol_ppm, rt_center, rt_window
        )

        if len(rt_arr) == 0:
            continue

        rt_start, rt_end, rt_apex, apex_int, area = detect_peak_boundaries(
            rt_arr, int_arr,
            apex_hint=rt_center,
            threshold_ratio=threshold_ratio,
        )

        is_baseline = getattr(ann, 'is_baseline', 1.0) > 0.5

        results.append(PeakBoundary(
            peptide=ann.peptide,
            modification=ann.modification,
            peptide_note=ann.peptide_note,
            replicate=ann.replicate,
            protein=ann.protein,
            precursor_mz=ann.precursor_mz,
            charge=ann.charge,
            is_baseline=is_baseline,
            rt_apex_sec=rt_apex,
            rt_start_sec=rt_start,
            rt_end_sec=rt_end,
            peak_width_sec=rt_end - rt_start,
            peak_intensity=apex_int,
            peak_area=area,
            model_score=score,
            annotated_rt_sec=rt_center,
        ))

    return results


def write_boundaries_csv(results: List[PeakBoundary], output_path: str):
    """Write peak boundary results to a CSV file.

    Emits one row per :class:`PeakBoundary` with columns for protein, peptide,
    modification, replicate, m/z, charge, baseline flag, RT boundaries
    (seconds and minutes), peak width, intensity, area, and model score.

    Args:
        results: List of :class:`PeakBoundary` records to write.
        output_path: Destination CSV file path.
    """
    with open(output_path, "w") as f:
        f.write(
            "Protein,Peptide,Modification,Peptide Note,Replicate,"
            "Precursor m/z,Charge,Is Baseline,"
            "RT Start (s),RT Apex (s),RT End (s),Peak Width (s),"
            "Peak Intensity,Peak Area,Model Score,Annotated RT (s),"
            "RT Start (min),RT Apex (min),RT End (min)\n"
        )
        for r in results:
            f.write(
                f"{r.protein},{r.peptide},{r.modification},{r.peptide_note},"
                f"{r.replicate},{r.precursor_mz:.4f},{r.charge},"
                f"{'yes' if r.is_baseline else 'no'},"
                f"{r.rt_start_sec:.1f},{r.rt_apex_sec:.1f},{r.rt_end_sec:.1f},"
                f"{r.peak_width_sec:.1f},{r.peak_intensity:.0f},{r.peak_area:.0f},"
                f"{r.model_score:.4f},{r.annotated_rt_sec:.1f},"
                f"{r.rt_start_sec/60:.3f},{r.rt_apex_sec/60:.3f},{r.rt_end_sec/60:.3f}\n"
            )
    print(f"Wrote {len(results)} peak boundaries to {output_path}")


def print_boundaries_table(results: List[PeakBoundary]):
    """Print peak boundary results as a formatted text table to stdout.

    Columns include peptide, note, replicate, baseline flag, RT start/apex/end,
    width, apex intensity, and model score.

    Args:
        results: List of :class:`PeakBoundary` records to display.
    """
    print(f"\n{'Peptide':<12} {'Note':<20} {'Rep':<10} {'Base':>4} "
          f"{'Start':>8} {'Apex':>8} {'End':>8} {'Width':>6} "
          f"{'Intensity':>12} {'Score':>6}")
    print("-" * 105)
    for r in results:
        print(
            f"{r.peptide:<12} {r.peptide_note:<20} {r.replicate:<10} "
            f"{'Y' if r.is_baseline else 'N':>4} "
            f"{r.rt_start_sec:>8.1f} {r.rt_apex_sec:>8.1f} {r.rt_end_sec:>8.1f} "
            f"{r.peak_width_sec:>6.1f} {r.peak_intensity:>12.0f} {r.model_score:>6.3f}"
        )
    print(f"\nTotal: {len(results)} peaks")
