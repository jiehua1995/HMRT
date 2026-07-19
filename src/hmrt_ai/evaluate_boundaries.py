"""Evaluate model on a CSV split and extract peak boundaries.

Loads the trained model, runs inference on each mzML file referenced in the CSV,
confirms peak presence via model, then extracts EIC-based peak boundaries
(start/end RT) for every confirmed peak.

Usage:
  histone-peak-ai evaluate-boundaries \\
    --data-dir <split_dir> \\
    -i <val_or_test.csv> \\
    -m model.pt \\
    -o boundaries.csv
"""

import argparse
import csv
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from hmrt_ai.config import load_config
from hmrt_ai.csv_reader import (
    read_annotations,
    match_annotations_to_mzml,
    group_annotations_by_precursor,
    add_offset_features_to_annotations,
)
from hmrt_ai.dataset import AnchorBasedDataset
from hmrt_ai.mzml_reader import read_ms1_scans, MS1Scan
from hmrt_ai.model import PeakMultiOutput, count_parameters
from hmrt_ai.peak_boundary import (
    extract_eic,
    detect_peak_boundaries,
    PeakBoundary,
    write_boundaries_csv,
    print_boundaries_table,
)
from hmrt_ai.predict import custom_collate


def _read_mzml_scan(mf_path, min_int):
    """Read MS1 scans from a single mzML file.

    A thin worker wrapper used by a multiprocessing pool. It imports
    ``read_ms1_scans`` lazily and parses the given mzML file, filtering
    scans by a minimum intensity threshold.

    Args:
        mf_path (str or Path): Path to the mzML file to read.
        min_int (float): Minimum intensity threshold for scan filtering.

    Returns:
        tuple: A 2-tuple ``(mf_path, scans)`` where ``mf_path`` is the
        original path and ``scans`` is a list of MS1Scan objects.
    """
    from hmrt_ai.mzml_reader import read_ms1_scans
    return mf_path, read_ms1_scans(mf_path, {"min_intensity": min_int})


def _load_mzml_files_from_csv(csv_path: str, data_dir: Path) -> List[Path]:
    """Resolve mzML file paths referenced by a CSV split file.

    Scans the CSV's ``File Path`` column for ``.mzML`` entries, then
    resolves each file name by checking ``data_dir`` first and a
    sibling ``rawdata`` directory second.

    Args:
        csv_path (str): Path to the CSV file whose ``File Path`` column
            references mzML files.
        data_dir (Path): Directory in which mzML files are expected to
            reside directly. Falls back to ``data_dir.parent / "rawdata"``.

    Returns:
        list[Path]: Sorted list of resolved mzML file paths. Files that
        cannot be found are skipped with a warning.
    """
    mzml_names = set()
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            fp = row.get("File Path", "")
            if fp and fp.endswith(".mzML"):
                fname = Path(fp).name
                mzml_names.add(fname)
    resolved = []
    rawdata_dir = data_dir.parent / "rawdata"
    for fname in sorted(mzml_names):
        direct = data_dir / fname
        if direct.exists():
            resolved.append(direct)
        else:
            rawdata = rawdata_dir / fname
            if rawdata.exists():
                resolved.append(rawdata)
            else:
                print(f"  WARNING: {fname} not found under {data_dir}/ or {rawdata_dir}/")
    return sorted(resolved)


@torch.no_grad()
def evaluate_with_boundaries(
    model: PeakMultiOutput,
    csv_path: str,
    data_dir: Path,
    config: dict,
    threshold: float = 0.5,
    mz_tol_ppm: float = 10.0,
    rt_window: float = 120.0,
    threshold_ratio: float = 0.05,
    num_workers: int = 8,
) -> List[PeakBoundary]:
    """Run model inference + EIC boundary extraction on all files in a CSV split.

    For each mzML file referenced by the CSV, loads MS1 scans in parallel,
    builds an AnchorBasedDataset, runs the model to confirm peak presence,
    then extracts EIC-based peak boundaries (start/end RT) for every
    confirmed positive peak. Aggregates precision, recall, and F1 across
    all files.

    Args:
        model (PeakMultiOutput): Trained multi-output peak model in eval mode.
        csv_path (str): Path to the CSV split file referencing mzML files.
        data_dir (Path): Directory containing the mzML files (or sibling
            ``rawdata`` directory as fallback).
        config (dict): Configuration dictionary (must include
            ``min_intensity``; other keys are passed to the dataset/model).
        threshold (float, optional): Probability threshold for a positive
            peak prediction. Defaults to 0.5.
        mz_tol_ppm (float, optional): Mass tolerance in ppm for EIC
            extraction. Defaults to 10.0.
        rt_window (float, optional): Retention-time window in seconds
            around the annotated RT for EIC extraction. Defaults to 120.0.
        threshold_ratio (float, optional): Relative intensity ratio used by
            ``detect_peak_boundaries`` to define peak start/end. Defaults
            to 0.05.
        num_workers (int, optional): Number of worker processes for
            parallel mzML loading. Defaults to 8.

    Returns:
        list[PeakBoundary]: List of extracted peak boundaries for every
        model-confirmed positive peak across all files.
    """
    device = next(model.parameters()).device
    min_int = config.get("min_intensity", 1000.0)

    mzml_files = _load_mzml_files_from_csv(csv_path, data_dir)
    if not mzml_files:
        raise FileNotFoundError(f"No mzML files found for CSV: {csv_path}")

    print(f"  Found {len(mzml_files)} mzML files")
    total_size = sum(os.path.getsize(mf) for mf in mzml_files) / (1024**3)
    print(f"  Data size: {total_size:.2f} GB")

    worker_args = [(Path(mf), min_int) for mf in mzml_files]
    ctx = mp.get_context('forkserver')
    with ctx.Pool(processes=num_workers) as pool:
        results = pool.starmap(_read_mzml_scan, worker_args)

    file_scans = {}
    total_scans = 0
    for mf_path, scans in results:
        file_scans[mf_path] = scans
        total_scans += len(scans)
    print(f"  Loaded {total_scans:,} MS1 scans")

    annotations = read_annotations(csv_path, config)
    precursor_groups = group_annotations_by_precursor(annotations)
    annotations_with_offsets = add_offset_features_to_annotations(annotations, precursor_groups)
    ann_by_file = match_annotations_to_mzml(annotations_with_offsets, [str(f) for f in mzml_files])

    all_boundaries: List[PeakBoundary] = []
    total_tp = total_fp = total_fn = 0

    for mf_path, scans in file_scans.items():
        mf_name = Path(mf_path).name
        file_anns = ann_by_file.get(str(mf_path), [])
        if not file_anns:
            continue

        file_groups: Dict[str, list] = {}
        for pg_file, groups in precursor_groups.items():
            if Path(pg_file).stem == Path(mf_path).stem or Path(pg_file).name == Path(mf_path).name:
                file_groups[mf_path] = groups
                break
        if not file_groups:
            for pg_file, groups in precursor_groups.items():
                if Path(pg_file).stem in Path(mf_path).stem or Path(mf_path).stem in Path(pg_file).stem:
                    file_groups[mf_path] = groups
                    break

        if not file_groups:
            print(f"    {mf_name}: no precursor groups matched, skipping")
            continue

        ds = AnchorBasedDataset(
            file_scans={mf_path: scans},
            precursor_groups=file_groups,
            config=config,
            negative_ratio=0,
            rt_jitter=0.0,
            num_rt_jitter=0,
            mz_jitter=0.0,
            num_mz_jitter=0,
        )

        if len(ds) == 0:
            print(f"    {mf_name}: 0 samples, skipping")
            continue

        loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=custom_collate)

        file_results: List[Tuple[object, float, float]] = []
        tp = fp = fn = 0

        for batch in loader:
            heatmap = batch["heatmap"].to(device)
            ctx = batch["context"].to(device)
            binary_logit, rt_offset = model(heatmap, ctx)
            probs = torch.sigmoid(binary_logit).cpu().numpy()
            rt_offsets = rt_offset.cpu().numpy()
            rt_tol = ds.rt_patch_sec * 2.0 / ds.num_rt_bins
            rt_pred_sec = rt_offsets * rt_tol

            for prob, ann, rt_pred, label in zip(
                probs,
                batch.get("annotation_idx", []),
                rt_pred_sec,
                batch.get("label", []),
            ):
                label_val = label.item() if hasattr(label, 'item') else float(label)
                is_positive = label_val > 0.5
                predicted = prob >= threshold

                if is_positive:
                    if predicted:
                        tp += 1
                        file_results.append((ann, float(prob), float(rt_pred)))
                    else:
                        fn += 1
                else:
                    if predicted:
                        fp += 1

        # Extract EIC boundaries for each model-confirmed positive peak
        file_boundaries = []
        for ann, score, rt_pred in file_results:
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

            file_boundaries.append(PeakBoundary(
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

        all_boundaries.extend(file_boundaries)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        n_base = sum(1 for b in file_boundaries if b.is_baseline)
        n_mod = len(file_boundaries) - n_base
        print(f"    {mf_name}: tp={tp} fp={fp} fn={fn} | "
              f"boundaries={len(file_boundaries)} (base={n_base}, mod={n_mod})")

    print(f"\n  Total: tp={total_tp} fp={total_fp} fn={total_fn}")
    if total_tp + total_fp > 0:
        prec = total_tp / (total_tp + total_fp)
        rec = total_tp / max(total_tp + total_fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        print(f"  Precision={prec:.3f} Recall={rec:.3f} F1={f1:.3f}")

    return all_boundaries


def run_evaluate_boundaries(args) -> None:
    """CLI entry point for the ``evaluate-boundaries`` subcommand.

    Loads the trained model from a checkpoint, builds the runtime config,
    runs :func:`evaluate_with_boundaries` on the given CSV split, and
    writes/prints the resulting peak boundaries plus summary statistics.

    Args:
        args: Parsed argparse namespace. Expected attributes: ``config``
            (optional path), ``model`` (checkpoint path), ``input`` (CSV
            path), ``data_dir`` (Path), ``threshold``, ``mz_tol_ppm``,
            ``rt_window``, ``threshold_ratio``, ``no_cuda`` (bool),
            and ``output`` (optional output CSV path).

    Returns:
        None.
    """
    from hmrt_ai.config import load_config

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
    print(f"Device: {device}")

    print(f"Loading model: {args.model}")
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    model = PeakMultiOutput(
        num_mz_bins=checkpoint.get("num_mz_bins", config.get("mz_bins", 200)),
        num_rt_bins=checkpoint.get("num_rt_bins", config.get("rt_bins", 180)),
        hidden_dim=config.get("hidden_dim", 16),
        dropout=config.get("dropout", 0.3),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    print(f"  Parameters: {count_parameters(model):,}")
    print(f"  Epoch: {checkpoint.get('epoch', '?')}")

    print(f"\nEvaluating: {args.input}")
    print(f"Data dir: {args.data_dir}")
    print(f"Threshold: {args.threshold} | EIC ratio: {args.threshold_ratio}")

    boundaries = evaluate_with_boundaries(
        model=model,
        csv_path=str(args.input),
        data_dir=args.data_dir,
        config=config,
        threshold=args.threshold,
        mz_tol_ppm=args.mz_tol_ppm,
        rt_window=args.rt_window,
        threshold_ratio=args.threshold_ratio,
    )

    if not boundaries:
        print("\nNo peaks detected!")
        return

    n_base_total = sum(1 for b in boundaries if b.is_baseline)
    n_mod_total = len(boundaries) - n_base_total
    print(f"\nTotal: {len(boundaries)} peaks "
          f"(baseline={n_base_total}, modified={n_mod_total})")

    if args.output:
        write_boundaries_csv(boundaries, str(args.output))
    else:
        print_boundaries_table(boundaries)


if __name__ == "__main__":
    main()
