"""Prediction/peak detection using the trained model."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import default_collate
from tqdm import tqdm

from .csv_reader import AnnotatedPrecursor, read_annotations, match_annotations_to_mzml
from .mzml_reader import read_ms1_scans
from .model import PeakMultiOutput, count_parameters


def custom_collate(batch: list) -> dict:
    """Collate a batch of samples, separating tensor and non-tensor fields.

    Tensor fields (``heatmap``, ``label``, ``aux``, ``context``,
    ``rt_offset_target``) are merged using
    :func:`torch.utils.data.default_collate`, while non-tensor fields
    (``file_path``, ``annotation_idx``, ``sample_type``) are collected into
    flat Python lists.

    Args:
        batch: A list of sample dictionaries, where each dictionary may
            contain tensor and non-tensor fields.

    Returns:
        A dictionary mapping each field name to its collated value. Tensor
        fields are batched tensors; non-tensor fields are lists.
    """
    # Separate tensor and non-tensor fields
    tensor_keys = ["heatmap", "label", "aux", "context", "rt_offset_target"]
    non_tensor_keys = ["file_path", "annotation_idx", "sample_type"]
    
    result = {}
    for k in tensor_keys:
        if batch[0].get(k) is not None:
            result[k] = default_collate([b[k] for b in batch if b.get(k) is not None])
    
    for k in non_tensor_keys:
        result[k] = [b[k] for b in batch]
    
    return result


def load_model(model_path: Path, device: torch.device) -> Tuple[PeakMultiOutput, dict]:
    """Load a trained ``PeakMultiOutput`` model and its config from a checkpoint.

    The checkpoint is expected to contain the model state dict and, optionally,
    a ``config`` dict plus architecture metadata (``num_mz_bins``,
    ``num_rt_bins``). The returned model is moved to ``device`` and set to
    evaluation mode.

    Args:
        model_path: Path to the checkpoint file produced during training.
        device: The torch device on which to load the model.

    Returns:
        A tuple ``(model, config)`` where ``model`` is the loaded
        :class:`PeakMultiOutput` in eval mode and ``config`` is the
        configuration dictionary extracted from the checkpoint (may be empty).
    """
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})

    model = PeakMultiOutput(
        num_mz_bins=checkpoint.get("num_mz_bins", config.get("mz_bins", 200)),
        num_rt_bins=checkpoint.get("num_rt_bins", config.get("rt_bins", 100)),
        hidden_dim=config.get("hidden_dim", 16),
        dropout=config.get("dropout", 0.3),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, config


@torch.no_grad()
def detect_peaks(
    model: PeakMultiOutput,
    ms1_scans,
    annotations: List[AnnotatedPrecursor],
    config: dict,
    threshold: float = 0.3,
    precursor_groups: Optional[Dict] = None,
) -> List[Tuple[AnnotatedPrecursor, float, float]]:
    """Detect peaks for each annotation using the trained model.
    
    Uses AnchorBasedDataset with precursor groups for multi-variant detection.
    For each precursor, model learns to detect both unmodified (anchor) and 
    modified variants using context features.

    Args:
        model: The trained :class:`PeakMultiOutput` model, already in eval
            mode and on the desired device.
        ms1_scans: An iterable of MS1 scan objects read from an mzML file.
        annotations: A list of :class:`AnnotatedPrecursor` objects describing
            the precursors to score.
        config: A configuration dictionary controlling dataset construction
            (e.g. ``mz_bins``, ``rt_bins``, ``max_rt_sec``).
        threshold: Minimum predicted probability for a detection to be kept.
            Defaults to ``0.3``.
        precursor_groups: A mapping from file path to grouped precursor
            annotations. Must be provided; if ``None`` a ``ValueError`` is
            raised.

    Returns:
        A list of ``(annotation, score, rt_offset_seconds)`` tuples for all
        detections with ``score >= threshold``, sorted by score descending.
    """
    from .dataset import AnchorBasedDataset
    from torch.utils.data import DataLoader

    device = next(model.parameters()).device

    # Get file path from config or first annotation
    if precursor_groups:
        file_path = list(precursor_groups.keys())[0]
        ds = AnchorBasedDataset(
            file_scans={file_path: ms1_scans},
            precursor_groups={file_path: precursor_groups[file_path]},
            config=config,
            negative_ratio=0,  # Only score the annotations
            rt_jitter=0.0,
            num_rt_jitter=0,
            mz_jitter=0.0,
            num_mz_jitter=0,
        )
    else:
        raise ValueError("precursor_groups is required for detection")

    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=custom_collate)
    results = []

    for batch in tqdm(loader, desc="Detecting peaks", ncols=80, leave=True):
        heatmap = batch["heatmap"].to(device)
        ctx = batch["context"].to(device)
        binary_logit, rt_offset = model(heatmap, ctx)
        probs = torch.sigmoid(binary_logit).cpu().numpy()
        
        # RT offset prediction
        rt_offsets = rt_offset.cpu().numpy()
        rt_tol = ds.rt_patch_sec * 2.0 / ds.num_rt_bins
        rt_pred_sec = rt_offsets * rt_tol
        
        for prob, ann, rt_pred in zip(probs, batch.get("annotation_idx", []), rt_pred_sec):
            if prob >= threshold:
                results.append((ann, float(prob), float(rt_pred)))

    # Sort by score descending
    results.sort(key=lambda x: x[1], reverse=True)
    return results


def write_skyline_csv(results: list, output_path: str):
    """Write prediction results to a Skyline-compatible CSV file.

    Each result row contains peptide, modification, precursor m/z, charge,
    retention-time window bounds, score, and predicted peak m/z and RT.

    Args:
        results: A list of ``(AnnotatedPrecursor, score, rt_offset)``
            tuples, as produced by :func:`detect_peaks`.
        output_path: Path of the CSV file to write.

    Returns:
        ``None``. The file is written to disk and a confirmation message is
        printed.
    """
    from .csv_reader import AnnotatedPrecursor
    from datetime import datetime

    with open(output_path, "w") as f:
        f.write(
            "Peptide,Modification,Precursor m/z,Charge,RT_window_start(s),"
            "RT_window_end(s),Score,Peak_m/z,Peak_RT(s)\n"
        )
        for ann, score, prob in results:
            rt_range = ann.rt_window
            rt_width = (rt_range[1] - rt_range[0]) / 2.0 if rt_range else 30.0
            rt_start = max(0, ann.retention_time_sec - rt_width)
            rt_end = ann.retention_time_sec + rt_width
            f.write(
                f"{ann.peptide},{ann.modification},{ann.precursor_mz:.4f},"
                f"{ann.charge},{rt_start:.1f},{rt_end:.1f},"
                f"{score:.4f},{ann.precursor_mz:.4f},{ann.retention_time_sec:.1f}\n"
            )

    print(f"Wrote {len(results)} peaks to {output_path}")


def write_skyline_json(results: list, output_path: str):
    """Write prediction results to a Skyline-compatible JSON file.

    The output is a JSON object with a single ``"predictions"`` key holding a
    list of prediction dictionaries (peptide, modification, precursor m/z,
    charge, RT window, score, peak m/z, peak RT).

    Args:
        results: A list of ``(AnnotatedPrecursor, score, rt_offset)``
            tuples, as produced by :func:`detect_peaks`.
        output_path: Path of the JSON file to write.

    Returns:
        ``None``. The file is written to disk and a confirmation message is
        printed.
    """
    import json

    predictions = []
    for ann, score, prob in results:
        rt_range = ann.rt_window
        rt_width = (rt_range[1] - rt_range[0]) / 2.0 if rt_range else 30.0
        rt_start = max(0, ann.retention_time_sec - rt_width)
        rt_end = ann.retention_time_sec + rt_width
        predictions.append({
            "peptide": ann.peptide,
            "modification": ann.modification,
            "precursor_mz": round(float(ann.precursor_mz), 4),
            "charge": int(ann.charge),
            "rt_window_start": round(float(rt_start), 1),
            "rt_window_end": round(float(rt_end), 1),
            "score": round(float(score), 4),
            "peak_mz": round(float(ann.precursor_mz), 4),
            "peak_rt": round(float(ann.retention_time_sec), 1),
        })

    with open(output_path, "w") as f:
        json.dump({"predictions": predictions}, f, indent=2)

    print(f"Wrote {len(results)} peaks to {output_path}")


def write_skyline_tsv(results: list, output_path: str):
    """Write prediction results to a Skyline-compatible TSV file.

    Tab-separated columns mirror the CSV writer: peptide, modification,
    precursor m/z, charge, RT window bounds, score, peak m/z, and peak RT.

    Args:
        results: A list of ``(AnnotatedPrecursor, score, rt_offset)``
            tuples, as produced by :func:`detect_peaks`.
        output_path: Path of the TSV file to write.

    Returns:
        ``None``. The file is written to disk and a confirmation message is
        printed.
    """
    with open(output_path, "w") as f:
        f.write(
            "Peptide\tModification\tPrecursor m/z\tCharge\t"
            "RT_window_start(s)\tRT_window_end(s)\tScore\t"
            "Peak m/z\tPeak RT(s)\n"
        )
        for ann, score, prob in results:
            rt_range = ann.rt_window
            rt_width = (rt_range[1] - rt_range[0]) / 2.0 if rt_range else 30.0
            rt_start = max(0, ann.retention_time_sec - rt_width)
            rt_end = ann.retention_time_sec + rt_width
            f.write(
                f"{ann.peptide}\t{ann.modification}\t{ann.precursor_mz:.4f}\t"
                f"{ann.charge}\t{rt_start:.1f}\t{rt_end:.1f}\t"
                f"{score:.4f}\t{ann.precursor_mz:.4f}\t{ann.retention_time_sec:.1f}\n"
            )

    print(f"Wrote {len(results)} peaks to {output_path}")


def print_skyline_table(results: list):
    """Print prediction results to stdout as a formatted table.

    Columns include peptide, modification, precursor m/z, charge, retention
    time, and score, followed by a total peak count.

    Args:
        results: A list of ``(AnnotatedPrecursor, score, rt_offset)``
            tuples, as produced by :func:`detect_peaks`.

    Returns:
        ``None``. The table is printed to standard output.
    """
    print(f"\n{'Peptide':<15} {'Mod':<12} {'Precursor m/z':>12} {'Charge':>6} "
          f"{'RT (s)':>8} {'Score':>8}")
    print("-" * 70)
    for ann, score, prob in results:
        print(f"{ann.peptide:<15} {ann.modification:<12} {ann.precursor_mz:>12.4f} "
              f"{ann.charge:>6} {ann.retention_time_sec:>8.1f} {score:>8.4f}")
    print(f"\nTotal: {len(results)} peaks detected")


def predict_single_file(
    mzml_file: str,
    model_path: str,
    csv_file: str,
    config_file: str,
    threshold: float = 0.3,
    output_format: str = "csv",
    output_path: Optional[str] = None,
):
    """Run peak detection on a single mzML file and write or print results.

    Loads the model, annotations, and MS1 scans, runs :func:`detect_peaks`,
    then either writes the results to a file (CSV/TSV/JSON chosen by the
    output path extension) or prints them as a table when no output path is
    given.

    Args:
        mzml_file: Path to the input mzML file.
        model_path: Path to the trained model checkpoint.
        csv_file: Path to the annotation CSV file.
        config_file: Path to the YAML/JSON config file.
        threshold: Minimum detection probability. Defaults to ``0.3``.
        output_format: Desired output format identifier (``"csv"``, ``"tsv"``,
            ``"json"``). Currently the actual format is inferred from the
            ``output_path`` extension.
        output_path: Destination file path. If ``None``, results are printed
            to stdout instead of being written.

    Returns:
        A list of detection result tuples as produced by
        :func:`detect_peaks`.
    """
    from .config import load_config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    config = load_config(config_file)
    config["max_rt_sec"] = 3600.0

    print(f"Loading model: {model_path}")
    model, loaded_config = load_model(Path(model_path), device)
    print(f"Model: {count_parameters(model):,} params")

    print(f"Loading annotations: {csv_file}")
    annotations = read_annotations(csv_file, config)
    print(f"  Loaded {len(annotations)} light-only annotations")

    print(f"Loading mzML: {mzml_file}")
    ms1_scans = read_ms1_scans(Path(mzml_file), config)
    print(f"  Loaded {len(ms1_scans)} MS1 scans")

    config["max_rt_sec"] = max(s.retention_time_sec for s in ms1_scans) * 1.1

    print(f"\nDetecting peaks (threshold={threshold})...")
    results = detect_peaks(model, ms1_scans, annotations, config, threshold=threshold)
    print(f"  Found {len(results)} peaks above threshold {threshold}")

    if output_path:
        ext = Path(output_path).suffix.lower()
        if ext == ".json":
            write_skyline_json(results, output_path)
        elif ext == ".tsv":
            write_skyline_tsv(results, output_path)
        else:
            write_skyline_csv(results, output_path)
    else:
        print_skyline_table(results)

    return results


def run_prediction(args) -> None:
    """Run the prediction pipeline from parsed CLI arguments.

    Loads configuration, annotations (grouped and enriched with offset
    features), and MS1 scans, loads the trained model, runs
    :func:`detect_peaks`, then writes results to a file (CSV/TSV/JSON
    inferred from the ``--output`` extension) or prints them when no output
    path is supplied.

    Args:
        args: A namespace/argparse object exposing ``config`` (optional),
            ``csv`` (optional, required for annotation-based prediction),
            ``input`` (mzML path), ``model`` (checkpoint path),
            ``threshold`` (float), and ``output`` (optional output path).

    Returns:
        ``None``. Results are written to disk or printed to stdout.
    """
    from pathlib import Path
    from .config import load_config
    from .csv_reader import read_annotations, group_annotations_by_precursor, add_offset_features_to_annotations
    from .mzml_reader import read_ms1_scans
    
    config = load_config(args.config) if hasattr(args, 'config') and args.config else {}
    config["max_rt_sec"] = 3600.0
    
    csv_file = str(args.csv) if hasattr(args, 'csv') and args.csv else None
    if csv_file is None:
        print("ERROR: --csv is required for annotation-based prediction.")
        sys.exit(1)
    annotations = read_annotations(csv_file, config)
    precursor_groups = group_annotations_by_precursor(annotations)
    annotations_with_offsets = add_offset_features_to_annotations(annotations, precursor_groups)
    
    mzml_file = str(args.input)
    ms1_scans = read_ms1_scans(Path(mzml_file), config)
    config["max_rt_sec"] = max(s.retention_time_sec for s in ms1_scans) * 1.1
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, loaded_config = load_model(args.model, device)
    
    results = detect_peaks(model, ms1_scans, annotations_with_offsets, config, 
                          threshold=args.threshold, precursor_groups=precursor_groups)
    print(f"Found {len(results)} peaks above threshold {args.threshold}")
    
    if args.output:
        ext = Path(args.output).suffix.lower()
        if ext == ".json":
            write_skyline_json(results, str(args.output))
        elif ext == ".tsv":
            write_skyline_tsv(results, str(args.output))
        else:
            write_skyline_csv(results, str(args.output))
    else:
        print_skyline_table(results)


if __name__ == "__main__":
    main()
