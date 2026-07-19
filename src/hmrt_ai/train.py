"""Training script for the binary peak picker model.

Strict data split:
  - train.csv  -> training mzML files (train/ subdir)
  - val.csv    -> validation mzML files (val/ subdir)
  - test.csv   -> NEVER touched during training
"""

import argparse
import sys
import time
import os
import csv
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from hmrt_ai.config import load_config
from hmrt_ai.csv_reader import (
    read_annotations,
    match_annotations_to_mzml,
    group_annotations_by_precursor,
    add_offset_features_to_annotations,
)
from hmrt_ai.dataset import AnchorBasedDataset
from hmrt_ai.predict import custom_collate
from hmrt_ai.mzml_reader import read_ms1_scans
from hmrt_ai.model import PeakMultiOutput, count_parameters


def _read_mzml_scan(mf_path, min_int):
    """Read MS1 scans from a single mzML file (multiprocessing worker).

    This is a module-level function so that it can be pickled and dispatched
    to a ``multiprocessing.Pool``.

    Args:
        mf_path: Path to the mzML file to read.
        min_int: Minimum intensity threshold; scans whose total intensity is
            below this value are discarded.

    Returns:
        Tuple ``(mf_path, scans)`` where ``mf_path`` is the input path echoed
        back (so the caller can re-associate results with files) and ``scans``
        is the list of MS1 scan objects returned by
        :func:`hmrt_ai.mzml_reader.read_ms1_scans`.
    """
    from hmrt_ai.mzml_reader import read_ms1_scans
    return mf_path, read_ms1_scans(mf_path, {"min_intensity": min_int})


def _evaluate(
    model: PeakMultiOutput,
    val_loader: DataLoader,
    device: torch.device,
    binary_criterion: torch.nn.Module,
    reg_criterion: torch.nn.Module,
    len_ds: int,
) -> dict:
    """Evaluate the model on a validation DataLoader and return loss/metrics.

    Runs the model in eval mode over all batches in ``val_loader``, computing
    the combined binary-classification and regression losses as well as
    confusion-matrix counts (TP/FP/TN/FN) and the mean absolute error of the
    RT offset predictions for positive samples.

    Args:
        model: The :class:`PeakMultiOutput` model to evaluate.
        val_loader: DataLoader yielding validation batches.
        device: Torch device on which to run inference.
        binary_criterion: Loss module for the binary peak/no-peak head.
        reg_criterion: Loss module for the RT-offset regression head.
        len_ds: Total number of samples in the validation dataset (used to
            normalize accumulated losses).

    Returns:
        Dict with keys ``loss``, ``binary_loss``, ``reg_loss``,
        ``accuracy``, ``precision``, ``recall``, ``f1``, ``rt_mae`` and
        the raw confusion-matrix counts ``tp``, ``fp``, ``tn``, ``fn``.
    """
    model.eval()
    total_loss = 0.0
    total_binary = 0.0
    total_reg = 0.0
    tp = fp = tn = fn = 0
    pos_rt_errs = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="  Val", ncols=80, leave=False):
            heatmap = batch["heatmap"].to(device)
            label = batch["label"].float().to(device).unsqueeze(1)
            ctx = batch["context"].to(device)

            binary_logit, rt_offset = model(heatmap, ctx)

            binary_loss = binary_criterion(binary_logit, label.squeeze(1))
            pos_mask = (label.squeeze(1) > 0.5).float()
            if pos_mask.sum() > 0:
                reg_loss = reg_criterion(rt_offset, batch["rt_offset_target"].float().to(device))
            else:
                reg_loss = torch.tensor(0.0, device=device)

            total_loss = binary_loss + 0.5 * reg_loss
            total_loss += total_loss.item() * heatmap.shape[0]
            total_binary += binary_loss.item() * heatmap.shape[0]
            total_reg += reg_loss.item() * heatmap.shape[0]

            probs = torch.sigmoid(binary_logit).cpu().numpy()
            preds = (probs >= 0.5).astype(np.float32)
            true_labels = label.squeeze(1).cpu().numpy()
            tp += np.sum((preds == 1) & (true_labels == 1))
            fp += np.sum((preds == 1) & (true_labels == 0))
            tn += np.sum((preds == 0) & (true_labels == 1))
            fn += np.sum((preds == 0) & (true_labels == 1))

            rt_offsets_np = rt_offset.cpu().numpy().flatten()
            targets_np = batch["rt_offset_target"].float().cpu().numpy().flatten()
            for p, t, lbl in zip(rt_offsets_np, targets_np, true_labels):
                if lbl > 0.5:
                    rt_tol = 120.0 / 100.0
                    err = abs(p * rt_tol - t)
                    pos_rt_errs.append(err)

    n = max(len_ds, 1)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    mae = float(np.mean(pos_rt_errs)) if pos_rt_errs else 0.0

    return {
        "loss": total_loss / n,
        "binary_loss": total_binary / n,
        "reg_loss": total_reg / n,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "rt_mae": mae,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def _print_separator(char="=", width=80):
    """Print a horizontal separator line.

    Args:
        char: Single character used to build the separator line.
            Defaults to ``"="``.
        width: Number of characters to print. Defaults to 80.

    Returns:
        None.
    """
    print(char * width)


def _print_header(title, char="=", width=80):
    """Print a titled banner surrounded by separator lines.

    A blank line is printed first, followed by a separator line, the title,
    and another separator line.

    Args:
        title: Title text to display between the separator lines.
        char: Single character used to build the separator lines.
            Defaults to ``"="``.
        width: Width of the separator lines. Defaults to 80.

    Returns:
        None.
    """
    print(f"\n{char * width}")
    print(f" {title}")
    print(f"{char * width}")


def _format_metrics(metrics, prefix=""):
    """Format a metrics dict into a single-line human-readable string.

    Args:
        metrics: Dict produced by :func:`_evaluate` (or a compatible dict)
            containing the keys ``loss``, ``binary_loss``, ``reg_loss``,
            ``accuracy``, ``f1``, ``precision``, ``recall``, ``rt_mae``,
            ``tp``, ``fp``, ``fn``.
        prefix: Optional string prepended to the formatted output (e.g.
            a label like ``"Train: "`` or ``"Val: "``).

    Returns:
        Formatted single-line string summarizing the metrics.
    """
    return (
        f"{prefix}loss={metrics['loss']:.4f} | "
        f"bin={metrics['binary_loss']:.4f} | "
        f"reg={metrics['reg_loss']:.4f} | "
        f"acc={metrics['accuracy']:.3f} | "
        f"f1={metrics['f1']:.3f} | "
        f"prec={metrics['precision']:.3f} | "
        f"rec={metrics['recall']:.3f} | "
        f"rt_mae={metrics['rt_mae']:.3f}s | "
        f"tp={metrics['tp']} fp={metrics['fp']} fn={metrics['fn']}"
    )


def _load_mzml_files_from_csv(csv_path: str, data_dir: Path) -> List[Path]:
    """Read a CSV file and resolve all referenced mzML files.

    mzML files are looked up directly inside *data_dir* (e.g. the ``train/``
    or ``val/`` split directory).  Falls back to ``data_dir.parent / "rawdata"``
    if a file is not found.

    Args:
        csv_path: Path to the CSV manifest whose ``File Path`` column lists
            mzML files (by full path or basename).
        data_dir: Directory in which to look for the mzML files first
            (typically the split directory, e.g. ``data/train``).

    Returns:
        Sorted list of :class:`pathlib.Path` objects for every mzML file that
        was successfully located. Files that cannot be found trigger a warning
        and are omitted from the list.
    """
    mzml_names = set()
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            fp = row.get("File Path", "")
            if fp and fp.endswith(".mzML"):
                fname = Path(fp).name
                mzml_names.add(fname)

    rawdata_dir = data_dir.parent / "rawdata"
    resolved = []
    for fname in sorted(mzml_names):
        found = None
        direct = data_dir / fname
        if direct.exists():
            found = direct
        if not found:
            rawdata = rawdata_dir / fname
            if rawdata.exists():
                found = rawdata
        if found:
            resolved.append(found)
        else:
            print(f"  WARNING: {fname} not found under {data_dir}/ or {rawdata_dir}/")
    return sorted(resolved)


def _build_dataset(
    csv_path: str,
    data_dir: Path,
    config: dict,
    min_int: float,
    num_workers: int = 8,
) -> Tuple[AnchorBasedDataset, int]:
    """Build an AnchorBasedDataset from a single CSV's replicates.

    Loads all mzML files referenced by *csv_path* (via
    :func:`_load_mzml_files_from_csv`), reads their MS1 scans in parallel,
    then reads peak annotations, matches them to the mzML files, groups by
    precursor, and enriches them with RT-offset features before constructing
    an :class:`AnchorBasedDataset`.

    Args:
        csv_path: Path to the CSV manifest describing the peak annotations.
        data_dir: Directory containing the mzML files for this split.
        config: Configuration dict. Updated in place with the keys
            ``annotations`` and ``precursor_groups``.
        min_int: Minimum intensity threshold used when reading MS1 scans.
        num_workers: Number of worker processes for parallel mzML reading.
            Defaults to 8.

    Returns:
        Tuple ``(dataset, total_scans)`` where ``dataset`` is the built
        :class:`AnchorBasedDataset` and ``total_scans`` is the total number
        of MS1 scans loaded across all mzML files.

    Raises:
        FileNotFoundError: If no mzML files can be resolved for *csv_path*.
    """
    mzml_files = _load_mzml_files_from_csv(csv_path, data_dir)
    if not mzml_files:
        raise FileNotFoundError(f"No mzML files found for CSV: {csv_path}")

    print(f"  Loading {len(mzml_files)} mzML files from {csv_path}...")
    total_size = sum(os.path.getsize(mf) for mf in mzml_files) / (1024**3)
    print(f"  Data size: {total_size:.2f} GB")

    worker_args = [(Path(mf), min_int) for mf in mzml_files]
    ctx = mp.get_context('forkserver')
    with ctx.Pool(processes=num_workers) as pool:
        results = list(tqdm(
            pool.imap_unordered(_read_mzml_scan, worker_args),
            total=len(worker_args),
            desc="  Loading mzML",
            unit="file",
            ncols=80,
        ))

    mzml_scans = {}
    total_scans = 0
    for mf_path, scans in results:
        mzml_scans[mf_path] = scans
        total_scans += len(scans)
    print(f"  Loaded {total_scans:,} MS1 scans")

    annotations = read_annotations(csv_path, config)
    ann_by_file = match_annotations_to_mzml(annotations, [str(f) for f in mzml_files])
    precursor_groups = group_annotations_by_precursor(annotations)
    annotations_with_offsets = add_offset_features_to_annotations(annotations, precursor_groups)
    ann_by_file = match_annotations_to_mzml(annotations_with_offsets, [str(f) for f in mzml_files])
    config["annotations"] = ann_by_file
    config["precursor_groups"] = precursor_groups

    dataset = AnchorBasedDataset(
        file_scans=mzml_scans,
        precursor_groups=precursor_groups,
        config=config,
        negative_ratio=config.get("negative_ratio", 3),
        rt_jitter=config.get("rt_jitter", 10.0),
        num_rt_jitter=config.get("num_rt_jitter", 2),
        mz_jitter=config.get("mz_jitter", 0.05),
        num_mz_jitter=config.get("num_mz_jitter", 2),
    )
    return dataset, total_scans


def train(
    config: dict,
    args: argparse.Namespace,
    train_csv: str,
    val_csv: str,
    data_dir: Path,
    val_dir: Path,
    output_path: str = "model.pt",
):
    """Train the model with a strict train/val CSV split.

    Builds train and validation datasets, constructs the
    :class:`PeakMultiOutput` model, and runs the training loop with
    early stopping, top-K checkpointing, and final validation evaluation.

    Args:
        config: Configuration dict. May be mutated to add ``max_rt_sec``,
            ``annotations``, and ``precursor_groups`` keys.
        args: Parsed CLI namespace. Expected attributes: ``no_cuda``,
            ``batch_size``, ``lr``, ``epochs``, ``patience``.
        train_csv: Path to the training CSV manifest.
        val_csv: Path to the validation CSV manifest.
        data_dir: Directory containing training mzML files.
        val_dir: Directory containing validation mzML files.
        output_path: Path to save the best model checkpoint. Defaults to
            ``"model.pt"``.

    Returns:
        None.
    """
    _print_header("HISTONE PEAK AI - TRAINING")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"Train data dir: {data_dir}")
    print(f"Val data dir: {val_dir}")
    print(f"Train CSV: {train_csv}")
    print(f"Val CSV: {val_csv}")
    print(f"Output: {output_path}")

    min_int = config.get("min_intensity", 1000.0)

    # Build train dataset
    print(f"\n{'─'*40}")
    print("Building TRAIN dataset")
    print(f"{'─'*40}")
    train_ds, train_scans = _build_dataset(train_csv, data_dir, config, min_int)
    train_annotations = config["annotations"]
    train_precursor_groups = config["precursor_groups"]
    print(f"  Train samples: {len(train_ds):,} (baseline={train_ds.n_baseline_samples:,}, modified={train_ds.n_modified_samples:,})")

    # Build val dataset
    print(f"\n{'─'*40}")
    print("Building VAL dataset")
    print(f"{'─'*40}")
    val_ds, val_scans = _build_dataset(val_csv, val_dir, config, min_int)
    print(f"  Val samples: {len(val_ds):,} (baseline={val_ds.n_baseline_samples:,}, modified={val_ds.n_modified_samples:,})")

    # Compute max RT from train scans
    config['max_rt_sec'] = max(
        s.retention_time_sec for s_list in
        [train_ds.file_scans[k] for k in train_ds.file_scans] for s in s_list
    ) * 1.1
    # Use train's max_rt_sec for val too (val should not influence config)
    train_ds.max_rt_sec = config['max_rt_sec']
    val_ds.max_rt_sec = config['max_rt_sec']

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    print(f"GPU: {device}")

    model = PeakMultiOutput(
        num_mz_bins=config.get("mz_bins", 200),
        num_rt_bins=config.get("rt_bins", 180),
        hidden_dim=config.get("hidden_dim", 16),
        dropout=config.get("dropout", 0.3),
    )
    model = model.to(device)
    print(f"Parameters: {count_parameters(model):,}")

    num_dl_workers = min(16, os.cpu_count() or 1)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=num_dl_workers, pin_memory=device.type == "cuda", collate_fn=custom_collate,
        prefetch_factor=2 if num_dl_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=num_dl_workers, pin_memory=device.type == "cuda", collate_fn=custom_collate,
        prefetch_factor=2 if num_dl_workers > 0 else None,
    )

    train_labels = [train_ds[i]["label"].item() for i in range(len(train_ds))]
    train_positive = sum(1 for l in train_labels if l > 0.5)
    train_negative = len(train_labels) - train_positive
    print(f"Train labels: {train_positive:,} pos | {train_negative:,} neg")

    pos_weight = torch.tensor([train_negative / max(train_positive, 1)], device=device)
    binary_criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    reg_criterion = torch.nn.HuberLoss(delta=1.0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    patience = args.patience
    patience_counter = 0
    start_time = time.time()
    best_models: List[tuple] = []
    top_k = 3

    print(f"\n{'─'*80}")
    print(f"Training: {args.epochs} epochs | batch={args.batch_size} | lr={args.lr} | patience={patience}")
    print(f"{'─'*80}\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_binary = 0.0
        train_reg = 0.0
        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{args.epochs}",
            ncols=80,
            leave=False,
            disable=False,
        )
        for batch_idx, batch in enumerate(progress_bar, 1):
            heatmap = batch["heatmap"].to(device)
            label = batch["label"].float().to(device).unsqueeze(1)
            ctx = batch["context"].to(device)

            optimizer.zero_grad()
            binary_logit, rt_offset = model(heatmap, ctx)

            binary_loss = binary_criterion(binary_logit, label.squeeze(1))
            pos_mask = (label.squeeze(1) > 0.5).float()
            if pos_mask.sum() > 0:
                reg_loss = reg_criterion(rt_offset, batch["rt_offset_target"].float().to(device))
            else:
                reg_loss = torch.tensor(0.0, device=device)

            total_loss = binary_loss + 0.5 * reg_loss
            total_loss.backward()
            optimizer.step()

            bs = heatmap.shape[0]
            train_loss += total_loss.item() * bs
            train_binary += binary_loss.item() * bs
            train_reg += reg_loss.item() * bs

            progress_bar.set_postfix({
                "loss": f"{total_loss.item():.4f}",
                "bin": f"{binary_loss.item():.4f}",
                "reg": f"{reg_loss.item():.4f}",
            })

        train_loss /= len(train_ds)
        train_binary /= len(train_ds)
        train_reg /= len(train_ds)

        val_metrics = _evaluate(model, val_loader, device, binary_criterion, reg_criterion, len(val_ds))

        scheduler.step()

        epoch_time = time.time() - start_time
        avg_epoch_time = epoch_time / epoch
        remaining = (args.epochs - epoch) * avg_epoch_time
        eta_str = f"{remaining/60:.1f}min" if remaining > 60 else f"{remaining:.0f}s"

        print(
            f"\nEpoch {epoch:3d}/{args.epochs} | "
            f"Train: {_format_metrics({'loss': train_loss, 'binary_loss': train_binary, 'reg_loss': train_reg, 'accuracy': 0, 'f1': 0, 'precision': 0, 'recall': 0, 'rt_mae': 0, 'tp': 0, 'fp': 0, 'fn': 0})} | "
            f"Val: {_format_metrics(val_metrics)} | "
            f"Time: {epoch_time:.0f}s ({eta_str} ETA)"
        )

        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            patience_counter = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "num_mz_bins": config.get("mz_bins", 200),
                "num_rt_bins": config.get("rt_bins", 180),
                "config": config,
                "epoch": epoch,
                "val_loss": val_metrics['loss'],
            }
            torch.save(checkpoint, output_path)
            print(f"  ★ Best model saved (val_loss={val_metrics['loss']:.4f})")
            best_models.append((val_metrics['loss'], checkpoint, epoch))
            best_models.sort(key=lambda x: x[0])
            if len(best_models) > top_k:
                best_models.pop()
            for rank, (vl, ckpt, ep) in enumerate(best_models, 1):
                k_path = str(output_path).replace(".pt", f"_rank{rank}_ep{ep}.pt")
                torch.save(ckpt, k_path)
        else:
            patience_counter += 1
            if patience_counter > 0 and patience_counter % 5 == 0:
                print(f"  ⏳ No improvement for {patience_counter}/{patience} epochs")
            if patience_counter >= patience:
                print(f"\n  ✖ Early stopping at epoch {epoch} (patience={patience})")
                break

    total_time = time.time() - start_time
    print(f"\n{'═'*80}")
    print(f"Training complete: {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"Best val_loss: {best_val_loss:.4f}")
    print(f"Top-{top_k} models:")
    for rank, (vl, ckpt, ep) in enumerate(best_models, 1):
        print(f"  Rank {rank}: epoch={ep}, val_loss={vl:.6f}")

    # Final evaluation: load each top-k model and evaluate on val set
    print(f"\n{'═'*80}")
    print(f"Final evaluation of Top-{top_k} models on VALIDATION set")
    print(f"{'═'*80}")
    for rank, (vl, ckpt, ep) in enumerate(best_models, 1):
        model.load_state_dict(ckpt["model_state_dict"])
        metrics = _evaluate(model, val_loader, device, binary_criterion, reg_criterion, len(val_ds))
        print(f"  Rank {rank} (epoch {ep}): {_format_metrics(metrics)}")

    # Save summary
    k_path = str(output_path).replace(".pt", "_topk_summary.txt")
    with open(k_path, "w") as f:
        f.write("Top-K Best Models by Validation Loss\n")
        f.write("=" * 50 + "\n")
        for rank, (vl, ckpt, ep) in enumerate(best_models, 1):
            f.write(f"Rank {rank}: epoch={ep}, val_loss={vl:.6f}, file={str(output_path).replace('.pt', f'_rank{rank}_ep{ep}.pt')}\n")
        f.write(f"\nLatest best: {output_path}\n")
    print(f"\nTop-{top_k} summary: {k_path}")
    print(f"{'═'*80}\n")


def main():
    """CLI entry point for the training script.

    Parses command-line arguments describing the data directories, CSV
    manifests, output path, and training hyperparameters, then delegates to
    :func:`run_training`.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description="Train the peak picker model")
    parser.add_argument("--train-dir", required=True, help="Directory containing the mzML files for this split (e.g. data/train/)")
    parser.add_argument("--train-csv", required=True, help="Train CSV file")
    parser.add_argument("--val-csv", default=None, help="Val CSV file. If not given, inferred from train CSV name by replacing 'train' with 'val'.")
    parser.add_argument("--val-dir", default=None, help="Directory containing val mzML files (e.g. data/val/). If not given, inferred as the 'val/' sibling of --train-dir.")
    parser.add_argument("-o", "--output", default="model.pt", help="Path to save model (default: model.pt)")
    parser.add_argument("-c", "--config", default=None, help="Config YAML path")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()
    run_training(args)


def run_training(args: argparse.Namespace) -> None:
    """Run the full training pipeline from parsed CLI args.

    Loads (or initializes) the configuration, infers validation CSV and
    directory paths when not explicitly provided, populates default config
    values, validates that the expected inputs exist, and finally calls
    :func:`train`.

    Args:
        args: Parsed CLI namespace. Expected attributes: ``config``,
            ``train_dir``, ``train_csv``, ``val_csv``, ``val_dir``,
            ``output``.

    Returns:
        None.
    """
    from pathlib import Path
    import os

    config = load_config(args.config) if args.config else {}
    config["max_rt_sec"] = 3600.0
    config["annotations"] = {}
    config.setdefault("mz_bins", 200)
    config.setdefault("rt_bins", 180)
    config.setdefault("min_intensity", 1000.0)
    config.setdefault("hidden_dim", 16)
    config.setdefault("dropout", 0.3)

    data_dir = Path(args.train_dir)
    train_csv = str(args.train_csv)

    if args.val_csv:
        val_csv = str(args.val_csv)
    else:
        train_csv_path = Path(train_csv)
        stem = train_csv_path.stem
        if "train" in stem:
            val_stem = stem.replace("train", "val")
            val_name = train_csv_path.name.replace(stem, val_stem)
        else:
            val_name = stem + "_val" + train_csv_path.suffix
        val_csv = str(train_csv_path.parent / val_name)
        if not Path(val_csv).exists():
            print(f"ERROR: Val CSV not found at {val_csv}. Use --val-csv to specify.")
            sys.exit(1)

    if args.val_dir:
        val_dir = Path(args.val_dir)
    else:
        val_dir = data_dir.parent / "val"
    if not val_dir.is_dir():
        print(f"ERROR: Val data directory not found: {val_dir}. Use --val-dir to specify.")
        sys.exit(1)

    print(f"Train CSV: {train_csv}")
    print(f"Val CSV: {val_csv}")
    print(f"Train data dir: {data_dir}")
    print(f"Val data dir: {val_dir}")

    output_path = str(args.output)
    train(config, args, train_csv, val_csv, data_dir, val_dir, output_path=output_path)


if __name__ == "__main__":
    main()
