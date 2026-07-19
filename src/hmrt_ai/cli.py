"""CLI entry point for histone-peak-ai."""

import argparse
import sys
from pathlib import Path

from . import __version__


def main() -> None:
    """Run the histone-peak-ai command-line interface.

    Parses command-line arguments and dispatches to the appropriate
    subcommand handler. Supports three subcommands:

        - ``train``: Train the 2D peak picker model on annotated mzML data.
        - ``predict``: Detect histone peaks from mzML files without
          requiring CSV annotations.
        - ``evaluate-boundaries``: Evaluate a trained model on an annotated
          CSV split (validation or test) and extract peak boundaries for
          ground-truth comparison.

    Each subcommand exposes its own set of options (data paths, model path,
    hyperparameters, and EIC extraction parameters), which are forwarded to
    the corresponding runner function.

    Args:
        None: Arguments are read from ``sys.argv`` via ``argparse``.

    Returns:
        None: This function does not return a value. It either executes the
        requested subcommand handler or, for an unrecognized command, prints
        the help message and exits with status code 1.

    Raises:
        SystemExit: If no valid subcommand is provided (via ``argparse``
            ``required=True``) or if an unrecognized command is given
            (explicit ``sys.exit(1)``).
    """
    parser = argparse.ArgumentParser(
        prog="histone-peak-ai",
        description="PyTorch 2D peak picker for histone PTM LC-MS/MS",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- train subcommand ---
    train_p = subparsers.add_parser("train", help="Train the 2D peak picker model")
    train_p.add_argument(
        "--train-dir", type=Path, required=True,
        help="Directory containing mzML files for the train split (e.g. data/train/)"
    )
    train_p.add_argument(
        "--train-csv", type=Path, required=True,
        help="Train CSV file"
    )
    train_p.add_argument(
        "--val-csv", type=Path, default=None,
        help="Validation CSV. If not given, inferred from train CSV path."
    )
    train_p.add_argument(
        "--val-dir", type=Path, default=None,
        help="Directory containing val mzML files (e.g. data/val/). "
             "If not given, inferred as the 'val/' sibling of --train-dir."
    )
    train_p.add_argument(
        "-o", "--output", type=Path, default=Path("model.pt"),
        help="Path to save the trained model (default: model.pt)"
    )
    train_p.add_argument(
        "-c", "--config", type=Path, default=None,
        help="Path to config.yaml"
    )
    train_p.add_argument(
        "--epochs", type=int, default=100, help="Maximum number of training epochs (default: 100)"
    )
    train_p.add_argument(
        "--batch-size", type=int, default=32, help="Training batch size (default: 32)"
    )
    train_p.add_argument(
        "--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)"
    )
    train_p.add_argument(
        "--patience", type=int, default=15,
        help="Early stopping patience (default: 15)"
    )
    train_p.add_argument(
        "--no-cuda", action="store_true",
        help="Force CPU even if CUDA is available"
    )

    # --- predict subcommand ---
    pred_p = subparsers.add_parser(
        "predict",
        help="Detect histone peaks from mzML files (no CSV annotation needed)"
    )
    pred_p.add_argument(
        "-i", "--input", type=Path, required=True,
        help="Input .mzML file or directory of .mzML files"
    )
    pred_p.add_argument(
        "-m", "--model", type=Path, default=Path("model.pt"),
        help="Path to trained model (default: model.pt)"
    )
    pred_p.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output CSV path (default: print to stdout)"
    )
    pred_p.add_argument(
        "-c", "--config", type=Path, default=None,
        help="Config YAML path"
    )
    pred_p.add_argument(
        "--threshold", type=float, default=0.5,
        help="Model probability threshold (default: 0.5)"
    )
    pred_p.add_argument(
        "--threshold-ratio", type=float, default=0.05,
        help="EIC intensity ratio for peak start/end (default: 0.05 = 5%%)"
    )
    pred_p.add_argument(
        "--mz-tol-ppm", type=float, default=10.0,
        help="m/z tolerance for EIC extraction (default: 10 ppm)"
    )
    pred_p.add_argument(
        "--rt-window", type=float, default=120.0,
        help="RT window for EIC extraction in seconds (default: 120)"
    )
    pred_p.add_argument(
        "--no-cuda", action="store_true",
        help="Force CPU"
    )

    # --- evaluate-boundaries subcommand ---
    eval_p = subparsers.add_parser(
        "evaluate-boundaries",
        help="Evaluate model on a CSV split (val/test) and extract peak boundaries. "
             "Requires CSV with annotations for ground-truth comparison."
    )
    eval_p.add_argument(
        "--data-dir", type=Path, required=True,
        help="Directory containing mzML files for this split (e.g. data/val/)"
    )
    eval_p.add_argument(
        "-i", "--input", type=Path, required=True,
        help="CSV file (val or test split)"
    )
    eval_p.add_argument(
        "-m", "--model", type=Path, default=Path("model.pt"),
        help="Path to trained model (default: model.pt)"
    )
    eval_p.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output CSV path (default: print to stdout)"
    )
    eval_p.add_argument(
        "-c", "--config", type=Path, default=None,
        help="Config YAML path"
    )
    eval_p.add_argument(
        "--threshold", type=float, default=0.5,
        help="Model probability threshold (default: 0.5)"
    )
    eval_p.add_argument(
        "--threshold-ratio", type=float, default=0.05,
        help="EIC intensity ratio for peak start/end (default: 0.05 = 5%%)"
    )
    eval_p.add_argument(
        "--mz-tol-ppm", type=float, default=10.0,
        help="m/z tolerance for EIC extraction (default: 10 ppm)"
    )
    eval_p.add_argument(
        "--rt-window", type=float, default=120.0,
        help="RT window for EIC extraction in seconds (default: 120)"
    )
    eval_p.add_argument(
        "--no-cuda", action="store_true",
        help="Force CPU"
    )

    args = parser.parse_args()

    if args.command == "train":
        from .train import run_training
        run_training(args)
    elif args.command == "predict":
        from .predict_mzml import run_prediction
        run_prediction(args)
    elif args.command == "evaluate-boundaries":
        from .evaluate_boundaries import run_evaluate_boundaries
        run_evaluate_boundaries(args)
    else:
        parser.print_help()
        sys.exit(1)
