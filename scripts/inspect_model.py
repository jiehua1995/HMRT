"""Inspect a trained model checkpoint to check for overfitting / memorization.

Usage:
    uv run python scripts/inspect_model.py model.pt

Checks performed:
    1. Model architecture & parameter count
    2. Weight statistics per layer (mean, std, min, max, sparsity)
    3. Checkpoint metadata (epoch, val_loss, config)
    4. Feature importance probe: zero out heatmap vs context to see which
       input the model relies on more
    5. Random vs real input comparison: does the model output wildly
       different distributions for random noise vs structured heatmaps?
"""

import sys
from pathlib import Path

import numpy as np
import torch

from hmrt_ai.model import PeakMultiOutput, count_parameters
from hmrt_ai.predict import load_model


def print_section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def inspect_weights(model):
    print_section("WEIGHT STATISTICS")
    print(f"  {'Layer':<45} {'Shape':<20} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8} {'%zero':>6}")
    print(f"  {'-'*45} {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6}")
    total_params = 0
    total_zero = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        flat = param.detach().cpu().numpy().flatten()
        n = len(flat)
        n_zero = np.sum(np.abs(flat) < 1e-8)
        total_params += n
        total_zero += n_zero
        print(f"  {name:<45} {str(list(param.shape)):<20} {flat.mean():>8.4f} "
              f"{flat.std():>8.4f} {flat.min():>8.4f} {flat.max():>8.4f} "
              f"{100*n_zero/n:>5.1f}%")
    print(f"\n  Total: {total_params:,} params, {total_zero:,} zero "
          f"({100*total_zero/total_params:.1f}% sparse)")
    if total_zero / total_params > 0.5:
        print("  [WARNING] >50% of parameters are zero - model may be undertrained")
    all_stds = [param.detach().cpu().numpy().std() for _, param in model.named_parameters()]
    if max(all_stds) < 0.01:
        print("  [WARNING] All weight stds < 0.01 - model barely learned anything")
    if max(all_stds) > 10.0:
        print("  [WARNING] Some weight stds > 10 - possible instability")


def inspect_checkpoint(ckpt):
    print_section("CHECKPOINT METADATA")
    keys = list(ckpt.keys())
    print(f"  Keys: {keys}")
    print(f"  Epoch: {ckpt.get('epoch', '?')}")
    print(f"  Val loss: {ckpt.get('val_loss', '?')}")
    config = ckpt.get("config", {})
    print(f"  Config keys: {list(config.keys())}")
    print(f"  mz_bins={config.get('mz_bins')}, rt_bins={config.get('rt_bins')}")
    print(f"  hidden_dim={config.get('hidden_dim')}, dropout={config.get('dropout')}")
    print(f"  min_intensity={config.get('min_intensity')}")
    print(f"  max_rt_sec={config.get('max_rt_sec')}")
    if config.get("annotations"):
        print(f"  annotations: {sum(len(v) for v in config['annotations'].values())} entries")
    if config.get("precursor_groups"):
        print(f"  precursor_groups: {sum(len(v) for v in config['precursor_groups'].values())} groups")


def probe_feature_importance(model, device):
    print_section("FEATURE IMPORTANCE PROBE")
    print("  Testing: which input does the model rely on more?")
    print("  (heatmap alone vs context alone vs both vs neither)\n")

    num_mz = model.enc1[0].in_channels
    num_rt = 180
    num_mz_bins = 200

    # Simulate a realistic heatmap (log1p normalized, like training)
    heatmap_real = np.zeros((num_rt, num_mz_bins), dtype=np.float32)
    # Put a Gaussian blob in the center
    for r in range(num_rt):
        for c in range(num_mz_bins):
            dr = (r - num_rt // 2) / 10.0
            dc = (c - num_mz_bins // 2) / 15.0
            heatmap_real[r, c] = np.exp(-(dr**2 + dc**2)) * 0.8
    heatmap_real = np.log1p(heatmap_real * 1000) / np.log1p(1000)
    heatmap_real = heatmap_real.astype(np.float32)

    # Realistic context
    ctx_real = np.array([0.02, 0.003, 0.25, 0.0], dtype=np.float32)  # small mz/rt offset, me1

    # Zero heatmap
    heatmap_zero = np.zeros((num_rt, num_mz_bins), dtype=np.float32)
    # Zero context
    ctx_zero = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    combos = [
        ("Real heatmap + real ctx", heatmap_real, ctx_real),
        ("Real heatmap + zero ctx ", heatmap_real, ctx_zero),
        ("Zero heatmap + real ctx ", heatmap_zero, ctx_real),
        ("Zero heatmap + zero ctx ", heatmap_zero, ctx_zero),
        ("Random noise + real ctx  ", (np.random.rand(num_rt, num_mz_bins) * 0.3).astype(np.float32), ctx_real),
        ("Random noise + zero ctx ", (np.random.rand(num_rt, num_mz_bins) * 0.3).astype(np.float32), ctx_zero),
    ]

    print(f"  {'Scenario':<28} {'Logit':>8} {'Prob':>8} {'RT_off':>8}")
    print(f"  {'-'*28} {'-'*8} {'-'*8} {'-'*8}")
    model.eval()
    with torch.no_grad():
        for label, hm, ctx in combos:
            x = torch.from_numpy(hm).unsqueeze(0).unsqueeze(0).to(device)
            c = torch.from_numpy(ctx).unsqueeze(0).to(device)
            logit, rt_off = model(x, c)
            prob = torch.sigmoid(logit)
            print(f"  {label:<28} {logit.item():>8.3f} {prob.item():>8.3f} {rt_off.item():>8.3f}")

    print()
    print("  Interpretation:")
    print("    - If 'Zero heatmap' still gives high prob -> model ignores heatmap (bad)")
    print("    - If 'Real heatmap + zero ctx' gives high prob for ALL variants")
    print("      -> model only looks at heatmap shape, not context (overfit to shape)")
    print("    - If prob changes drastically with context -> model uses context")
    print("    - If random noise gives high prob -> model not selective enough")


def probe_context_sensitivity(model, device):
    print_section("CONTEXT SENSITIVITY")
    print("  Same heatmap, varying context - does the model distinguish variants?\n")

    num_rt = 180
    num_mz_bins = 200

    heatmap = np.zeros((num_rt, num_mz_bins), dtype=np.float32)
    for r in range(num_rt):
        for c in range(num_mz_bins):
            dr = (r - num_rt // 2) / 10.0
            dc = (c - num_mz_bins // 2) / 15.0
            heatmap[r, c] = np.exp(-(dr**2 + dc**2)) * 0.8
    heatmap = np.log1p(heatmap * 1000) / np.log1p(1000)
    heatmap = heatmap.astype(np.float32)

    contexts = [
        ("baseline (un)",    [0.0, 0.0, 0.0, 1.0]),
        ("me1 (+70)",        [0.3, 0.01, 0.5, 0.0]),
        ("me2 (+28)",        [-0.5, -0.003, 0.75, 0.0]),
        ("me3/ac (+42)",     [-0.5, -0.003, 0.25, 0.0]),
        ("ac+me1 (+42+70)",  [0.0, 0.001, 1.0, 0.0]),
        ("random ctx 1",     [0.5, 0.02, 0.3, 0.5]),
        ("random ctx 2",     [-0.8, -0.01, 0.8, 0.2]),
    ]

    print(f"  {'Variant':<22} {'mz_off':>7} {'rt_off':>7} {'mod':>5} {'base':>5} {'Logit':>8} {'Prob':>8}")
    print(f"  {'-'*22} {'-'*7} {'-'*7} {'-'*5} {'-'*5} {'-'*8} {'-'*8}")
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(heatmap).unsqueeze(0).unsqueeze(0).to(device)
        for label, ctx_vals in contexts:
            ctx = np.array(ctx_vals, dtype=np.float32)
            c = torch.from_numpy(ctx).unsqueeze(0).to(device)
            logit, rt_off = model(x, c)
            prob = torch.sigmoid(logit)
            print(f"  {label:<22} {ctx_vals[0]:>7.2f} {ctx_vals[1]:>7.3f} "
                  f"{ctx_vals[2]:>5.2f} {ctx_vals[3]:>5.1f} {logit.item():>8.3f} {prob.item():>8.3f}")

    print()
    print("  Interpretation:")
    print("    - If all probs are similar -> model ignores context (overfit to heatmap)")
    print("    - If baseline prob >> modified prob -> model learned baseline=signal (expected)")
    print("    - If random context gives similar prob -> not context-dependent enough")


def main():
    if len(sys.argv) < 2:
        print("Usage: uv run python scripts/inspect_model.py model.pt")
        sys.exit(1)

    model_path = Path(sys.argv[1])
    if not model_path.exists():
        print(f"ERROR: {model_path} not found")
        sys.exit(1)

    device = torch.device("cpu")

    print_section("MODEL INSPECTION")
    print(f"  File: {model_path}")
    print(f"  Size: {model_path.stat().st_size / 1024:.1f} KB")

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    inspect_checkpoint(ckpt)

    model, config = load_model(model_path, device)
    print(f"\n  Architecture: PeakMultiOutput")
    print(f"  Parameters: {count_parameters(model):,}")

    inspect_weights(model)
    probe_feature_importance(model, device)
    probe_context_sensitivity(model, device)

    print_section("SUMMARY")
    print(f"  Model: {count_parameters(model):,} params")
    print(f"  Epoch: {ckpt.get('epoch', '?')}, Val loss: {ckpt.get('val_loss', '?')}")
    print("\n  Run this script before & after training to compare.")
    print("  If the model gives high prob to 'zero heatmap' or 'random noise',")
    print("  it's likely overfitting / not using the heatmap meaningfully.")


if __name__ == "__main__":
    main()
