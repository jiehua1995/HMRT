"""Configuration loading and defaults."""

import pathlib
from typing import Any, Dict, Optional

import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "light_only": True,
    "isotope_label_type": "light",
    "mz_tolerance_ppm": 10.0,
    "rt_window_sec": 120.0,
    "mz_bins": 200,
    "rt_bins": 100,
    "mz_range": [70.0, 2000.0],
    "min_intensity": 1000.0,
    "min_charge": 1,
    "max_charge": 6,
    "min_mods": 1,
    "max_mods": 3,
    "mod_types": [
        "Acetyl",
        "Carbamidomethyl",
        "Glu->Ketodehydro",
        "Gln->Pyro-Glu",
        "Glycyl",
        "Methyl",
        "Oxidation",
        "Phospho",
        "Propionyl",
        "Unimod:N-Ethylamide",
        "Unimod:Amidated",
        "Unimod:Glu->isoGlu",
    ],
    "train_val_split": 0.2,
    "epochs": 50,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "hidden_dim": 16,
    "num_layers": 3,
    "dropout": 0.5,
    "class_weights": None,
    "output_format": "skyline",
    "save_intermediate": False,
    "rt_patch_sec": 60.0,
    "mz_patch_da": 2.0,
    "negative_ratio": 3,
    "rt_jitter": 10.0,
    "num_rt_jitter": 2,
    "mz_jitter": 0.05,
    "num_mz_jitter": 2,
}


def load_config(path: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    """Load configuration from a YAML file, falling back to built-in defaults.

    Starts with a copy of ``DEFAULT_CONFIG``. If ``path`` is provided and the
    file exists, the YAML contents are read and merged on top of the defaults,
    so any keys present in the file override the corresponding default values.

    Args:
        path: Optional path to a YAML configuration file. If ``None`` or the
            file does not exist, only the default configuration is returned.

    Returns:
        A dictionary containing the resolved configuration, with user-provided
        values (if any) overriding the defaults.
    """
    config = dict(DEFAULT_CONFIG)
    if path is not None and path.exists():
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
            config.update(user_cfg)
    return config


def save_config(config: Dict[str, Any], path: pathlib.Path) -> None:
    """Save a configuration dictionary to a YAML file.

    Args:
        config: The configuration dictionary to serialize.
        path: Destination file path where the YAML content will be written.

    Returns:
        None.
    """
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
