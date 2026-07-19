"""Dataset for anchor-based multi-variant peak detection.

Strategy:
  1. For each precursor group (e.g., TKQTAR), identify the unmodified (propionyl-only)
     variant as the "anchor"
  2. Generate samples where the anchor peak is the reference point
  3. For modified variants, learn the (mz_offset, rt_offset) distribution relative to anchor
  4. At inference: predict which precursor peaks exist, then use learned offset 
     distributions to predict modified variants

Each sample:
  - 2D heatmap centered on the annotation point
  - Context: [mz_offset_norm, rt_offset_norm, mod_type_code, is_baseline]
  - Label: binary (peak exists?) + RT offset target (for regression)
"""

import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset

from hmrt_ai.csv_reader import PrecursorGroup
from hmrt_ai.mzml_reader import MS1Scan, extract_rt_window


class AnchorBasedDataset(TorchDataset):
    """Dataset for anchor-based multi-variant peak detection.
    
    For each precursor group:
    - Generate positive samples at the unmodified (anchor) peak location
    - Generate samples at modified peak locations with their known offsets
    - Use context features to tell the model what modification type we're looking for
    """

    def __init__(
        self,
        file_scans: Dict[str, List[MS1Scan]],
        precursor_groups: Dict[str, List[PrecursorGroup]],
        config: Dict[str, Any],
        negative_ratio: int = 3,
        rt_jitter: float = 10.0,
        num_rt_jitter: int = 2,
        mz_jitter: float = 0.05,
        num_mz_jitter: int = 2,
    ):
        """Initialize the dataset and build all samples from precursor groups.

        Matches precursor groups to MS1 scans by normalized file base names,
        then generates positive, negative, and jittered samples for each
        annotation (baseline or modified variant).

        Args:
            file_scans: Mapping from file path to its list of MS1 scans.
            precursor_groups: Mapping from file path to its precursor groups,
                each containing a baseline annotation and modified variants.
            config: Configuration dict with keys such as ``mz_bins``,
                ``rt_bins``, ``mz_range``, ``max_rt_sec``, ``rt_patch_sec``,
                and ``mz_patch_da``.
            negative_ratio: Number of negative samples generated per positive
                sample.
            rt_jitter: Magnitude (seconds) of random retention-time jitter
                applied to jitter samples.
            num_rt_jitter: Number of RT-jittered positive samples to generate
                per annotation.
            mz_jitter: Magnitude (Daltons) of random m/z jitter applied to
                jitter samples.
            num_mz_jitter: Number of m/z-jittered positive samples to generate
                per annotation.

        Returns:
            None
        """
        self.file_scans = file_scans
        self.precursor_groups = precursor_groups
        self.config = config
        self.num_mz_bins = config.get("mz_bins", 200)
        self.num_rt_bins = config.get("rt_bins", 100)
        self.mz_range = config.get("mz_range", [70.0, 2000.0])
        self.max_rt_sec = config.get("max_rt_sec", 3600.0)
        self.rt_patch_sec = config.get("rt_patch_sec", 60.0)
        self.mz_patch_da = config.get("mz_patch_da", 2.0)
        self.rt_tol = (self.rt_patch_sec * 2) / self.num_rt_bins
        self.mz_tol = (self.mz_patch_da * 2) / self.num_mz_bins
        self.negative_ratio = negative_ratio
        self.rt_jitter = rt_jitter
        self.num_rt_jitter = num_rt_jitter
        self.mz_jitter = mz_jitter
        self.num_mz_jitter = num_mz_jitter

        self._cache: List[Dict[str, Any]] = []
        
        # Statistics for monitoring
        self.n_baseline_samples = 0
        self.n_modified_samples = 0
        self.n_negative_samples = 0

        # Build a normalized lookup: strip ALL extensions and match by base name
        # E.g. "file.mzML.pkl" -> "file", "file.raw" -> "file"
        import re
        def _strip_all_exts(path_str: str) -> str:
            p = Path(path_str)
            name = p.name
            # Remove multiple extensions like .mzML.pkl -> .pkl then .mzML
            while re.search(r'\.\w+$', name):
                name = re.sub(r'\.\w+$', '', name)
            return name
        
        file_bases = {}
        for fp in file_scans:
            base = _strip_all_exts(fp)
            file_bases[base] = fp
            file_bases[fp] = fp
            file_bases[Path(fp).stem] = fp
            file_bases[Path(fp).name] = fp
        
        for file_path, groups in self.precursor_groups.items():
            # Try to find matching key in file_scans
            matched_key = None
            
            # Build candidates from file_path
            base = _strip_all_exts(file_path)
            candidates = [
                file_path,
                base,
                Path(file_path).name,
                Path(file_path).stem,
            ]
            # Add common extension variants
            for ext in ['.raw', '.mzML', '.mzXML']:
                candidates.append(base + ext)
                candidates.append(Path(file_path).stem + ext)
            
            for candidate in candidates:
                if candidate in file_bases:
                    matched_key = file_bases[candidate]
                    break
                if candidate in file_scans:
                    matched_key = candidate
                    break
            
            # Fallback: try matching by base name
            if not matched_key:
                for fp_base, scan_key in file_bases.items():
                    if fp_base == base:
                        matched_key = scan_key
                        break
            
            if not matched_key or matched_key not in file_scans:
                continue
            ms1_scans = file_scans[matched_key]
            if not ms1_scans:
                continue
            
            for group in groups:
                # Generate sample for baseline (unmodified) peak
                if group.baseline:
                    self._make_anchor_sample(ms1_scans, group, group.baseline, is_baseline=True)
                
                # Generate samples for modified variants
                for variant in group.variants:
                    if not group.baseline or variant.modification == group.baseline.modification:
                        continue  # Skip if this IS the baseline
                    self._make_anchor_sample(ms1_scans, group, variant, is_baseline=False)

    def __len__(self) -> int:
        """Return the number of cached samples in the dataset.

        Returns:
            The total number of generated dataset entries.
        """
        return len(self._cache)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Retrieve the dataset entry at the given index.

        Args:
            idx: Index of the sample to retrieve.

        Returns:
            A dict with keys ``heatmap``, ``label``, ``aux``, ``context``,
            ``rt_offset_target``, ``file_path``, ``annotation_idx``, and
            ``sample_type``.
        """
        return self._cache[idx]

    def _make_anchor_sample(
        self, 
        scans: List[MS1Scan], 
        group: PrecursorGroup, 
        ann, 
        is_baseline: bool
    ) -> None:
        """Generate positive, negative, and jittered samples for one annotation.

        For baseline annotations, the heatmap is anchored on the unmodified
        peak location. For modified variants, the heatmap is anchored on the
        modified peak location with context features describing the expected
        offset from the baseline.

        Args:
            scans: List of MS1 scans for the file containing this annotation.
            group: Precursor group to which the annotation belongs.
            ann: The annotation (baseline or variant) to generate samples for.
                Expected to have ``retention_time_sec``, ``precursor_mz``,
                ``modification``, and ``charge`` attributes.
            is_baseline: Whether ``ann`` is the unmodified baseline variant.

        Returns:
            None. Generated entries are appended to ``self._cache``.
        """
        rt_c = ann.retention_time_sec
        mz_c = ann.precursor_mz
        
        # Context features: [mz_offset_norm, rt_offset_norm, mod_type_code, is_baseline]
        if group.baseline:
            mz_offset = mz_c - group.baseline_mz
            rt_offset = rt_c - (group.baseline_rt * 60.0)  # rt_c is seconds, baseline_rt is minutes
            mod_type_code = self._encode_mod_type(ann.modification)
            is_baseline_feat = 1.0 if is_baseline else 0.0
        else:
            mz_offset = 0.0
            rt_offset = 0.0
            mod_type_code = 0.0
            is_baseline_feat = 1.0

        # Window scans
        window = extract_rt_window(scans, rt_c, self.rt_patch_sec)
        all_rt, all_mz, all_int = self._collect_window_data(window)

        # Positive sample at annotation point
        entries = []
        entries.append(self._make_entry(
            rt_c, mz_c, 1.0, ann, 
            mz_offset=mz_offset, rt_offset=rt_offset,
            mod_type_code=mod_type_code, is_baseline_feat=is_baseline_feat,
            all_rt=all_rt, all_mz=all_mz, all_int=all_int
        ))

        # Negative samples (random RT regions) with randomized context
        neg_entries = []
        for _ in range(self.negative_ratio):
            nrt = random.uniform(0, self.max_rt_sec)
            # Randomize context for negative samples to prevent shortcut learning
            neg_mz_off = random.uniform(-10.0, 10.0)
            neg_rt_off = random.uniform(-300.0, 300.0)
            neg_mod_code = random.random() * 4.0
            neg_is_base = random.random()
            entry = self._make_entry(
                nrt, mz_c, 0.0, ann,
                mz_offset=neg_mz_off, rt_offset=neg_rt_off,
                mod_type_code=neg_mod_code, is_baseline_feat=neg_is_base,
                all_rt=all_rt, all_mz=all_mz, all_int=all_int,
                force_neg=True
            )
            if entry is not None:
                neg_entries.append(entry)
            while len(neg_entries) < self.negative_ratio:
                fallback = self._make_entry(
                    random.uniform(0, self.max_rt_sec), mz_c, 0.0, ann,
                    mz_offset=neg_mz_off, rt_offset=neg_rt_off,
                    mod_type_code=neg_mod_code, is_baseline_feat=neg_is_base,
                    all_rt=all_rt, all_mz=all_mz, all_int=all_int,
                    force_neg=True
                )
                neg_entries.append(fallback or self._make_empty_entry(
                    random.uniform(0, self.max_rt_sec), mz_c, ann,
                    mz_offset=neg_mz_off, rt_offset=neg_rt_off,
                    mod_type_code=neg_mod_code, is_baseline_feat=neg_is_base
                ))
        entries.extend(neg_entries)

        # Jitter samples
        for _ in range(self.num_rt_jitter):
            jrt = rt_c + random.uniform(-self.rt_jitter, self.rt_jitter)
            entries.append(self._make_entry(
                jrt, mz_c, 1.0, ann,
                mz_offset=mz_offset, rt_offset=rt_offset,
                mod_type_code=mod_type_code, is_baseline_feat=is_baseline_feat,
                all_rt=all_rt, all_mz=all_mz, all_int=all_int
            ))

        for _ in range(self.num_mz_jitter):
            jmz = mz_c + random.uniform(-self.mz_jitter, self.mz_jitter)
            entries.append(self._make_entry(
                rt_c, jmz, 1.0, ann,
                mz_offset=mz_offset, rt_offset=rt_offset,
                mod_type_code=mod_type_code, is_baseline_feat=is_baseline_feat,
                all_rt=all_rt, all_mz=all_mz, all_int=all_int
            ))

        self._cache.extend(entries)

        if is_baseline:
            self.n_baseline_samples += len(entries)
        else:
            self.n_modified_samples += len(entries)

    def _collect_window_data(self, window: List[MS1Scan]) -> tuple:
        """Collect all RT, m/z, and intensity arrays from a window of scans.

        Concatenates per-scan arrays into flat arrays for vectorized
        downstream processing.

        Args:
            window: List of MS1 scans within the retention-time window.

        Returns:
            A tuple ``(all_rt, all_mz, all_int)`` of concatenated numpy
            arrays for retention time (seconds), m/z (Daltons), and
            intensity. Empty arrays are returned if the window has no data.
        """
        all_rt, all_mz, all_int = [], [], []
        for s in window:
            if len(s.mz_array) == 0:
                continue
            n = len(s.mz_array)
            all_rt.append(np.full(n, s.retention_time_sec, dtype=np.float32))
            all_mz.append(s.mz_array)
            all_int.append(s.intensity_array)
        
        if all_rt:
            return (np.concatenate(all_rt), np.concatenate(all_mz), 
                    np.concatenate(all_int))
        return (np.empty(0), np.empty(0), np.empty(0))

    def _make_entry(
        self, rt_c, mz_c, label_type, ann,
        mz_offset: float, rt_offset: float,
        mod_type_code: float, is_baseline_feat: float,
        all_rt, all_mz, all_int,
        force_neg: bool = False
    ) -> Optional[Dict[str, Any]]:
        """Create one dataset entry from a centered retention-time/m/z window.

        Builds a 2D heatmap and auxiliary/context feature vectors for a single
        sample centered at ``(rt_c, mz_c)``.

        Args:
            rt_c: Center retention time (seconds) of the entry.
            mz_c: Center m/z (Daltons) of the entry.
            label_type: Label value, ``1.0`` for positive samples and
                ``0.0`` for negative samples.
            ann: Annotation object providing metadata such as ``charge``.
            mz_offset: m/z offset (Daltons) of this variant from the baseline.
            rt_offset: Retention-time offset (seconds) of this variant from
                the baseline.
            mod_type_code: Numeric modification-type code for the variant.
            is_baseline_feat: ``1.0`` if this is a baseline annotation, else
                ``0.0``.
            all_rt: Array of all retention times in the window.
            all_mz: Array of all m/z values in the window.
            all_int: Array of all intensities in the window.
            force_neg: If True, the entry is discarded (returns None) when
                the heatmap is non-empty, ensuring a true negative.

        Returns:
            A dict entry with ``heatmap``, ``label``, ``aux``, ``context``,
            ``rt_offset_target``, ``file_path``, ``annotation_idx``, and
            ``sample_type``; or None when ``force_neg`` is True and the
            heatmap has signal.
        """
        rt_lo = rt_c - self.rt_patch_sec
        rt_hi = rt_c + self.rt_patch_sec
        mz_lo = mz_c - self.mz_patch_da
        mz_hi = mz_c + self.mz_patch_da

        # Filter data in window
        mz_mask = (all_mz >= mz_lo) & (all_mz <= mz_hi)
        rt_mask = (all_rt >= rt_lo) & (all_rt <= rt_hi)
        combined = mz_mask & rt_mask

        if combined.any():
            r = all_rt[combined]
            m = all_mz[combined]
            i = all_int[combined]
            rb = np.clip(((r - rt_lo) / self.rt_tol).astype(np.int32), 0, self.num_rt_bins-1)
            mb = np.clip(((m - mz_lo) / self.mz_tol).astype(np.int32), 0, self.num_mz_bins-1)
            h = np.zeros((self.num_rt_bins, self.num_mz_bins), dtype=np.float32)
            np.maximum.at(h, (rb, mb), np.minimum(i / 1e9, 1.0))
            eps = 1e-6
            h = np.log1p(h * 1000) / np.log1p(1000)
        else:
            h = np.zeros((self.num_rt_bins, self.num_mz_bins), dtype=np.float32)

        # For negative samples: only accept if truly empty
        if force_neg and (h.max() > 0.01):
            return None

        binary_label = np.float32(label_type)

        # Center intensity
        rt_bin_c = int((rt_c - rt_lo) / self.rt_tol)
        mz_bin_c = int((mz_c - mz_lo) / self.mz_tol)
        rt_bin_c = max(0, min(rt_bin_c, self.num_rt_bins - 1))
        mz_bin_c = max(0, min(mz_bin_c, self.num_mz_bins - 1))
        center_intensity = h[rt_bin_c, mz_bin_c] if combined.any() else 0.0

        aux = np.array([
            rt_c / self.max_rt_sec,
            (mz_c - self.mz_range[0]) / (self.mz_range[1] - self.mz_range[0]),
            (ann.charge - 1) / 5.0,
            min(rt_c / self.max_rt_sec, 1.0),
            center_intensity,
        ], dtype=np.float32)

        # Normalize context features
        ctx = np.array([
            mz_offset / 50.0,  # ~50 Da typical range
            rt_offset / 3600.0,  # ~1 hour range
            mod_type_code / 4.0,  # 0-4 → 0-1
            is_baseline_feat,
        ], dtype=np.float32)

        # RT offset target (seconds, 0 for baseline)
        rt_offset_target = rt_offset if label_type == 1.0 else 0.0

        return {
            "heatmap": torch.from_numpy(h).unsqueeze(0).float(),
            "label": torch.tensor(binary_label),
            "aux": torch.from_numpy(aux).float(),
            "context": torch.from_numpy(ctx).float(),
            "rt_offset_target": torch.tensor(rt_offset_target, dtype=torch.float32),
            "file_path": None,
            "annotation_idx": ann,
            "sample_type": "positive" if label_type == 1.0 else "negative",
        }

    def _make_empty_entry(
        self, rt_c, mz_c, ann,
        mz_offset: float, rt_offset: float,
        mod_type_code: float, is_baseline_feat: float
    ) -> Dict[str, Any]:
        """Create a negative entry with a completely empty heatmap.

        Args:
            rt_c: Center retention time (seconds) of the entry.
            mz_c: Center m/z (Daltons) of the entry.
            ann: Annotation object providing metadata such as ``charge``.
            mz_offset: m/z offset (Daltons) from the baseline.
            rt_offset: Retention-time offset (seconds) from the baseline.
            mod_type_code: Numeric modification-type code for the variant.
            is_baseline_feat: ``1.0`` if baseline, else ``0.0``.

        Returns:
            A dict entry with ``heatmap`` (zeros), ``label`` (0.0),
            ``aux``, ``context``, ``rt_offset_target`` (0.0), ``file_path``,
            ``annotation_idx``, and ``sample_type`` set to "negative".
        """
        h = np.zeros((self.num_rt_bins, self.num_mz_bins), dtype=np.float32)
        binary_label = 0.0
        aux = np.array([
            rt_c / self.max_rt_sec,
            (mz_c - self.mz_range[0]) / (self.mz_range[1] - self.mz_range[0]),
            (ann.charge - 1) / 5.0,
            min(rt_c / self.max_rt_sec, 1.0),
            0.0,
        ], dtype=np.float32)

        ctx = np.array([
            mz_offset / 50.0,
            rt_offset / 3600.0,
            mod_type_code / 4.0,
            is_baseline_feat,
        ], dtype=np.float32)

        return {
            "heatmap": torch.from_numpy(h).unsqueeze(0).float(),
            "label": torch.tensor(binary_label),
            "aux": torch.from_numpy(aux).float(),
            "context": torch.from_numpy(ctx).float(),
            "rt_offset_target": torch.tensor(0.0, dtype=torch.float32),
            "file_path": None,
            "annotation_idx": ann,
            "sample_type": "negative",
        }

    @staticmethod
    def _encode_mod_type(modification: str) -> float:
        """Encode modification type as numeric code.

        Maps modification string patterns to a single numeric code:
        ``+42`` only -> 1.0, ``+70`` only -> 2.0, ``+28`` only -> 3.0,
        both ``+42`` and ``+70`` -> 4.0, otherwise 0.0.

        Args:
            modification: Modification string to encode.

        Returns:
            A float code representing the modification type.
        """
        has_42 = '+42' in modification
        has_70 = '+70' in modification
        has_28 = '+28' in modification
        
        if has_42 and has_70:
            return 4.0
        elif has_70:
            return 2.0
        elif has_42:
            return 1.0
        elif has_28:
            return 3.0
        return 0.0
