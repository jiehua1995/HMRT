"""Read and parse Skyline-style annotation CSV files.

Handles the MS1_modifications.csv format with columns:
  Protein Name, Peptide Sequence, Peptide Modified Sequence,
  Precursor Charge, Peptide Retention Time (min), Molecule Formula,
  Isotope Label Type, File Name, etc.

Also supports precursor grouping: groups annotations by peptide+file,
identifies the unmodified (propionyl-only) baseline variant, and computes
m/z and RT offsets for modified variants.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


# Monoisotopic masses for amino acids (standard 20, lowercase = residue mass)
AA_MASS = {
    'A': 71.03711, 'R': 156.10111, 'N': 114.04293, 'D': 115.02694,
    'C': 103.00919, 'E': 129.04259, 'Q': 128.05858, 'G': 57.02146,
    'H': 137.05891, 'I': 113.08406, 'L': 113.08406, 'K': 128.09496,
    'M': 131.04049, 'F': 147.06841, 'P': 97.05276, 'S': 87.03203,
    'T': 101.04768, 'W': 186.07931, 'Y': 163.06333, 'V': 99.06841,
}

# Monoisotopic mass of water
H2O = 18.01056
PROTON = 1.00728

# Modification mass offsets (Da) from Skyline bracket notation [+N]
MOD_MASS = {
    '+28': 28.03130,   # Acetyl (K) or dehydro (Q->E)
    '+42': 42.01060,   # Trimethyl (K)
    '+56': 57.02146,   # Carbamidomethyl (C) or Propionyl (K)
    '+70': 70.04229,   # Glu->Ketodehydro (Q) or similar
}

# Reverse mapping: mass -> bracket notation (for parsing)
MASS_TO_BRACKET = {
    28.03130: '+28',
    42.01060: '+42',
    57.02146: '+56',
    70.04229: '+70',
}


def find_baseline_modification(mod_seq: str) -> bool:
    """Check if a modified sequence is the unmodified baseline (propionyl-only).

    The baseline is defined as a sequence containing ONLY ``[+56]`` (propionyl)
    modifications, which is the sample-preparation label present on all peptides.
    Any sequence that also contains ``[+42]``, ``[+28]``, ``[+70]`` or other
    modifications is NOT considered a baseline.

    Args:
        mod_seq: The Skyline-style modified peptide sequence (e.g.
            ``"TK[+56]QTAR"``). May be ``None``, ``NaN``, or empty.

    Returns:
        ``True`` if the sequence contains only ``[+56]`` modifications and no
        other modification brackets; ``False`` otherwise.
    """
    if pd.isna(mod_seq) or not mod_seq:
        return False
    mod_seq_str = str(mod_seq)
    # Must contain [+56] and NOT contain [+42], [+28], [+70]
    if '[+56]' not in mod_seq_str:
        return False
    if '[+42]' in mod_seq_str or '[+28]' in mod_seq_str or '[+70]' in mod_seq_str:
        return False
    return True


def group_annotations_by_precursor(
    annotations: List[AnnotatedPrecursor],
) -> Dict[str, List[PrecursorGroup]]:
    """Group annotations by file and peptide, separating baseline from modified variants.

    Annotations are first grouped by ``(file_origin, peptide)``. Within each
    group, the unmodified (propionyl-only) baseline variant is identified via
    :func:`find_baseline_modification`. Per-peptide median retention-time
    offsets (in seconds) for each modified variant are computed across all
    files to provide robust, outlier-resistant offset estimates.

    Args:
        annotations: List of :class:`AnnotatedPrecursor` objects parsed from
            the Skyline CSV.

    Returns:
        Dict mapping ``mzml_file_path`` (i.e. ``file_origin``) to a list of
        :class:`PrecursorGroup` objects. Each ``PrecursorGroup`` contains the
        baseline variant (if found), all variants for that peptide in that
        file, the baseline m/z and RT, and per-modification median RT offsets.
    """
    # First group by (file, peptide)
    key_groups: Dict[Tuple[str, str], List[AnnotatedPrecursor]] = {}
    for ann in annotations:
        key = (ann.file_origin, ann.peptide)
        key_groups.setdefault(key, []).append(ann)
    
    # Compute per-peptide median RT offsets across all files first
    # Group all annotations by (peptide, peptide_note) across files
    # This is the correct grouping since Peptide Note uniquely identifies
    # each histone variant (e.g. "me2un" vs "acun" both K[+42] but different mods)
    peptide_note_rts: Dict[Tuple[str, str], List[float]] = {}
    for (file_origin, peptide), anns in key_groups.items():
        for a in anns:
            key = (peptide, a.peptide_note)
            peptide_note_rts.setdefault(key, []).append(a.retention_time_sec)
    
    # For each peptide, compute baseline RT (median of baseline variants)
    peptide_baseline_rts: Dict[str, List[float]] = {}
    for key, rts in peptide_note_rts.items():
        peptide, note = key
        # Baseline is identified by the original modification-based logic
        # Find the corresponding modification string
        mod_seq = None
        for ann in annotations:
            if ann.peptide == peptide and ann.peptide_note == note:
                mod_seq = ann.modification
                break
        if mod_seq and find_baseline_modification(mod_seq):
            peptide_baseline_rts.setdefault(peptide, []).extend(rts)
    
    peptide_medians: Dict[str, float] = {}
    for peptide, rts in peptide_baseline_rts.items():
        peptide_medians[peptide] = float(np.median(rts))
    
    # Then for each group, find baseline and variants
    result: Dict[str, List[PrecursorGroup]] = {}
    for (file_origin, peptide), anns in key_groups.items():
        # Get unique variants (dedup by peptide_note, NOT by modification)
        seen_notes: Set[str] = set()
        unique_anns: List[AnnotatedPrecursor] = []
        for a in anns:
            if a.peptide_note not in seen_notes:
                seen_notes.add(a.peptide_note)
                unique_anns.append(a)
        
        # Find baseline
        baseline = None
        variants = []
        for a in unique_anns:
            if find_baseline_modification(a.modification):
                # Use the median RT annotation of this variant as baseline
                baseline = a
                variants.append(a)
            else:
                variants.append(a)
        
        if baseline:
            baseline_mz = baseline.precursor_mz
            baseline_rt = baseline.retention_time_min
        else:
            # No baseline found, use first annotation
            baseline_mz = unique_anns[0].precursor_mz if unique_anns else 0.0
            baseline_rt = unique_anns[0].retention_time_min if unique_anns else 0.0
            baseline = unique_anns[0] if unique_anns else None
        
        # Compute median RT offset per peptide_note for this peptide
        # across ALL files (robust to outlier predictions)
        group_median_offsets: Dict[str, float] = {}
        baseline_rt_sec = peptide_medians.get(peptide, baseline.retention_time_sec if baseline else 0.0)
        
        for note, rts in peptide_note_rts.items():
            p, n = note
            if p != peptide:
                continue
            # Skip baseline note
            if baseline and baseline.peptide_note == n:
                continue
            med_rt = float(np.median(rts))
            offset_sec = med_rt - baseline_rt_sec
            group_median_offsets[n] = offset_sec
        
        group = PrecursorGroup(
            peptide=peptide,
            protein=baseline.protein if baseline else "",
            file_origin=file_origin,
            baseline=baseline,
            variants=variants,
            baseline_mz=baseline_mz,
            baseline_rt=baseline_rt,
            median_rt_offsets=group_median_offsets,
        )
        
        result.setdefault(file_origin, []).append(group)
    
    return result


def add_offset_features_to_annotations(
    annotations: List[AnnotatedPrecursor],
    precursor_groups: Dict[str, List[PrecursorGroup]],
) -> List[AnnotatedPrecursor]:
    """Add modification offset features to each annotation based on its group.

    Each annotation is augmented in place with the following fields:

    - ``mz_offset``: Difference between the annotation's precursor m/z and the
      baseline m/z (``0.0`` for the baseline itself).
    - ``rt_offset_sec``: Difference between the annotation's RT and the
      baseline RT, in seconds (``0.0`` for the baseline).
    - ``is_baseline``: ``1.0`` if this annotation is the unmodified baseline,
      ``0.0`` otherwise.
    - ``mod_type_code``: Numeric code produced by :func:`_encode_mod_type`.

    Args:
        annotations: List of :class:`AnnotatedPrecursor` objects to update.
        precursor_groups: Dict mapping ``file_origin`` to lists of
            :class:`PrecursorGroup` objects, as produced by
            :func:`group_annotations_by_precursor`.

    Returns:
        The same ``annotations`` list, with offset features populated in place.
    """
    # Build a lookup: (file_origin, peptide, peptide_note) -> PrecursorGroup
    group_lookup: Dict[Tuple[str, str, str], PrecursorGroup] = {}
    for file_path, groups in precursor_groups.items():
        for g in groups:
            # Store key for baseline
            if g.baseline:
                key = (g.file_origin, g.peptide, g.baseline.peptide_note)
                group_lookup[key] = g
            # Also store keys for all variants
            for v in g.variants:
                key = (g.file_origin, g.peptide, v.peptide_note)
                group_lookup[key] = g
    
    for ann in annotations:
        # Find the group this annotation belongs to
        key = (ann.file_origin, ann.peptide, ann.peptide_note)
        group = group_lookup.get(key)
        
        if group and group.baseline and ann.peptide_note != group.baseline.peptide_note:
            # This is a modified variant
            ann.mz_offset = ann.precursor_mz - group.baseline_mz
            ann.rt_offset_sec = (ann.retention_time_min - group.baseline_rt) * 60.0
            ann.is_baseline = 0.0
            ann.mod_type_code = _encode_mod_type(ann.modification)
        elif group and group.baseline and ann.peptide_note == group.baseline.peptide_note:
            # This IS the baseline
            ann.mz_offset = 0.0
            ann.rt_offset_sec = 0.0
            ann.is_baseline = 1.0
            ann.mod_type_code = 0.0
        else:
            # No group found, use defaults
            ann.mz_offset = 0.0
            ann.rt_offset_sec = 0.0
            ann.is_baseline = 1.0
            ann.mod_type_code = 0.0
    
    return annotations


def _encode_mod_type(modification: str) -> float:
    """Encode a modification type as a numeric code based on bracket notation.

    The code indicates which modification brackets are present in the modified
    sequence string:

    - ``0.0`` -- baseline (only ``[+56]`` propionyl).
    - ``1.0`` -- ``[+42]`` (acetyl, replaces propionyl).
    - ``2.0`` -- ``[+70]`` (propionyl + methyl).
    - ``3.0`` -- ``[+28]`` (dimethyl/trimethyl, replaces propionyl).
    - ``4.0`` -- mixed/unknown (e.g. both ``[+42]`` and ``[+70]``).

    Args:
        modification: The Skyline-style modified peptide sequence string.

    Returns:
        A float code (0.0--4.0) representing the modification type.
    """
    has_42 = '+42' in modification
    has_70 = '+70' in modification
    has_28 = '+28' in modification
    
    if has_42 and has_70:
        return 4.0  # Mixed
    elif has_70:
        return 2.0
    elif has_42:
        return 1.0
    elif has_28:
        return 3.0
    return 0.0


class AnnotatedPrecursor:
    """A single precursor-level annotation parsed from a Skyline CSV row.

    Stores the protein name, peptide sequence, Skyline-style modified sequence,
    peptide note, precursor m/z, retention time, charge state, isotope label
    type, parsed modification sites, and originating file. Additional fields
    for offset-based multi-output modeling (``mz_offset``, ``rt_offset_sec``,
    ``is_baseline``, ``mod_type_code``) are populated by
    :func:`add_offset_features_to_annotations`.

    Attributes:
        protein: Protein name from the CSV.
        peptide: Unmodified peptide sequence (amino acid letters only).
        modification: Skyline-style modified sequence with bracket notation
            (e.g. ``"TK[+56]QTAR"``).
        peptide_note: Skyline "Peptide Note" describing the variant
            (e.g. ``"me2un"``).
        precursor_mz: Computed precursor m/z (monoisotopic).
        retention_time_min: Retention time in minutes.
        retention_time_sec: Retention time in seconds.
        charge: Precursor charge state.
        isotope_label_type: Isotope label type (typically ``"light"``).
        mod_sites: List of ``(mod_name, position)`` tuples, 1-indexed.
        file_origin: Source file name (e.g. ``"sample.raw"``).
        molecule_formula: Molecular formula string (e.g. ``"C40H70N10O12"``).
        replicate: Replicate name from the CSV.
        mz_offset: m/z difference from baseline (0.0 for baseline).
        rt_offset_sec: RT difference from baseline in seconds (0.0 for
            baseline).
        is_baseline: ``1.0`` if this is the baseline, else ``0.0``.
        mod_type_code: Numeric modification-type code (see
            :func:`_encode_mod_type`).
        rt_window: Optional ``(start, end)`` RT window in minutes.
    """

    protein: str
    peptide: str
    modification: str
    peptide_note: str
    precursor_mz: float
    retention_time_min: float
    retention_time_sec: float
    charge: int
    isotope_label_type: str
    mod_sites: List[Tuple[str, int]]  # list of (mod_type, position in sequence)
    file_origin: str
    molecule_formula: str = ""
    replicate: str = ""
    # Added for multi-output model (set by add_offset_features_to_annotations)
    mz_offset: float = 0.0
    rt_offset_sec: float = 0.0
    is_baseline: float = 1.0
    mod_type_code: float = 0.0
    rt_window: Optional[Tuple[float, float]] = None

    def __init__(
        self,
        protein: str,
        peptide: str,
        modification: str,
        peptide_note: str,
        precursor_mz: float,
        retention_time_min: float,
        retention_time_sec: float,
        charge: int,
        isotope_label_type: str,
        mod_sites: List[Tuple[str, int]],
        file_origin: str,
        molecule_formula: str = "",
        replicate: str = "",
        mz_offset: float = 0.0,
        rt_offset_sec: float = 0.0,
        is_baseline: float = 1.0,
        mod_type_code: float = 0.0,
        rt_window: Optional[Tuple[float, float]] = None,
    ):
        """Initialize an AnnotatedPrecursor with all annotation fields.

        Args:
            protein: Protein name from the CSV.
            peptide: Unmodified peptide sequence.
            modification: Skyline-style modified sequence with bracket
                notation.
            peptide_note: Peptide note describing the variant.
            precursor_mz: Computed precursor m/z (monoisotopic).
            retention_time_min: Retention time in minutes.
            retention_time_sec: Retention time in seconds.
            charge: Precursor charge state.
            isotope_label_type: Isotope label type (e.g. ``"light"``).
            mod_sites: List of ``(mod_name, position)`` tuples (1-indexed).
            file_origin: Source file name.
            molecule_formula: Molecular formula string. Defaults to ``""``.
            replicate: Replicate name. Defaults to ``""``.
            mz_offset: m/z offset from baseline. Defaults to ``0.0``.
            rt_offset_sec: RT offset from baseline in seconds. Defaults to
                ``0.0``.
            is_baseline: ``1.0`` if baseline, else ``0.0``. Defaults to
                ``1.0``.
            mod_type_code: Numeric modification-type code. Defaults to ``0.0``.
            rt_window: Optional ``(start, end)`` RT window in minutes.
                Defaults to ``None``.
        """
        self.protein = protein
        self.peptide = peptide
        self.modification = modification
        self.peptide_note = peptide_note
        self.precursor_mz = precursor_mz
        self.retention_time_min = retention_time_min
        self.retention_time_sec = retention_time_sec
        self.charge = charge
        self.isotope_label_type = isotope_label_type
        self.mod_sites = mod_sites
        self.file_origin = file_origin
        self.molecule_formula = molecule_formula
        self.replicate = replicate
        self.mz_offset = mz_offset
        self.rt_offset_sec = rt_offset_sec
        self.is_baseline = is_baseline
        self.mod_type_code = mod_type_code
        self.rt_window = rt_window


@dataclass
class PrecursorGroup:
    """A group of annotations for a single peptide in a single file.

    Contains the unmodified (propionyl-only, ``+56``) baseline variant
    alongside all modified variants for the same peptide within the same
    file. Per-modification median RT offsets (in seconds) relative to the
    baseline are stored for robust offset-based modeling.

    Attributes:
        peptide: Unmodified peptide sequence shared by all variants.
        protein: Protein name for this peptide.
        file_origin: Source file name for this group.
        baseline: The unmodified baseline annotation, or ``None`` if no
            baseline was found.
        variants: All variants for this peptide in this file, including the
            baseline if present.
        baseline_mz: Precursor m/z of the baseline variant.
        baseline_rt: Retention time (minutes) of the baseline variant.
        median_rt_offsets: Dict mapping peptide_note to median RT offset
            (seconds) relative to the baseline.
    """
    peptide: str
    protein: str
    file_origin: str
    baseline: Optional["AnnotatedPrecursor"]  # unmodified (propionyl-only)
    variants: List["AnnotatedPrecursor"]  # all variants including baseline
    baseline_mz: float = 0.0
    baseline_rt: float = 0.0
    # Per-modification median RT offsets (seconds) relative to baseline
    median_rt_offsets: Dict[str, float] = field(default_factory=dict)


@dataclass
class MS1ModInfo:
    """Parsed modification information extracted from Skyline bracket notation.

    Attributes:
        bracket: The bracket string without surrounding brackets (e.g.
            ``"+56"``).
        mass: Monoisotopic mass offset in Daltons (e.g. ``57.02146``).
        name: Modification name or identifier; currently set to the bracket
            notation string (e.g. ``"+56"``).
    """
    bracket: str      # e.g. "+56"
    mass: float       # e.g. 57.02146
    name: str         # e.g. "Carbamidomethyl" or "Propionyl"


def parse_modification_sequence(mod_seq: str) -> List[MS1ModInfo]:
    """Parse Skyline bracket notation and extract modification information.

    Extracts all ``[+N]`` bracket-notation modifications from a modified
    peptide sequence (e.g. ``"TK[+56]QTAR"``) and returns a list of
    :class:`MS1ModInfo` objects, each containing the bracket string, the
    corresponding monoisotopic mass offset, and a name identifier.

    Args:
        mod_seq: The Skyline-style modified peptide sequence. May be
            ``None``, ``NaN``, empty, or the literal string ``"Unmodified"``,
            all of which yield an empty list.

    Returns:
        A list of :class:`MS1ModInfo` objects, one per modification bracket
        found in the sequence. Returns an empty list if no modifications are
        present.
    """
    mods = []
    if pd.isna(mod_seq) or not mod_seq or mod_seq == "Unmodified":
        return mods

    pattern = re.compile(r'\[([^\]]+)\]')
    for match in pattern.finditer(mod_seq):
        bracket = match.group(1)
        mass = MOD_MASS.get(bracket, 0.0)
        # Determine modification name from mass
        name = ""
        for m, b in MASS_TO_BRACKET.items():
            if abs(m - mass) < 0.01:
                name = bracket  # Use the Skyline notation as identifier
                break
        mods.append(MS1ModInfo(bracket=bracket, mass=mass, name=name))

    return mods


def compute_precursor_mz(
    peptide: str,
    mods: List[MS1ModInfo],
    charge: int,
) -> float:
    """Compute precursor m/z from a peptide sequence, modifications, and charge.

    Sums the monoisotopic residue masses of the amino acids in the peptide,
    adds the terminal water mass and all modification mass offsets, then
    computes the charged m/z as ``(mass + charge * proton) / charge``.

    Args:
        peptide: Unmodified peptide sequence (amino acid letters only).
        mods: List of :class:`MS1ModInfo` objects whose ``mass`` values are
            added to the peptide mass.
        charge: Precursor charge state (must be >= 1).

    Returns:
        The computed monoisotopic precursor m/z as a float.
    """
    # Sum peptide residue masses
    peptide_mass = sum(AA_MASS.get(aa.upper(), 0) for aa in peptide)
    # Add terminal water
    peptide_mass += H2O
    # Add modification masses
    for mod in mods:
        peptide_mass += mod.mass

    # m/z = (mass + charge * proton) / charge
    mz = (peptide_mass + charge * PROTON) / charge
    return mz


def compute_precursor_mz_from_formula(
    formula: str,
    charge: int,
) -> float:
    """Compute precursor m/z from a molecular formula and charge state.

    Parses the element-count pairs from a molecular formula string (e.g.
    ``"C40H70N10O12"``), sums the monoisotopic atomic masses, and computes
    the charged m/z as ``(mass + charge * proton) / charge``.

    Args:
        formula: Molecular formula string with element symbols and counts
            (e.g. ``"C40H70N10O12"``). May be ``None``, ``NaN``, or empty.
        charge: Precursor charge state (must be >= 1).

    Returns:
        The computed monoisotopic precursor m/z, or ``0.0`` if the formula
        is empty or yields zero mass.
    """
    if pd.isna(formula) or not formula:
        return 0.0

    atomic_masses = {
        'H': 1.007825, 'C': 12.000000, 'N': 14.003074,
        'O': 15.994915, 'S': 31.972071,
    }

    pattern = re.compile(r'([A-Z][a-z]?)(\d+)')
    mass = 0.0
    for match in pattern.finditer(formula):
        element = match.group(1)
        count = int(match.group(2))
        mass += atomic_masses.get(element, 0) * count

    if mass == 0:
        return 0.0

    mz = (mass + charge * PROTON) / charge
    return mz


def _resolve_mod_name(
    mod_types_cfg: List[str],
    mod_sequence: str,
) -> List[Tuple[str, int]]:
    """Resolve modification names and 1-indexed positions from a modified sequence.

    Parses the bracket-notation modifications in ``mod_sequence`` and, for each
    modification, attempts to match it to an entry in ``mod_types_cfg``
    (matching by bracket substring). If no match is found, a default name
    ``"mod_<bracket>"`` is assigned. The 1-indexed position of the modified
    residue within the sequence is also determined via regex search.

    Args:
        mod_types_cfg: List of configured modification name strings used for
            matching (e.g. ``["+42", "+56"]``).
        mod_sequence: The Skyline-style modified peptide sequence.

    Returns:
        A list of ``(mod_name, position)`` tuples where ``mod_name`` is the
        resolved or fallback name string and ``position`` is the 1-indexed
        residue position (``-1`` if the position could not be determined).
    """
    mods = parse_modification_sequence(mod_sequence)
    results = []
    for mod in mods:
        # Try to match to config mod_types
        matched_name = ""
        for mt in mod_types_cfg:
            if mt and mod.bracket in mt:
                matched_name = mt
                break
        if not matched_name:
            matched_name = f"mod_{mod.bracket}"

        # Find position (which residue is modified)
        mod_type_name = mod.bracket.lstrip('+')
        pattern = re.compile(
            r'([A-Z])(\[.*?' + re.escape(mod_type_name) + r'.*\])'
        )
        match = pattern.search(mod_sequence)
        pos = match.start() + 1 if match else -1
        results.append((matched_name, pos))

    return results


def read_annotations(
    csv_path: str,
    config: dict,
) -> List[AnnotatedPrecursor]:
    """Read a Skyline CSV and return a filtered list of AnnotatedPrecursor objects.

    Only rows with ``Isotope Label Type == "light"`` (case-insensitive) are
    retained. Each row is validated (non-empty peptide/formula, valid charge),
    filtered by modification count bounds from ``config``, deduplicated by
    ``(protein, peptide, peptide_note, charge, file_name)``, and converted to
    an :class:`AnnotatedPrecursor`. Precursor m/z is computed from the
    ``Molecule Formula`` column, with a fallback to sequence-based computation.

    Args:
        csv_path: Path to the Skyline-style annotation CSV file.
        config: Configuration dict that may contain:

            - ``mod_types`` (List[str]): modification names for site
              resolution.
            - ``min_mods`` (int): minimum number of modifications to keep
              (default 1).
            - ``max_mods`` (int): maximum number of modifications to keep
              (default 3).

    Returns:
        A list of :class:`AnnotatedPrecursor` objects. Returns an empty list
        if no rows pass the filters.

    Raises:
        ValueError: If the required ``Isotope Label Type`` column is missing
            from the CSV.
    """
    df = pd.read_csv(csv_path)

    light_col = "Isotope Label Type"
    if light_col not in df.columns:
        raise ValueError(f"Column '{light_col}' not found in CSV")

    df = df[df[light_col].astype(str).str.lower().str.strip() == "light"].copy()

    if len(df) == 0:
        return []

    mod_types_cfg = config.get("mod_types", [])
    min_mods = config.get("min_mods", 1)
    max_mods = config.get("max_mods", 3)

    results: List[AnnotatedPrecursor] = []
    seen: Set[Tuple[str, str, str, int, str]] = set()

    for _, row in df.iterrows():
        peptide = str(row.get("Peptide Sequence", "")).strip()
        mod_seq = str(row.get("Peptide Modified Sequence", "")).strip()
        peptide_note = str(row.get("Peptide Note", "")).strip()
        charge = int(row.get("Precursor Charge", 0))
        rt_min = float(row.get("Peptide Retention Time", 0))
        formula = str(row.get("Molecule Formula", "")).strip()
        protein = str(row.get("Protein Name", "")).strip()
        file_name = str(row.get("File Name", "")).strip()
        replicate = str(row.get("Replicate Name", "")).strip()

        # Validate
        if not peptide or not formula or charge < 1:
            continue

        # Parse modifications
        mods = parse_modification_sequence(mod_seq)
        if len(mods) < min_mods or len(mods) > max_mods:
            continue

        # Compute precursor m/z from formula (more reliable than from sequence)
        precursor_mz = compute_precursor_mz_from_formula(formula, charge)
        if precursor_mz <= 0:
            # Fallback: compute from sequence
            precursor_mz = compute_precursor_mz(peptide, mods, charge)
            if precursor_mz <= 0:
                continue

        # Create dedup key (protein, peptide, note, charge, file)
        dedup_key = (protein, peptide, peptide_note, charge, file_name)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        # Resolve mod names and positions
        mod_sites = _resolve_mod_name(mod_types_cfg, mod_seq) if mod_seq else []

        results.append(AnnotatedPrecursor(
            protein=protein,
            peptide=peptide,
            modification=mod_seq,
            peptide_note=peptide_note,
            precursor_mz=round(precursor_mz, 4),
            retention_time_min=round(rt_min, 2),
            retention_time_sec=round(rt_min * 60.0, 2),
            charge=charge,
            isotope_label_type="light",
            mod_sites=mod_sites,
            file_origin=file_name,
            molecule_formula=formula,
            replicate=replicate,
        ))

    return results


def write_inspection_summary(
    annotations: List[AnnotatedPrecursor],
    mzml_files: List[str],
    output_path: Optional[str] = None,
) -> str:
    """Generate a human-readable inspection summary of parsed annotations.

    Produces a multi-section text summary covering global statistics (total
    annotations, unique m/z/proteins/peptides/modifications, charge
    distribution, RT and m/z ranges, mzML file count) and a per-peptide
    breakdown listing modifications, charges, file counts, and per-modification
    RT/m/z ranges.

    Args:
        annotations: List of :class:`AnnotatedPrecursor` objects to summarize.
        mzml_files: List of available mzML file paths, used to report coverage.
        output_path: Optional file path; if provided, the summary is written
            to this path (UTF-8). If ``None``, the summary is only returned.

    Returns:
        The generated summary as a single string (newline-joined lines).
    """
    lines = []
    lines.append("=" * 60)
    lines.append("ANNOTATION INSPECTION SUMMARY")
    lines.append("=" * 60)
    lines.append(f"Total annotations (light-only): {len(annotations)}")
    lines.append(f"Unique precursor MZ values: {len(set(a.precursor_mz for a in annotations))}")
    lines.append(f"Unique proteins: {len(set(a.protein for a in annotations))}")
    lines.append(f"Unique peptides: {len(set(a.peptide for a in annotations))}")
    lines.append(f"Unique modifications: {len(set(a.modification for a in annotations))}")
    lines.append(f"Charge distribution:")
    from collections import Counter
    charge_dist = Counter(a.charge for a in annotations)
    for c, n in sorted(charge_dist.items()):
        lines.append(f"  Z={c}: {n}")
    lines.append(f"RT range: {min(a.retention_time_min for a in annotations):.2f} - "
                 f"{max(a.retention_time_min for a in annotations):.2f} min")
    lines.append(f"mz range: {min(a.precursor_mz for a in annotations):.4f} - "
                 f"{max(a.precursor_mz for a in annotations):.4f}")
    lines.append(f"mzML files available: {len(mzml_files)}")
    lines.append("")

    # Per-peptide summary
    lines.append("-" * 60)
    lines.append("Per-peptide breakdown:")
    lines.append("-" * 60)
    from collections import defaultdict
    by_peptide: Dict[str, List[AnnotatedPrecursor]] = defaultdict(list)
    for a in annotations:
        by_peptide[a.peptide].append(a)

    for peptide, anns in sorted(by_peptide.items()):
        mods = set(a.modification for a in anns)
        charges = set(a.charge for a in anns)
        proteins = set(a.protein for a in anns)
        files = set(a.file_origin for a in anns)
        lines.append(f"  {peptide} (from {', '.join(proteins)})")
        lines.append(f"    Mods: {len(mods)} | Charges: {charges} | Files: {len(files)}")
        for m in sorted(mods):
            m_anns = [a for a in anns if a.modification == m]
            rts = [a.retention_time_min for a in m_anns]
            mzs = [a.precursor_mz for a in m_anns]
            lines.append(f"      {m}: Z={m_anns[0].charge}, RT={min(rts):.2f}-{max(rts):.2f}min, "
                         f"mZ={min(mzs):.4f}-{max(mzs):.4f}, n={len(m_anns)}")

    lines.append("=" * 60)

    summary = "\n".join(lines)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(summary)

    return summary


def file_name_to_mzml(file_name: str, mzml_files: List[str]) -> Optional[str]:
    """Map a source file name (e.g. ``.raw``) to the corresponding ``.mzML`` file.

    The file extension is stripped from both ``file_name`` and each candidate
    ``mzml_files`` entry, and a match is found if one base name is a substring
    of the other. For example, ``"Ref11075_HJ_5A_rep1_01092025.raw"`` matches
    ``"Ref11075_HJ_5A_rep1_01092025.mzML"``.

    Args:
        file_name: The source file name from the annotation (e.g.
            ``"sample.raw"``).
        mzml_files: List of candidate mzML file paths to search.

    Returns:
        The matched mzML file path, or ``None`` if no match is found.
    """
    base = file_name.rsplit(".", 1)[0]  # remove .raw
    for mzml in mzml_files:
        mzml_base = mzml.rsplit(".", 1)[0]
        if base in mzml_base or mzml_base in base:
            return mzml
    return None


def match_annotations_to_mzml(
    annotations: List[AnnotatedPrecursor],
    mzml_files: List[str],
) -> Dict[str, List[AnnotatedPrecursor]]:
    """Group annotations by their matched mzML file.

    Each annotation's ``file_origin`` is mapped to an mzML file path using
    :func:`file_name_to_mzml`. Annotations whose source file cannot be matched
    are reported via a warning and excluded from the returned dict.

    Args:
        annotations: List of :class:`AnnotatedPrecursor` objects to group.
        mzml_files: List of candidate mzML file paths for matching.

    Returns:
        Dict mapping matched mzML file path to the list of
        :class:`AnnotatedPrecursor` objects originating from that file.
        Unmatched annotations are not included.
    """
    file_to_mzml: Dict[str, str] = {}
    for ann in annotations:
        mzml = file_name_to_mzml(ann.file_origin, mzml_files)
        if mzml:
            file_to_mzml[ann.file_origin] = mzml

    grouped: Dict[str, List[AnnotatedPrecursor]] = {}
    unmatched = []
    for ann in annotations:
        mzml = file_to_mzml.get(ann.file_origin)
        if mzml:
            grouped.setdefault(mzml, []).append(ann)
        else:
            unmatched.append(ann)

    if unmatched:
        print(f"Warning: {len(unmatched)} annotations could not be matched to mzML files:")
        for u in unmatched[:5]:
            print(f"  {u.file_origin} -> no match in {mzml_files}")

    return grouped
