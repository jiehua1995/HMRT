"""Built-in histone peptide library.

Contains the 9 histone peptides and 41 variants (baseline + modified forms)
used in this project. Each entry stores the chemical formula, charge,
modification type, and median RT offset relative to the baseline variant
(computed from training data).

At prediction time, the library provides:
  - Precursor m/z (computed from formula) for EIC extraction
  - Baseline RT offset for context features
  - mod_type_code for context features
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import re


PROTON = 1.00728

ATOMIC_MASSES = {
    'H': 1.007825,
    'C': 12.000000,
    'N': 14.003074,
    'O': 15.994915,
    'S': 31.972071,
}


@dataclass
class PeptideVariant:
    """A single modified or unmodified histone peptide variant.

    Stores the chemical, structural, and chromatographic metadata for one
    peptide modification state, including its molecular formula, charge
    state, baseline/modified status, and retention-time offset relative to
    the baseline variant of the same peptide.

    Attributes:
        protein: Parent protein or region identifier (e.g. ``"H3_3-8"``).
        peptide: Unmodified peptide sequence (e.g. ``"TKQTAR"``).
        modification: Modification string with mass-delta notation
            (e.g. ``"TK[+42]QTAR"``).
        peptide_note: Human-readable label for the variant
            (e.g. ``"H3_3_8_K4_me3"``).
        molecule_formula: Chemical formula of the neutral peptide
            (e.g. ``"C31H59N11O10"``).
        charge: Precursor charge state (z).
        is_baseline: True if this is the unmodified baseline variant for
            the peptide group.
        rt_offset_min: Median retention-time offset (minutes) relative to
            the baseline variant, derived from training data.
        mod_type_code: Numeric code encoding the modification type, used as
            a context feature (see ``_encode_mod_type``).
        precursor_mz: Computed precursor m/z; set automatically in
            ``__post_init__``.
    """

    protein: str
    peptide: str
    modification: str
    peptide_note: str
    molecule_formula: str
    charge: int
    is_baseline: bool
    rt_offset_min: float
    mod_type_code: float
    precursor_mz: float = 0.0

    def __post_init__(self):
        self.precursor_mz = self._compute_mz()

    def _compute_mz(self) -> float:
        """Compute the precursor m/z from the molecular formula and charge.

        Parses the neutral ``molecule_formula`` (e.g. ``"C31H59N11O10"``)
        into element/count pairs, sums the monoisotopic atomic masses to get
        the neutral monoisotopic mass, then applies the standard m/z
        formula ``(mass + z * proton_mass) / z``.

        Returns:
            The precursor m/z rounded to 4 decimal places, or 0.0 if the
            formula could not be parsed (mass == 0).
        """
        mass = 0.0
        for match in re.finditer(r'([A-Z][a-z]?)(\d+)', self.molecule_formula):
            element = match.group(1)
            count = int(match.group(2))
            mass += ATOMIC_MASSES.get(element, 0.0) * count
        if mass == 0:
            return 0.0
        return round((mass + self.charge * PROTON) / self.charge, 4)


@dataclass
class PeptideGroup:
    """A group of all modification variants sharing one peptide sequence.

    Attributes:
        peptide: The unmodified peptide sequence (e.g. ``"TKQTAR"``).
        protein: Parent protein or region identifier.
        baseline: The unmodified baseline variant, or None if no baseline
            variant is present in the group.
        variants: All variants (baseline + modified) for this peptide
            sequence.
    """

    peptide: str
    protein: str
    baseline: Optional[PeptideVariant]
    variants: List[PeptideVariant]


def _encode_mod_type(modification: str) -> float:
    """Encode a modification string into a numeric mod-type code.

    Inspects the modification string for the presence of mass-delta
    markers (``+42`` for acetylation/trimethylation, ``+70`` for
    monomethylation, ``+28`` for dimethylation) and returns a code
    summarizing the modification state.

    Args:
        modification: Modification string with mass-delta notation
            (e.g. ``"K[+42]STGGK[+70]APR"``).

    Returns:
        A float code indicating the modification type: ``4.0`` for
        combined +42/+70, ``2.0`` for +70 only, ``1.0`` for +42 only,
        ``3.0`` for +28 only, and ``0.0`` when none of the tracked
        markers are present.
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


# fmt: off
# Built-in library: (protein, peptide, modification, peptide_note, formula, charge, is_baseline, rt_offset_min)
_LIBRARY_DATA = [
    # TKQTAR (H3_3-8, K4)
    ("H3_3-8", "TKQTAR", "TK[+56]QTAR", "H3_3_8_K4_un",   "C31H57N11O11", 2, True,  0.00),
    ("H3_3-8", "TKQTAR", "TK[+70]QTAR", "H3_3_8_K4_me1",  "C32H59N11O11", 2, False, 11.50),
    ("H3_3-8", "TKQTAR", "TK[+28]QTAR", "H3_3_8_K4_me2",  "C30H57N11O10", 2, False, -6.78),
    ("H3_3-8", "TKQTAR", "TK[+42]QTAR", "H3_3_8_K4_me3",  "C31H59N11O10", 2, False, -6.75),
    ("H3_3-8", "TKQTAR", "TK[+42]QTAR", "H3_3_8_K4_ac",   "C30H55N11O11", 2, False,  9.61),

    # KSTGGKAPR (H3_9-17, K9K14)
    ("H3_9-17", "KSTGGKAPR", "K[+56]STGGK[+56]APR",    "H3_9_17_K9K14_unun",      "C43H76N14O14", 2, True,   0.00),
    ("H3_9-17", "KSTGGKAPR", "K[+42]STGGK[+70]APR",    "H3_9_17_K9K14_acme1/me1ac","C43H76N14O14",2, False,  1.09),
    ("H3_9-17", "KSTGGKAPR", "K[+70]STGGK[+56]APR",    "H3_9_17_K9K14_me1un",     "C44H78N14O14", 2, False,  3.02),
    ("H3_9-17", "KSTGGKAPR", "K[+28]STGGK[+56]APR",    "H3_9_17_K9K14_me2un",     "C42H76N14O13", 2, False, -14.45),
    ("H3_9-17", "KSTGGKAPR", "K[+42]STGGK[+56]APR",    "H3_9_17_K9K14_me3un",     "C43H78N14O13", 2, False, -14.53),
    ("H3_9-17", "KSTGGKAPR", "K[+42]STGGK[+56]APR",    "H3_9_17_K9K14_acun/unac", "C42H74N14O14", 2, False, -2.04),
    ("H3_9-17", "KSTGGKAPR", "K[+42]STGGK[+42]APR",    "H3_9_17_K9K14_acac",      "C41H72N14O14", 2, False, -4.05),

    # KQLATKAAR (H3_18-26, K18K23)
    ("H3_18-26", "KQLATKAAR", "K[+56]QLATK[+56]AAR", "H3_18_26_K18K23_unun", "C48H87N15O14", 2, True,  0.00),
    ("H3_18-26", "KQLATKAAR", "K[+42]QLATK[+56]AAR", "H3_18_26_K18K23_acun", "C47H85N15O14", 2, False, -2.42),
    ("H3_18-26", "KQLATKAAR", "K[+56]QLATK[+42]AAR", "H3_18_26_K18K23_unac", "C47H85N15O14", 2, False, -2.21),
    ("H3_18-26", "KQLATKAAR", "K[+42]QLATK[+42]AAR", "H3_18_26_K18K23_acac", "C46H83N15O14", 2, False, -4.50),

    # KSAPATGGVKKPHR (H3_27-40, K27K36K37)
    ("H3_27-40", "KSAPATGGVKKPHR", "K[+56]SAPATGGVK[+56]K[+56]PHR",  "H3_27_40_K27K36K37_ununun",           "C71H120N22O20", 3, True,   0.00),
    ("H3_27-40", "KSAPATGGVKKPHR", "K[+56]SAPATGGVK[+70]K[+56]PHR",  "H3_27_40_K27K36K37_me1unun/unme1un", "C72H122N22O20", 3, False,  1.96),
    ("H3_27-40", "KSAPATGGVKKPHR", "K[+28]SAPATGGVK[+56]K[+56]PHR",  "H3_27_40_K27K36K37_me2unun/unme2un", "C70H120N22O19", 3, False, -6.02),
    ("H3_27-40", "KSAPATGGVKKPHR", "K[+42]SAPATGGVK[+56]K[+56]PHR",  "H3_27_40_K27K36K37_me3unun",         "C71H122N22O19", 3, False, -6.02),
    ("H3_27-40", "KSAPATGGVKKPHR", "K[+56]SAPATGGVK[+42]K[+56]PHR",  "H3_27_40_K27K36K37_unme3un",         "C71H122N22O19", 3, False, -4.55),
    ("H3_27-40", "KSAPATGGVKKPHR", "K[+28]SAPATGGVK[+70]K[+56]PHR",  "H3_27_40_K27K36K37_me2meun",         "C71H122N22O19", 3, False, -4.12),
    ("H3_27-40", "KSAPATGGVKKPHR", "K[+70]SAPATGGVK[+28]K[+56]PHR",  "H3_27_40_K27K36K37_me1me2un",        "C71H122N22O19", 3, False, -4.13),
    ("H3_27-40", "KSAPATGGVKKPHR", "K[+70]SAPATGGVK[+70]K[+56]PHR",  "H3_27_40_K27K36K37_me1me1un",        "C73H124N22O20", 3, False, -0.86),
    ("H3_27-40", "KSAPATGGVKKPHR", "K[+42]SAPATGGVK[+56]K[+56]PHR",  "H3_27_40_K27K36K37_acunun",          "C70H118N22O20", 3, False, -1.53),

    # KSAPSTGGVKKPHR (H3.3_27-40, K27K36K37)
    ("H3.3_27-40", "KSAPSTGGVKKPHR", "K[+56]SAPSTGGVK[+56]K[+56]PHR", "H3.3A_27_40_K27K36K37_ununun",        "C71H120N22O21", 3, True,  0.00),
    ("H3.3_27-40", "KSAPSTGGVKKPHR", "K[+56]SAPSTGGVK[+70]K[+56]PHR", "H3.3A_27_40_K27K36K37_me1unun/unme1un","C72H122N22O21",3, False, 2.01),

    # YQKSTELLIR (H3_54-63, K56)
    ("H3_54-63", "YQKSTELLIR", "YQK[+56]STELLIR", "H3_54_63_K56_un", "C59H99N15O18",  2, True,  0.00),
    ("H3_54-63", "YQKSTELLIR", "YQK[+42]STELLIR", "H3_54_63_K56_ac", "C58H97N15O18",  2, False, -10.09),

    # EIAQDFKTDLR (H3_73-83, K79)
    ("H3_73-83", "EIAQDFKTDLR", "EIAQDFK[+56]TDLR", "H3_73_83_K79_un",  "C61H98N16O21",  2, True,  0.00),
    ("H3_73-83", "EIAQDFKTDLR", "EIAQDFK[+70]TDLR", "H3_73_83_K79_me1", "C62H100N16O21", 2, False,  2.63),
    ("H3_73-83", "EIAQDFKTDLR", "EIAQDFK[+28]TDLR", "H3_73_83_K79_me2", "C60H98N16O20",  2, False, -8.89),

    # GKGGKGLGKGGAKR (H4_4-17, K5K8K12K16)
    ("H4_4-17", "GKGGKGLGKGGAKR", "GK[+56]GGK[+56]GLGK[+56]GGAK[+56]R", "H4_4_17_K5K8K12K16_un",  "C65H115N21O19", 2, True,   0.00),
    ("H4_4-17", "GKGGKGLGKGGAKR", "GK[+42]GGK[+56]GLGK[+56]GGAK[+56]R", "H4_4_17_K5K8K12K16_1ac", "C64H113N21O19", 2, False, -1.64),
    ("H4_4-17", "GKGGKGLGKGGAKR", "GK[+42]GGK[+42]GLGK[+56]GGAK[+56]R", "H4_4_17_K5K8K12K16_2ac", "C63H111N21O19", 2, False, -3.28),
    ("H4_4-17", "GKGGKGLGKGGAKR", "GK[+42]GGK[+42]GLGK[+42]GGAK[+56]R", "H4_4_17_K5K8K12K16_3ac", "C62H109N21O19", 2, False, -5.00),
    ("H4_4-17", "GKGGKGLGKGGAKR", "GK[+42]GGK[+42]GLGK[+42]GGAK[+42]R", "H4_4_17_K5K8K12K16_4ac", "C61H107N21O19", 2, False, -6.75),

    # KVLR (H4_20-23, K20)
    ("H4_20-23", "KVLR", "K[+56]VLR", "H4_20_23_K20_un",  "C26H50N8O6", 2, True,   0.00),
    ("H4_20-23", "KVLR", "K[+70]VLR", "H4_20_23_K20_me",  "C27H52N8O6", 2, False,  3.33),
    ("H4_20-23", "KVLR", "K[+28]VLR", "H4_20_23_K20_me2", "C25H50N8O5", 2, False, -17.98),
    ("H4_20-23", "KVLR", "K[+42]VLR", "H4_20_23_K20_me3", "C26H52N8O5", 2, False, -18.06),
]
# fmt: on


def build_library() -> List[PeptideGroup]:
    """Build the peptide group library from the built-in data.

    Iterates over ``_LIBRARY_DATA``, constructs a :class:`PeptideVariant`
    for each row (computing its mod-type code and precursor m/z), and
    groups all variants by their peptide sequence into
    :class:`PeptideGroup` objects. The baseline variant is identified by
    its ``is_baseline`` flag.

    Returns:
        A list of :class:`PeptideGroup` objects, one per unique peptide
        sequence, each containing its baseline variant (if present) and
        all modification variants.
    """
    groups: Dict[str, PeptideGroup] = {}

    for (protein, peptide, modification, peptide_note,
         formula, charge, is_baseline, rt_offset_min) in _LIBRARY_DATA:
        variant = PeptideVariant(
            protein=protein,
            peptide=peptide,
            modification=modification,
            peptide_note=peptide_note,
            molecule_formula=formula,
            charge=charge,
            is_baseline=is_baseline,
            rt_offset_min=rt_offset_min,
            mod_type_code=_encode_mod_type(modification),
        )

        if peptide not in groups:
            groups[peptide] = PeptideGroup(
                peptide=peptide,
                protein=protein,
                baseline=None,
                variants=[],
            )

        if is_baseline:
            groups[peptide].baseline = variant
        groups[peptide].variants.append(variant)

    return list(groups.values())


def print_library():
    """Build and print the peptide library to stdout for inspection.

    Prints a summary header with the total number of peptides and
    variants, followed by each peptide group's sequence, protein, and a
    per-variant row showing the note, modification string, computed
    precursor m/z, charge, RT offset, and mod-type code.
    """
    groups = build_library()
    print(f"Histone Peptide Library: {len(groups)} peptides, "
          f"{sum(len(g.variants) for g in groups)} variants\n")
    for g in groups:
        print(f"  {g.peptide} ({g.protein})")
        for v in g.variants:
            tag = "BASE" if v.is_baseline else "    "
            print(f"    [{tag}] {v.peptide_note:<35} {v.modification:<30} "
                  f"mz={v.precursor_mz:.4f} Z={v.charge} "
                  f"RT_off={v.rt_offset_min:+.2f}min code={v.mod_type_code}")
    print()
