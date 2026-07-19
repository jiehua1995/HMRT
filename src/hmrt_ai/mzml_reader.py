"""Read mzML files and extract feature-level data for light-only precursors."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import base64
import zlib

import numpy as np
from tqdm import tqdm

try:
    import pymzml
except ImportError:
    pymzml = None

try:
    from lxml import etree
    HAS_LXML = True
except ImportError:
    HAS_LXML = False


_MZML_NS = "http://psi.hupo.org/ms/mzml"


def _decode_binary_array(bda_elem) -> Tuple[Optional[np.ndarray], bool, bool]:
    """Decode a ``<binaryDataArray>`` element into a numeric array.

    The element's base64-encoded binary payload is decoded and, when zlib
    compression is indicated (MS:1000574), decompressed. The resulting bytes
    are interpreted as either float32 (MS:1000521) or float64 (MS:1000523)
    depending on the cvParams attached to the element.

    Args:
        bda_elem: An lxml element representing a ``<binaryDataArray>`` node.

    Returns:
        A tuple ``(arr, is_mz, is_int)`` where ``arr`` is the decoded
        ``numpy.ndarray`` (or ``None`` if no binary payload is present),
        ``is_mz`` is ``True`` when the array holds m/z values
        (MS:1000514), and ``is_int`` is ``True`` when the array holds
        intensity values (MS:1000515).
    """
    binary_elem = None
    is_float64 = True
    is_zlib = False
    is_mz = False
    is_int = False

    for child in bda_elem:
        tag = etree.QName(child).localname if hasattr(child, 'tag') else None
        if tag == "cvParam":
            acc = child.get("accession", "")
            if acc == "MS:1000521":
                is_float64 = False  # 32-bit float
            elif acc == "MS:1000523":
                is_float64 = True  # 64-bit float
            elif acc == "MS:1000574":
                is_zlib = True  # zlib compression
            elif acc == "MS:1000514":
                is_mz = True
            elif acc == "MS:1000515":
                is_int = True
        elif tag == "binary":
            binary_elem = child

    if binary_elem is None or not binary_elem.text:
        return None, is_mz, is_int

    raw = base64.b64decode(binary_elem.text.strip())
    if is_zlib:
        raw = zlib.decompress(raw)

    dtype = np.float64 if is_float64 else np.float32
    arr = np.frombuffer(raw, dtype=dtype).copy()
    return arr, is_mz, is_int


import struct


def _read_index(mzml_path: Path) -> Optional[Dict[str, int]]:
    """Read the mzML index list and build a scan-id-to-byte-offset map.

    The mzML format stores an ``indexListOffset`` element near the end of
    the file that points to a list of ``<offset>`` entries. This function
    reads the file tail to find that offset, then reads the offset entries
    to build a mapping from scan reference id to byte offset within the
    file.

    Args:
        mzml_path: Path to the mzML file on disk.

    Returns:
        A dict mapping scan reference id strings to byte offsets (ints),
        or ``None`` if no valid index could be located.
    """
    file_size = mzml_path.stat().st_size
    with open(mzml_path, "rb") as f:
        tail_size = min(file_size, 4096)
        f.seek(max(0, file_size - tail_size))
        tail = f.read(tail_size).decode("utf-8", errors="ignore")

        import re
        m = re.search(r"<indexListOffset>(\d+)</indexListOffset>", tail)
        if not m:
            return None
        offset = int(m.group(1))
        if offset <= 0 or offset >= file_size:
            return None

        f.seek(offset)
        chunk_size = min(file_size - offset, 50 * 1024 * 1024)
        data = f.read(chunk_size)

        index = {}
        for match in re.finditer(
            rb'<offset idRef="([^"]+)">(\d+)</offset>', data
        ):
            ref = match.group(1).decode("utf-8", errors="ignore")
            byte_off = int(match.group(2))
            index[ref] = byte_off
        return index if index else None


def _parse_scan_at_offset(
    mzml_path: Path, offset: int, min_int: float
) -> Optional["MS1Scan"]:
    """Parse a single ``<spectrum>`` element starting at the given byte offset.

    The mzML index lists ``<spectrum>`` offsets, so this function seeks to
    the offset, reads up to the closing ``</spectrum>`` tag, and parses the
    XML fragment into an :class:`MS1Scan`. Only MS1 spectra are returned;
    spectra missing m/z or intensity arrays, or with no peaks above
    ``min_int``, are skipped.

    Args:
        mzml_path: Path to the mzML file on disk.
        offset: Byte offset within the file where the ``<spectrum>``
            element begins.
        min_int: Minimum intensity threshold. Peaks with intensity below
            this value are filtered out. Use 0 or a negative value to
            disable filtering.

    Returns:
        An :class:`MS1Scan` instance if the spectrum is MS1 and contains
        valid m/z and intensity arrays, otherwise ``None``.
    """
    with open(mzml_path, "rb") as f:
        f.seek(offset)
        chunk = f.read(5 * 1024 * 1024)

    end_tag = b"</spectrum>"
    end_pos = chunk.find(end_tag)
    if end_pos == -1:
        return None
    xml_fragment = chunk[: end_pos + len(end_tag)]

    try:
        elem = etree.fromstring(xml_fragment)
    except Exception:
        try:
            elem = etree.fromstring(xml_fragment, recover=True)
        except Exception:
            return None

    ms_level = None
    rt_min = 0.0
    for cv in elem.iter("cvParam"):
        acc = cv.get("accession", "")
        if acc == "MS:1000511":
            ms_level = int(cv.get("value", "0"))
        elif acc == "MS:1000016":
            val = float(cv.get("value", "0"))
            unit = cv.get("unitName", "").lower()
            if unit.startswith("second"):
                rt_min = val / 60.0
            else:
                rt_min = val

    if ms_level is None or ms_level != 1:
        return None

    rt_sec = rt_min * 60.0
    mz_arr = None
    int_arr = None
    for bda in elem.iter("binaryDataArray"):
        arr, is_mz, is_int = _decode_binary_array(bda)
        if arr is None:
            continue
        if is_mz:
            mz_arr = arr
        elif is_int:
            int_arr = arr

    if mz_arr is None or int_arr is None:
        return None

    if min_int > 0:
        mask = int_arr >= min_int
        mz_arr = mz_arr[mask]
        int_arr = int_arr[mask]

    if len(mz_arr) == 0:
        return None

    return MS1Scan(
        scan_number=0,
        retention_time_min=rt_min,
        retention_time_sec=rt_sec,
        mz_array=mz_arr,
        intensity_array=int_arr,
    )


def _read_mzml_indexed(mzml_path: Path, config: dict) -> Optional[List["MS1Scan"]]:
    """Read MS1 scans using the file's built-in index for fast random access.

    Parses the mzML index to obtain byte offsets for each scan, then parses
    each scan element individually. This is typically 10-50x faster than a
    full iterparse sweep when a valid index exists.

    Args:
        mzml_path: Path to the mzML file on disk.
        config: Configuration dict. Recognized keys include
            ``min_intensity`` (float, default 1000.0) for intensity
            filtering.

    Returns:
        A list of :class:`MS1Scan` objects, or ``None`` if no index is
        found so the caller can fall back to iterparse.
    """
    index = _read_index(mzml_path)
    if index is None:
        return None

    min_int = config.get("min_intensity", 1000.0)
    scans = []
    scan_idx = 0
    scan_refs = [k for k in index if "scan=" in k]
    scan_refs.sort(key=lambda r: int(r.split("scan=")[-1]))
    for ref in tqdm(scan_refs, desc="  Loading mzML", unit="scan", ncols=80, leave=False):
        scan = _parse_scan_at_offset(mzml_path, index[ref], min_int)
        if scan is not None:
            scan.scan_number = scan_idx
            scans.append(scan)
            scan_idx += 1
    return scans if scans else None


@dataclass
class MS1Scan:
    """A single MS1 scan with m/z and intensity arrays.

    Attributes:
        scan_number: Zero-based index of the scan within the file.
        retention_time_min: Retention time of the scan in minutes.
        retention_time_sec: Retention time of the scan in seconds.
        mz_array: 1-D numpy array of m/z values for each detected peak.
        intensity_array: 1-D numpy array of intensity values, aligned
            element-wise with ``mz_array``.
    """
    scan_number: int
    retention_time_min: float
    retention_time_sec: float
    mz_array: np.ndarray
    intensity_array: np.ndarray


def _get_scan_rt_min(scan) -> float:
    """Extract the retention time in minutes from a pymzml scan object.

    pymzml exposes ``scan_time_in_minutes`` either as a value or a callable,
    so this helper normalizes both cases to a plain float.

    Args:
        scan: A pymzml scan object exposing ``scan_time_in_minutes``.

    Returns:
        The scan's retention time in minutes as a float.
    """
    rt = scan.scan_time_in_minutes
    if callable(rt):
        return float(rt())
    return float(rt)


def get_mzml_reader() -> type:
    """Return the appropriate pymzml reader class.

    Returns:
        The ``pymzml.run.Reader`` class used to open and iterate mzML files.

    Raises:
        ImportError: If pymzml is not installed.
    """
    if pymzml is None:
        raise ImportError("pymzml is required. Install with: uv add pymzml")
    return pymzml.run.Reader


def _read_mzml_lxml(mzml_path: Path, config: dict) -> List[MS1Scan]:
    """Read MS1 scans from an mzML file using lxml iterparse.

    Handles base64 + zlib compressed binary data arrays (the standard mzML
    encoding produced by ProteoWizard/msconvert). This streaming parser is
    suitable for large or malformed mzML files that lack a usable index.

    Args:
        mzml_path: Path to the mzML file on disk.
        config: Configuration dict. Recognized keys include
            ``min_intensity`` (float, default 1000.0) for intensity
            filtering.

    Returns:
        A list of :class:`MS1Scan` objects parsed from the file. Returns
        an empty list if parsing fails or no MS1 scans are found.
    """
    min_int = config.get("min_intensity", 1000.0)
    scans: List[MS1Scan] = []
    try:
        context = etree.iterparse(
            str(mzml_path), tag="spectrum",
            recover=True, huge_tree=True,
        )
        scan_idx = 0
        for event, elem in tqdm(context, desc="  Loading mzML", unit="scan", ncols=80, leave=False):
            try:
                ms_level = None
                rt_min = 0.0
                for cv in elem.iter("cvParam"):
                    acc = cv.get("accession", "")
                    if acc == "MS:1000511":
                        ms_level = int(cv.get("value", "0"))
                    elif acc == "MS:1000016":
                        val = float(cv.get("value", "0"))
                        unit = cv.get("unitName", "").lower()
                        if unit.startswith("second"):
                            rt_min = val / 60.0
                        else:
                            rt_min = val

                if ms_level is None or ms_level != 1:
                    elem.clear()
                    continue

                rt_sec = rt_min * 60.0
                mz_arr = None
                int_arr = None
                for bda in elem.iter("binaryDataArray"):
                    arr, is_mz, is_int = _decode_binary_array(bda)
                    if arr is None:
                        continue
                    if is_mz:
                        mz_arr = arr
                    elif is_int:
                        int_arr = arr

                if mz_arr is None or int_arr is None:
                    elem.clear()
                    continue

                if min_int > 0:
                    mask = int_arr >= min_int
                    mz_arr = mz_arr[mask]
                    int_arr = int_arr[mask]

                if len(mz_arr) == 0:
                    elem.clear()
                    continue

                scans.append(MS1Scan(
                    scan_number=scan_idx,
                    retention_time_min=rt_min,
                    retention_time_sec=rt_sec,
                    mz_array=mz_arr,
                    intensity_array=int_arr,
                ))
                scan_idx += 1
                elem.clear()
            except Exception:
                elem.clear()
                continue
    except Exception as e:
        print(f"Error reading {mzml_path.name} with lxml: {e}")
    return scans


def read_ms1_scans(
    mzml_path: Path,
    config: dict,
) -> List[MS1Scan]:
    """Read all MS1 scans from an mzML file using a multi-strategy approach.

    Strategies are tried in order until one yields scans:

    - Strategy 1: Use the file's built-in index for fast random access
      (10-50x faster).
    - Strategy 2: lxml iterparse for files without an index (handles
      base64 + zlib).
    - Strategy 3: pymzml fallback.

    Args:
        mzml_path: Path to the mzML file on disk.
        config: Configuration dict. Recognized keys include
            ``min_intensity`` (float, default 1000.0) for intensity
            filtering.

    Returns:
        A list of :class:`MS1Scan` objects. Returns an empty list if no
        strategy succeeds or no MS1 scans are present.
    """
    min_int = config.get("min_intensity", 1000.0)

    # Strategy 1: Indexed random access (fastest)
    if HAS_LXML:
        scans = _read_mzml_indexed(mzml_path, config)
        if scans:
            return scans

    # Strategy 2: lxml iterparse (handles huge/zlib/base64 files correctly)
    if HAS_LXML:
        scans = _read_mzml_lxml(mzml_path, config)
        if scans:
            return scans

    # Strategy 3: pymzml fallback
    if pymzml is not None:
        try:
            reader = pymzml.run.Reader
            m = reader(str(mzml_path), build_index_from_scratch=True)
            scans: List[MS1Scan] = []
            for scan in tqdm(m, desc="  Loading mzML", unit="scan", ncols=80, leave=False):
                if scan.ms_level != 1:
                    continue
                if scan.mz is None:
                    continue
                mz_arr = np.asarray(scan.mz, dtype=np.float64)
                int_arr = np.asarray(scan.i, dtype=np.float64)
                if min_int > 0:
                    mask = int_arr >= min_int
                    mz_arr = mz_arr[mask]
                    int_arr = int_arr[mask]
                if len(mz_arr) == 0:
                    continue
                rt_min = _get_scan_rt_min(scan)
                rt_sec = rt_min * 60.0
                scans.append(MS1Scan(
                    scan_number=scan.index,
                    retention_time_min=rt_min,
                    retention_time_sec=rt_sec,
                    mz_array=mz_arr,
                    intensity_array=int_arr,
                ))
            if scans:
                return scans
        except Exception:
            pass

    return []


def extract_rt_window(
    scans: List[MS1Scan],
    rt_center: float,
    rt_window_sec: float = 60.0,
) -> List[MS1Scan]:
    """Extract the MS1 scans that fall within a retention time window.

    Args:
        scans: List of :class:`MS1Scan` objects to filter.
        rt_center: Center of the retention time window in seconds.
        rt_window_sec: Half-width of the window in seconds. The full
            window spans ``[rt_center - rt_window_sec, rt_center +
            rt_window_sec]``. Defaults to 60.0.

    Returns:
        A list of :class:`MS1Scan` objects whose retention time in
        seconds lies within the window.
    """
    rt_low = rt_center - rt_window_sec
    rt_high = rt_center + rt_window_sec
    return [s for s in scans if rt_low <= s.retention_time_sec <= rt_high]


def extract_features(
    scans: List[MS1Scan],
    annotations: List,
    config: dict,
    file_path: str = "",
) -> List:
    """Extract features near annotated light-only precursors from MS1 scans.

    For each annotation, searches the RT window and extracts the peak
    closest to the expected precursor m/z within tolerance.

    Args:
        scans: List of :class:`MS1Scan` from one mzML file.
        annotations: List of AnnotatedPrecursor for this file.
        config: Configuration dict. Recognized keys include
            ``mz_tolerance_ppm`` (float, default 10.0) for the m/z
            tolerance in parts-per-million, and ``rt_window_sec``
            (float, default 120.0) for the retention time window width.
        file_path: File path string used to label the extracted features.

    Returns:
        A list of :class:`Feature` objects, one per successfully matched
        annotation.
    """
    mz_tol_ppm = config.get("mz_tolerance_ppm", 10.0)
    rt_window_sec = config.get("rt_window_sec", 120.0)

    features: List = []

    for ann in annotations:
        rt_center = ann.retention_time_sec
        rt_half = rt_window_sec / 2.0
        expected_mz = ann.precursor_mz
        delta_mz = expected_mz * (mz_tol_ppm / 1e6)
        mz_low = expected_mz - delta_mz
        mz_high = expected_mz + delta_mz

        # Find the scan closest to the annotation RT
        best_scan = None
        best_rt_diff = float("inf")
        for scan in scans:
            rt_diff = abs(scan.retention_time_sec - rt_center)
            if rt_diff > rt_half:
                continue
            if rt_diff < best_rt_diff:
                best_rt_diff = rt_diff
                best_scan = scan

        if best_scan is None:
            # Search any scan within the window, even if not the closest
            for scan in scans:
                if abs(scan.retention_time_sec - rt_center) <= rt_half:
                    best_scan = scan
                    break

        if best_scan is None:
            continue

        # Search for peaks near expected m/z in the closest scan
        mask = (best_scan.mz_array >= mz_low) & (best_scan.mz_array <= mz_high)
        if not np.any(mask):
            # Try a wider tolerance (2x)
            delta_mz2 = delta_mz * 2
            mz_low2 = expected_mz - delta_mz2
            mz_high2 = expected_mz + delta_mz2
            mask = (best_scan.mz_array >= mz_low2) & (best_scan.mz_array <= mz_high2)

        if not np.any(mask):
            continue

        mz_peaks = best_scan.mz_array[mask]
        int_peaks = best_scan.intensity_array[mask]

        # Take the most intense peak
        best_idx = np.argmax(int_peaks)
        best_mz = float(mz_peaks[best_idx])
        best_int = float(int_peaks[best_idx])

        features.append(Feature(
            mz=best_mz,
            rt_sec=best_scan.retention_time_sec,
            rt_min=best_scan.retention_time_min,
            intensity=best_int,
            charge=ann.charge,
            isotope_label_type="light",
            scan_number=best_scan.scan_number,
            file_path=file_path,
        ))

    return features


def read_and_extract(
    mzml_path: Path,
    annotations: List,
    config: dict,
) -> Tuple[List[MS1Scan], List]:
    """Read MS1 scans and extract features for a single mzML file.

    Convenience wrapper that calls :func:`read_ms1_scans` followed by
    :func:`extract_features` on the resulting scans.

    Args:
        mzml_path: Path to the mzML file on disk.
        annotations: List of AnnotatedPrecursor objects for this file.
        config: Configuration dict passed through to the reader and
            feature extractor.

    Returns:
        A tuple ``(ms1_scans, features)`` where ``ms1_scans`` is the list
        of :class:`MS1Scan` objects read from the file, and ``features``
        is the list of :class:`Feature` objects extracted from those
        scans.
    """
    ms1_scans = read_ms1_scans(mzml_path, config)
    features = extract_features(ms1_scans, annotations, config, str(mzml_path))
    return ms1_scans, features


@dataclass
class Feature:
    """A pre-extracted feature from a light-only precursor.

    Represents the most intense peak found near the expected precursor m/z
    within a retention time window for a given annotation.

    Attributes:
        mz: Observed m/z value of the selected peak.
        rt_sec: Retention time of the source scan in seconds.
        rt_min: Retention time of the source scan in minutes.
        intensity: Intensity of the selected peak.
        charge: Precursor charge state from the annotation.
        isotope_label_type: Isotope label type, e.g. ``"light"``.
        scan_number: Scan number of the source MS1 scan.
        file_path: Path string of the source mzML file.
    """
    mz: float
    rt_sec: float
    rt_min: float
    intensity: float
    charge: int
    isotope_label_type: str
    scan_number: int
    file_path: str
