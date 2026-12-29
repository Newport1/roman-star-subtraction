"""Read L2 ImageModel pixels in their unresampled detector frame."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import warnings

import numpy as np


REFERENCE_BORDER = 4
VARIANCE_FIELDS = ("var_poisson", "var_rnoise", "var_flat")


@dataclass(frozen=True)
class Exposure:
    """A view of the archive arrays, valid while the parent data model is open."""

    science: np.ndarray
    error: np.ndarray
    dq: np.ndarray
    auxiliary_dq: dict[str, np.ndarray]
    variance: dict[str, np.ndarray]
    valid: np.ndarray
    wcs: object
    metadata: dict

    def cutout(self, x, y, size):
        if size < 3 or size % 2 != 1:
            raise ValueError("Cutout size must be odd and at least 3 pixels")
        if not np.isfinite([x, y]).all():
            raise ValueError("Cutout coordinates must be finite")
        x0 = int(np.floor(x + 0.5)) - size // 2
        y0 = int(np.floor(y + 0.5)) - size // 2
        height, width = self.science.shape
        if x0 < 0 or y0 < 0 or x0 + size > width or y0 + size > height:
            raise ValueError("Cutout would cross the calibrated image boundary")
        region = np.s_[y0:y0 + size, x0:x0 + size]
        return ExposureCutout(
            science=self.science[region].copy(),
            error=self.error[region].copy(),
            dq=self.dq[region].copy(),
            auxiliary_dq={key: value[region].copy() for key, value in self.auxiliary_dq.items()},
            variance={key: value[region].copy() for key, value in self.variance.items()},
            valid=self.valid[region].copy(),
            wcs=self.wcs,
            origin_xy=(x0, y0),
        )


@dataclass(frozen=True)
class ExposureCutout:
    science: np.ndarray
    error: np.ndarray
    dq: np.ndarray
    auxiliary_dq: dict[str, np.ndarray]
    variance: dict[str, np.ndarray]
    valid: np.ndarray
    wcs: object
    origin_xy: tuple[int, int]

    def sky_coordinates(self, x, y):
        """Convert zero-based cutout x,y into ICRS degrees via the L2 GWCS."""
        return sky_coordinates(self.wcs, x + self.origin_xy[0], y + self.origin_xy[1])


def detector_coordinates(x, y):
    """Convert L2 science x,y to zero-based STPSF full detector x,y."""
    return x + REFERENCE_BORDER, y + REFERENCE_BORDER


def sky_coordinates(wcs, x, y):
    ra, dec = (float(value) for value in wcs(x, y))
    if not np.isfinite([ra, dec]).all() or not -90.0 <= dec <= 90.0:
        raise ValueError("GWCS returned invalid celestial coordinates")
    return ra % 360.0, dec


def check_wcs(wcs, x, y, tolerance=0.01):
    ra, dec = sky_coordinates(wcs, x, y)
    inverse = tuple(float(value) for value in wcs.invert(ra, dec))
    error = float(np.hypot(inverse[0] - x, inverse[1] - y))
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f"GWCS round trip error {error:.6g} pixels at ({x:g}, {y:g})")
    return {"x": x, "y": y, "ra_deg": ra, "dec_deg": dec, "roundtrip_error_px": error}


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_exposure(model, *, bad_bits, expected_shape=(4088, 4088)):
    """Validate aligned L2 arrays and derive a mask without changing the observations."""
    science = np.asarray(model.data)
    error = np.asarray(model.err)
    dq = np.asarray(model.dq)
    variance = {key: np.asarray(array) for key in VARIANCE_FIELDS
                if (array := getattr(model, key, None)) is not None}
    dq2 = getattr(model, "dq2", None)
    auxiliary_dq = {"dq2": np.asarray(dq2)} if dq2 is not None else {}
    if science.ndim != 2 or science.shape != expected_shape:
        raise ValueError(f"Expected L2 science shape {expected_shape}, got {science.shape}")
    if any(array.shape != science.shape
           for array in (error, dq, *variance.values(), *auxiliary_dq.values())):
        raise ValueError("L2 science, ERR, DQ, and variance arrays must have the same shape")
    if not np.issubdtype(dq.dtype, np.unsignedinteger):
        raise ValueError(f"L2 DQ array must be an unsigned integer bitmask, got {dq.dtype}")
    valid = (dq & bad_bits) == 0
    valid &= np.isfinite(science) & np.isfinite(error) & (error > 0)
    if not np.any(valid):
        raise ValueError("L2 image has no finite, positive-error pixels that pass the DQ mask")

    meta = model.meta
    instrument = meta.instrument
    wcs = getattr(meta, "wcs", None)
    if not callable(wcs) or not callable(getattr(wcs, "invert", None)):
        raise ValueError("L2 image lacks an invertible GWCS")
    detector = str(instrument.detector)
    filter_name = str(instrument.optical_element)
    if not detector.startswith("WFI") or not filter_name.startswith("F"):
        raise ValueError(f"Expected Roman WFI imaging, got {detector}/{filter_name}")
    program = getattr(meta, "program", None)
    observation = getattr(meta, "observation", None)
    ref_file = getattr(meta, "ref_file", None)
    crds = getattr(ref_file, "crds", None)
    wcs_info = getattr(meta, "wcsinfo", None)
    metadata = {
        "detector": detector,
        "filter": filter_name,
        "filename": str(getattr(meta, "filename", "")),
        "data_unit": str(getattr(meta, "bunit_data", None) or "DN/s"),
        "error_unit": str(getattr(meta, "bunit_err", None) or "DN/s"),
        "program": str(getattr(observation, "program", None) or getattr(program, "program", "")),
        "program_category": str(getattr(program, "category", "")),
        "visit": str(getattr(observation, "visit", "")),
        "visit_id": str(getattr(observation, "visit_id", "")),
        "pipeline_version": str(getattr(meta, "calibration_software_version", "")),
        "crds_context": str(getattr(crds, "context", "")),
        "roll_ref_deg": (float(wcs_info.roll_ref)
                         if getattr(wcs_info, "roll_ref", None) is not None else None),
        "variance_fields": list(variance),
        "auxiliary_dq_fields": list(auxiliary_dq),
        "shape_yx": list(science.shape),
        "masked_pixel_count": int(valid.size - np.count_nonzero(valid)),
    }
    return Exposure(science, error, dq, auxiliary_dq, variance, valid, wcs, metadata)


def bad_pixel_bits():
    from roman_datamodels import dqflags

    return int(dqflags.pixel["DO_NOT_USE"] | dqflags.pixel["SATURATED"])


def dq_counts(dq):
    """Count each present flag, including flags retained on usable pixels."""
    from roman_datamodels import dqflags

    counts = {}
    for flag in dqflags.pixel:
        count = int(np.count_nonzero(dq & flag.value)) if flag.value else 0
        if count:
            counts[flag.name] = count
    return counts


def select_stars(exposure, size, count=5, tile_size=512):
    """Rank isolated detections using local noise, leaving pixel values untouched."""
    from photutils.detection import DAOStarFinder
    from photutils.utils.exceptions import NoDetectionsWarning

    height, width = exposure.science.shape
    margin = size // 2 + 1
    candidates = []
    overlap = 16
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            y0 = max(0, top - overlap)
            x0 = max(0, left - overlap)
            region = np.s_[y0:top + tile_size + overlap, x0:left + tile_size + overlap]
            valid = exposure.valid[region]
            if valid.mean() < 0.5:
                continue
            data = exposure.science[region].astype(np.float64)
            sample = data[valid]
            background = np.median(sample)
            noise = max(1.4826 * np.median(np.abs(sample - background)),
                        float(np.median(exposure.error[region][valid])))
            finder = DAOStarFinder(threshold=12 * noise, fwhm=2.1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", NoDetectionsWarning)
                sources = finder(np.where(valid, data - background, 0.0), mask=~valid)
            if sources is None:
                continue
            for source in sources:
                x = float(source["x_centroid"]) + x0
                y = float(source["y_centroid"]) + y0
                if not (max(left, margin) <= x < min(left + tile_size, width - margin)
                        and max(top, margin) <= y < min(top + tile_size, height - margin)):
                    continue
                candidates.append((float(source["peak"]) / noise, x, y))

    selected = []
    for score, x, y in sorted(candidates, key=lambda candidate: (-candidate[0], candidate[2], candidate[1])):
        if not np.isfinite(score) or score < 20:
            continue
        if any(np.hypot(x - old_x, y - old_y) < size for old_x, old_y in selected):
            continue
        if any(other_score >= score / 5 and 0 < np.hypot(x - other_x, y - other_y) < 12
               for other_score, other_x, other_y in candidates):
            continue
        cutout = exposure.cutout(x, y, size)
        center = size // 2
        core = cutout.valid[center - 2:center + 3, center - 2:center + 3]
        if not np.all(core) or cutout.valid.mean() < 0.85:
            continue
        selected.append((x, y))
        if len(selected) == count:
            break
    return selected
