"""Per-exposure (L2) vetting of leads found in the L3 coadds.

Two stages:

1. Catalogue stage (every lead, no downloads). For each L2 exposure whose footprint covers a lead,
   the exposure's own source catalogue is searched for a detection at the lead position. PSF flux,
   S/N, flags, detector and start time are recorded, together with the exposure's 5-sigma point-source
   depth (from the PSF-flux errors of its faint sources) so that a missing detection can be judged.
2. Image stage (prioritised leads, within a download budget). Forced aperture photometry on the
   ``_cal`` images themselves at the lead position, with the data-quality (DQ) array read in the
   aperture, so non-detections and masked pixels are measured rather than inferred.

Each lead is then classified (see ``classify``) as one of: consistent, single-exposure (cosmic ray or
persistence), single-detector, moving, variable within the visit, coadd-photometry artefact,
not detected in the exposures, or no coverage.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AB_NJY = 31.4  # AB magnitude of 1 nJy
SETTINGS = {
    "match_arcsec": 0.4,  # a detection within this of the lead counts as the lead
    "coadd_offset_min_depth_margin": 1.0,  # Kron comparison only for sources >= 1 mag above the exposure 5-sigma depth
    "zp_max_abs": 0.3,  # a local zero-point tie larger than this (mag) is not applied
    "zp_max_scatter": 0.15,  # ... nor one whose stars disagree by more than this (robust sigma, mag)
    "track_arcsec": 2.0,  # wider search used to look for a moving source
    "edge_margin_arcsec": 2.0,  # a lead closer than this to the exposure edge does not count as covered
    "detect_snr": 5.0,
    "expect_margin_mag": 0.75,  # an exposure "should" detect the lead if its coadd mag is this much brighter than the exposure depth
    "single_max_fraction": 0.34,  # detected in at most this fraction of the exposures that should see it -> sporadic
    "variability_chi2": 10.0,
    "variability_min_amplitude_mag": 0.3,  # 10th-90th percentile range
    "systematic_floor": 0.03,  # fractional flux error added in quadrature for the variability test
    "motion_min_arcsec": 0.15,  # minimum displacement over the visit for "moving"
    "min_dither_pixels": 3.0,
    "bad_dq_fraction": 0.5,  # unusable DQ in at least this fraction of the covering exposures -> detector defect  # detections spread over fewer pixels than this sit on a fixed detector feature
    "astrometric_floor_arcsec": 0.02,
    "motion_snr": 5.0,
    "coadd_offset_mag": 0.5,  # coadd vs median exposure magnitude difference flagged as a coadd artefact
    "depth_faint_quantile": 0.1,
    "calibration_radius_arcsec": 60.0,
    "calibration_mag_range": [18.0, 23.0],
    "calibration_min_stars": 5,
}
FILTERS = ("F062", "F146", "F158", "F213")
CAT_COLUMNS = ["ra_psf", "dec_psf", "ra", "dec", "psf_flux", "psf_flux_err", "kron_flux", "aper02_flux", "aper02_flux_err",
               "x_psf", "y_psf", "sharpness", "fwhm", "is_extended", "warning_flags", "image_flags", "psf_flags"]


@dataclass
class Exposure:
    name: str  # e.g. r0106001001001003001_0005_wfi16_f158
    path: Path  # its _cat.parquet
    filter_name: str
    detector: str
    start_time: str
    mjd: float
    polygon: np.ndarray  # (n, 2) ra, dec


def exposure_name(path):
    return Path(path).name.replace("_cat.parquet", "")


def read_exposures(raw_dir, program_prefix="r01060"):
    """Footprint and metadata of every local L2 exposure catalogue."""
    import pyarrow.parquet as pq
    from astropy.time import Time

    out = []
    for path in sorted(Path(raw_dir).glob(f"{program_prefix}*_wfi??_f???_cat.parquet")):
        md = pq.read_schema(path).metadata
        region = md[b"roman.meta.wcsinfo.s_region"].decode().split()[2:]
        start = md.get(b"roman.meta.exposure.start_time", b"").decode()
        name = exposure_name(path)
        m = re.search(r"_(wfi\d\d)_(f\d{3})$", name)
        out.append(Exposure(name, path, m.group(2).upper(), m.group(1).upper(), start,
                            float(Time(start).mjd) if start else np.nan,
                            np.array(region, float).reshape(-1, 2)))
    return out


def _tangent(ra, dec, ra0, dec0):
    """Local tangent-plane offsets in arcsec (east, north)."""
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    dx = (ra - ra0 + 540) % 360 - 180
    return dx * np.cos(np.radians(dec0)) * 3600, (dec - dec0) * 3600


def inside_polygon(polygon, ra, dec, margin_arcsec=0.0):
    """True if (ra, dec) is inside the footprint and at least `margin_arcsec` from every edge."""
    from matplotlib.path import Path as MPath

    x, y = _tangent(polygon[:, 0], polygon[:, 1], ra, dec)
    poly = np.column_stack([x, y])
    if not MPath(poly).contains_point((0.0, 0.0)):
        return False
    if margin_arcsec <= 0:
        return True
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
        seg = np.array([x2 - x1, y2 - y1])
        t = np.clip(-(x1 * seg[0] + y1 * seg[1]) / max(seg @ seg, 1e-12), 0, 1)
        if np.hypot(x1 + t * seg[0], y1 + t * seg[1]) < margin_arcsec:
            return False
    return True


def exposure_depth(flux_err, snr=None):
    """5-sigma point-source depth (AB) from the PSF-flux errors of the exposure's faint sources."""
    snr = snr or SETTINGS["detect_snr"]
    err = np.asarray(flux_err, float)
    err = err[np.isfinite(err) & (err > 0)]
    if not len(err):
        return np.nan
    return float(AB_NJY - 2.5 * np.log10(snr * np.quantile(err, SETTINGS["depth_faint_quantile"])))


def load_reference(catalog_path, leads, radius_arcsec=None):
    """Compact point sources of the L3 master catalogue near the leads, for local relative calibration."""
    import pyarrow.parquet as pq
    from scipy.spatial import cKDTree

    from .catalogs import unit_vectors

    radius_arcsec = radius_arcsec or SETTINGS["calibration_radius_arcsec"]
    columns = ["ra", "dec", "F158_is_extended"] + [f"{b}_kron_abmag" for b in FILTERS]
    table = pq.read_table(catalog_path, columns=columns)
    cols = {c: table[c].to_numpy(zero_copy_only=False) for c in columns}
    tree = cKDTree(unit_vectors(cols["ra"], cols["dec"]))
    chord = 2 * np.sin(np.radians(radius_arcsec * 1.2 / 3600) / 2)
    near = set()
    for lead in leads:
        near.update(tree.query_ball_point(unit_vectors([lead["ra"]], [lead["dec"]])[0], chord))
    idx = np.array(sorted(near), dtype=int)
    keep = idx[~cols["F158_is_extended"][idx].astype(bool)]
    return {c: np.asarray(v[keep], dtype=float) for c, v in cols.items() if c != "F158_is_extended"}


def local_calibration(cat, ra, dec, kron_mag, dx, dy, reference, filter_name):
    """Median astrometric offset (exposure - L3, arcsec) and magnitude offset (exposure kron - L3 kron)
    of compact, unflagged stars within SETTINGS['calibration_radius_arcsec'] of the lead.

    Subtracting them removes per-exposure WCS and zero-point differences, which otherwise look like
    motion, variability or a coadd offset.
    """
    radius = SETTINGS["calibration_radius_arcsec"]
    lo, hi = SETTINGS["calibration_mag_range"]
    use = (np.hypot(dx, dy) <= radius) & (np.hypot(dx, dy) > 1.0) & ~cat["is_extended"].astype(bool) \
        & (cat["psf_flags"] == 0) & (cat["image_flags"] == 0) & np.isfinite(kron_mag) & (kron_mag > lo) & (kron_mag < hi)
    if use.sum() < SETTINGS["calibration_min_stars"]:
        return {"n_calibration_stars": int(use.sum())}
    rdx, rdy = _tangent(reference["ra"], reference["dec"], float(np.median(ra[use])), float(np.median(dec[use])))
    edx, edy = _tangent(ra[use], dec[use], float(np.median(ra[use])), float(np.median(dec[use])))
    from scipy.spatial import cKDTree

    tree = cKDTree(np.column_stack([rdx, rdy]))
    dist, j = tree.query(np.column_stack([edx, edy]), distance_upper_bound=0.3)
    ok = np.isfinite(dist)
    if ok.sum() < SETTINGS["calibration_min_stars"]:
        return {"n_calibration_stars": int(ok.sum())}
    jj = j[ok]
    east = edx[ok] - rdx[jj]
    north = edy[ok] - rdy[jj]
    ref_mag = reference[f"{filter_name}_kron_abmag"][jj]
    dmag = kron_mag[use][ok] - ref_mag
    dmag = dmag[np.isfinite(dmag)]
    out = {"n_calibration_stars": int(ok.sum()), "astrom_east_corr": round(float(np.median(east)), 4),
           "astrom_north_corr": round(float(np.median(north)), 4)}
    if len(dmag) >= SETTINGS["calibration_min_stars"]:
        zp = float(np.median(dmag))
        scatter = float(1.4826 * np.median(np.abs(dmag - zp)))
        out["zp_scatter"] = round(scatter, 4)
        # Kron magnitudes of a handful of stars on a steep background (the NGC 1316 halo) can be off by
        # most of a magnitude; such a tie is recorded but not applied.
        if abs(zp) <= SETTINGS["zp_max_abs"] and scatter <= SETTINGS["zp_max_scatter"]:
            out["zp_corr"] = round(zp, 4)
        else:
            out["zp_corr_rejected"] = round(zp, 4)
    return out


def catalogue_stage(leads, exposures, reference=None, log=print):
    """Rows (one per lead x covering exposure) from the exposures' own catalogues."""
    import pyarrow.parquet as pq

    rows = []
    for k, exposure in enumerate(exposures):
        covered = [lead for lead in leads
                   if inside_polygon(exposure.polygon, lead["ra"], lead["dec"], SETTINGS["edge_margin_arcsec"])]
        if not covered:
            continue
        table = pq.read_table(exposure.path, columns=CAT_COLUMNS)
        cat = {c: table[c].to_numpy(zero_copy_only=False) for c in table.column_names}
        ra = np.where(np.isfinite(cat["ra_psf"]), cat["ra_psf"], cat["ra"])
        dec = np.where(np.isfinite(cat["dec_psf"]), cat["dec_psf"], cat["dec"])
        depth = exposure_depth(cat["psf_flux_err"])
        kron_mag = np.where(cat["kron_flux"] > 0, AB_NJY - 2.5 * np.log10(np.abs(cat["kron_flux"]) + 1e-30), np.nan)
        for lead in covered:
            dx, dy = _tangent(ra, dec, lead["ra"], lead["dec"])
            sep = np.hypot(dx, dy)
            row = {"lead": lead["key"], "exposure": exposure.name, "filter": exposure.filter_name,
                   "detector": exposure.detector, "start_time": exposure.start_time, "mjd": exposure.mjd,
                   "depth5_ab": round(depth, 3), "detected": False,
                   "footprint_ra": round(float(np.mean(exposure.polygon[:, 0])), 7),
                   "footprint_dec": round(float(np.mean(exposure.polygon[:, 1])), 7)}
            if reference is not None:
                row.update(local_calibration(cat, ra, dec, kron_mag, dx, dy, reference, exposure.filter_name))
            near = np.flatnonzero(sep <= SETTINGS["track_arcsec"])
            if len(near):
                corrected = np.hypot(dx[near] - row.get("astrom_east_corr", 0.0), dy[near] - row.get("astrom_north_corr", 0.0))
                j = near[np.argmin(corrected)]
                flux, err = float(cat["psf_flux"][j]), float(cat["psf_flux_err"][j])
                east = float(dx[j]) - row.get("astrom_east_corr", 0.0)
                north = float(dy[j]) - row.get("astrom_north_corr", 0.0)
                zp = row.get("zp_corr", 0.0)
                row.update({"sep_arcsec": round(float(np.hypot(east, north)), 3), "d_east_arcsec": round(east, 4),
                            "d_north_arcsec": round(north, 4), "psf_flux_njy": flux * 10 ** (0.4 * zp),
                            "psf_flux_err_njy": err * 10 ** (0.4 * zp),
                            "snr": flux / err if err > 0 else np.nan,
                            "mag_ab": AB_NJY - 2.5 * np.log10(flux) - zp if flux > 0 else np.nan,
                            "kron_mag_ab": float(kron_mag[j]) - zp,
                            "sharpness": float(cat["sharpness"][j]), "fwhm_pix": float(cat["fwhm"][j]),
                            "is_extended": bool(cat["is_extended"][j]), "warning_flags": int(cat["warning_flags"][j]),
                            "image_flags": int(cat["image_flags"][j]), "psf_flags": int(cat["psf_flags"][j]),
                            "x": float(cat["x_psf"][j]), "y": float(cat["y_psf"][j])})
                row["detected"] = bool(row["sep_arcsec"] <= SETTINGS["match_arcsec"] and row["snr"] >= SETTINGS["detect_snr"])
            rows.append(row)
        if log and (k + 1) % 200 == 0:
            log(f"  {k + 1}/{len(exposures)} exposure catalogues, {len(rows)} lead-exposure rows")
    return rows


# --------------------------------------------------------------------------- image stage

def plan_downloads(leads, coverage, budget_bytes, size_of, priority):
    """Greedy: add whole leads (all their covering exposures) in priority order while the new bytes fit."""
    chosen, files, total = [], set(), 0
    for key in sorted(leads, key=priority):
        new = set(coverage.get(key, ())) - files
        extra = sum(size_of(n) for n in new)
        if not coverage.get(key) or total + extra > budget_bytes:
            continue
        chosen.append(key)
        files |= new
        total += extra
    return chosen, sorted(files), total


def plan_subset(rows, order, per_band, have, size_of, budget_bytes, *, full=()):
    """Exposures to measure for leads checked on a subset: per lead (in `order`) and band, up to
    `per_band` exposures, taking first those already on disk or already chosen for an earlier lead, then
    the rest spread evenly in time. Leads in `full` take every exposure. A lead whose new files would
    exceed the budget gets no new files but is still measured on the exposures already on disk.
    Returns (leads planned, exposures chosen, new bytes)."""
    by = {}
    for r in rows:
        by.setdefault(r["lead"], {}).setdefault(r["filter"], []).append((float(r["mjd"]), r["exposure"]))
    chosen, planned, total = set(), [], 0
    for key in order:
        pick = set()
        limit = 10 ** 9 if key in full else per_band
        for band, items in sorted(by.get(key, {}).items()):
            names = [n for _, n in sorted(items)]
            ready = [n for n in names if n in have or n in chosen]
            pick |= set(ready[:limit])
            rest = [n for n in names if n not in have and n not in chosen]
            need = min(limit - len(ready[:limit]), len(rest))
            if need > 0:
                spread = np.unique(np.round(np.linspace(0, len(rest) - 1, need)).astype(int))
                pick |= {rest[i] for i in spread}
        extra = sum(size_of(n) for n in pick - chosen - have)
        if total + extra > budget_bytes:
            pick, extra = {n for n in pick if n in have or n in chosen}, 0
        if not pick:
            continue
        planned.append(key)
        chosen |= pick
        total += extra
    return planned, chosen, total


def forced_photometry_cal(cal_path, targets, *, radius_arcsec=0.2, annulus_arcsec=(2.4, 2.8)):
    """Forced aperture photometry on one L2 _cal image (same aperture as the catalogue's aper02).

    Returns one dict per target (key, ra, dec): flux and error in nJy (DN/s converted with the
    image's own MJy/sr conversion and pixel area), bitwise-OR of the DQ values in the aperture,
    and the number of flagged aperture pixels.
    """
    import asdf
    from photutils.aperture import CircularAnnulus, CircularAperture

    out = []
    with asdf.open(cal_path, lazy_load=True, memmap=False) as af:
        model = af["roman"]
        wcs = model["meta"]["wcs"]
        photometry = model["meta"]["photometry"]
        to_njy = float(photometry["conversion_megajanskys"]) * float(photometry["pixel_area"]) * 1e15
        data = np.asarray(model["data"], dtype=float)
        err = np.asarray(model["err"], dtype=float)
        dq = np.asarray(model["dq"])
        scale = 0.11
        for target in targets:
            x, y = wcs.invert(target["ra"], target["dec"])
            x, y = float(x), float(y)
            r, (a0, a1) = radius_arcsec / scale, (annulus_arcsec[0] / scale, annulus_arcsec[1] / scale)
            ny, nx = data.shape
            base = {"lead": target["key"], "x": x, "y": y}
            if not (a1 < x < nx - a1 - 1 and a1 < y < ny - a1 - 1):
                out.append({**base, "status": "off image"})
                continue
            ap = CircularAperture((x, y), r=r).to_mask(method="exact")
            an = CircularAnnulus((x, y), r_in=a0, r_out=a1).to_mask(method="center")
            weights = ap.data
            sub, sub_err = ap.cutout(data, fill_value=np.nan), ap.cutout(err, fill_value=np.nan)
            sub_dq = ap.cutout(dq, fill_value=0)
            in_ap = weights > 0
            dq_or = int(np.bitwise_or.reduce(sub_dq[in_ap].astype(np.int64))) if in_ap.any() else 0
            # The saturation exception is per pixel: DO_NOT_USE on a saturated pixel is the saturated
            # core, but DO_NOT_USE on an unsaturated pixel of the same aperture is still a defect.
            dq_unusable = int(np.bitwise_or.reduce(unusable_dq_pixels(sub_dq[in_ap]))) if in_ap.any() else 0
            n_flag = int(np.count_nonzero(sub_dq[in_ap]))
            bg_values = an.get_values(data)
            bg_dq = an.get_values(dq)
            bg_values = bg_values[(bg_dq == 0) & np.isfinite(bg_values)]
            bg = float(np.median(bg_values)) if len(bg_values) > 10 else np.nan
            good = in_ap & np.isfinite(sub) & np.isfinite(sub_err)
            if not np.isfinite(bg):
                out.append({**base, "status": "no background"})
                continue
            if weights[good].sum() < 0.9 * weights[in_ap].sum():
                out.append({**base, "status": "too few valid aperture pixels"})
                continue
            flux = float(np.sum((sub - bg)[good] * weights[good]))
            ferr = float(np.sqrt(np.sum((sub_err[good] * weights[good]) ** 2)))
            centroid = _centroid_offset(data, dq, wcs, x, y, bg, target["ra"], target["dec"])
            out.append({**base, **centroid, "status": "ok", "flux_njy": flux * to_njy, "flux_err_njy": ferr * to_njy,
                        "snr": flux / ferr if ferr > 0 else np.nan, "dq_or": dq_or, "dq_unusable": dq_unusable, "dq_flagged_pixels": n_flag,
                        "aperture_pixels": int(in_ap.sum())})
    return out


def _centroid_offset(data, dq, wcs, x, y, bg, ra, dec, half=4, iterations=5):
    """Flux-weighted centroid in a (2*half+1)^2 box after background subtraction, re-centred on the
    previous estimate a few times (a fixed box biases the centroid towards its centre), as east/north
    offsets (arcsec) from (ra, dec) through the image WCS. NaN when the box is flagged or has no flux."""
    nan = {"centroid_d_east_arcsec": np.nan, "centroid_d_north_arcsec": np.nan}
    cx, cy = x, y
    for _ in range(iterations):
        xi, yi = int(round(cx)), int(round(cy))
        if abs(xi - x) > half or abs(yi - y) > half:
            return nan
        box = data[yi - half:yi + half + 1, xi - half:xi + half + 1] - (bg if np.isfinite(bg) else 0.0)
        flags = dq[yi - half:yi + half + 1, xi - half:xi + half + 1]
        if box.shape != (2 * half + 1, 2 * half + 1) or not np.isfinite(box).all() or np.any(unusable_dq_pixels(flags)):
            return nan
        w = np.clip(box, 0, None)
        if w.sum() <= 0:
            return nan
        yy, xx = np.mgrid[yi - half:yi + half + 1, xi - half:xi + half + 1]
        cx, cy = float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum())
    cra, cdec = wcs(cx, cy)
    east, north = _tangent(np.array([float(cra)]), np.array([float(cdec)]), ra, dec)
    return {"centroid_d_east_arcsec": float(east[0]), "centroid_d_north_arcsec": float(north[0])}

# --------------------------------------------------------------------------- classification

def _weighted_chi2(flux, err):
    flux, err = np.asarray(flux, float), np.asarray(err, float)
    err = np.hypot(err, SETTINGS["systematic_floor"] * np.abs(flux))
    w = 1 / err ** 2
    mean = np.sum(w * flux) / np.sum(w)
    return float(np.sum(w * (flux - mean) ** 2) / max(len(flux) - 1, 1)), mean


def motion_fit(times_mjd, d_east, d_north, sigma_arcsec):
    """Least-squares linear motion over the visit: (displacement over the time span in arcsec, significance)."""
    t = (np.asarray(times_mjd, float) - np.mean(times_mjd)) * 24.0  # hours
    if len(t) < 3 or np.ptp(t) <= 0:
        return 0.0, 0.0
    design = np.column_stack([np.ones_like(t), t])
    span = np.ptp(t)
    speeds, errors = [], []
    for d in (np.asarray(d_east, float), np.asarray(d_north, float)):
        coef, *_ = np.linalg.lstsq(design, d, rcond=None)
        resid = d - design @ coef
        s = max(np.std(resid, ddof=2) if len(t) > 2 else sigma_arcsec, sigma_arcsec)
        cov = s ** 2 * np.linalg.inv(design.T @ design)
        speeds.append(coef[1])
        errors.append(np.sqrt(cov[1, 1]))
    speed = float(np.hypot(*speeds))
    speed_err = float(np.hypot(*errors)) / np.sqrt(2)
    return speed * span, speed / speed_err if speed_err > 0 else 0.0


def _num(value, default=0.0):
    try:
        return float(value) if value not in (None, "") and np.isfinite(float(value)) else default
    except (TypeError, ValueError):
        return default


def _detector_xy(r):
    """Detector position of a detection: the forced centroid when the row carries a forced measurement,
    otherwise the catalogue position. A forced row's catalogue x/y may belong to a neighbour found within
    the wider tracking radius, so they are never used for it."""
    keys = ("forced_x", "forced_y") if r.get("forced_status") == "ok" else ("x", "y")
    x, y = _num(r.get(keys[0]), np.nan), _num(r.get(keys[1]), np.nan)
    return (x, y) if np.isfinite(x) and np.isfinite(y) else None


def pixel_spread(detections):
    """(pixel spread, dither spread in pixels) of the detections on the detector with the most of them.

    The pixel spread is the range of the detections' detector positions; the dither spread is the
    range of the exposures' footprint centres on the sky, in 0.11″ pixels. A sky source moves on the
    detector by about the dither; a detector feature does not move at all.
    """
    by_detector = {}
    for r in detections:
        xy = _detector_xy(r)
        if xy is not None:
            by_detector.setdefault(r["detector"], []).append((r, xy))
    if not by_detector:
        return np.nan, np.nan
    pairs = max(by_detector.values(), key=len)
    if len(pairs) < 2:
        return np.nan, np.nan
    group = [r for r, _ in pairs]
    p = np.array([xy for _, xy in pairs])
    pixels = float(np.hypot(*np.ptp(p, axis=0)))
    if all(r.get("footprint_ra") not in (None, "") for r in group):
        fra = np.array([float(r["footprint_ra"]) for r in group])
        fdec = np.array([float(r["footprint_dec"]) for r in group])
        east, north = _tangent(fra, fdec, fra[0], fdec[0])
        dither = float(np.hypot(np.ptp(east), np.ptp(north))) / 0.11
    else:
        dither = np.nan
    return pixels, dither


def classify(lead, rows):
    """Verdict for one lead; see _classify. Adds a note when the source is saturated in some exposures."""
    verdict, detail = _classify(lead, rows)
    if detail.get("n_saturated"):
        detail["why"] = f"{detail.get('why', '')} (core saturated in {detail['n_saturated']} of {len(rows)} exposures)"
    return verdict, detail


def _classify(lead, rows):
    """Verdict for one lead from its per-exposure rows (catalogue or image stage).

    `lead` carries the coadd magnitudes (`F062_kron_abmag` ...) when the lead is a Roman source.
    Rows need: filter, detector, mjd, detected, depth5_ab, and for detections snr, psf_flux_njy,
    psf_flux_err_njy, mag_ab, d_east_arcsec, d_north_arcsec.
    Returns (verdict, details dict).
    """
    if not rows:
        return "no coverage", {}
    detected = [r for r in rows if r["detected"]]
    detail = {"n_covering": len(rows), "n_detected": len(detected),
              "detectors_covering": sorted({r["detector"] for r in rows}),
              "detectors_detected": sorted({r["detector"] for r in detected})}
    expected = []
    for r in rows:
        mag = lead.get(f"{r['filter']}_kron_abmag")
        if mag is not None and np.isfinite(mag) and np.isfinite(r["depth5_ab"]):
            if mag < r["depth5_ab"] - SETTINGS["expect_margin_mag"]:
                expected.append(r)
    n_expected = len(expected)
    n_expected_detected = sum(r["detected"] for r in expected)
    detail.update({"n_expected": n_expected, "n_expected_detected": n_expected_detected})
    # Only exposures that fail to detect the source count, and saturation alone does not make a defect
    # (a bright steady star can be saturated in its core).
    flagged = [r for r in rows if not r["detected"] and row_unusable(r)]
    detail["n_bad_dq"] = len(flagged)
    detail["n_saturated"] = sum(1 for r in rows if int(_num(r.get("dq_or"))) & 2)
    if flagged and len(flagged) >= SETTINGS["bad_dq_fraction"] * len(rows):
        names = sorted({n for r in flagged for n in dq_names(row_unusable(r)).split("|") if n})
        return "single-detector", {**detail, "why": f"the aperture sits on flagged detector pixels ({', '.join(names)}) "
                                                    f"in {len(flagged)} of {len(rows)} exposures: a detector defect"}
    if not detected:
        if n_expected:
            return "coadd-photometry artefact", {**detail, "why": f"0 of {n_expected} exposures deep enough to see the "
                                                                   "coadd source detect it"}
        return "not detected in exposures", {**detail, "why": "no single exposure detects anything at the position"}
    if len(detected) == 1:
        # Only exposures that should have seen the source count against a lone detection: those deep
        # enough for its coadd magnitude, or in the same band and deep enough for the flux it shows here.
        # Non-detections in insensitive bands (a red source in F062) say nothing.
        r = detected[0]
        flux = _num(r.get("psf_flux_njy"), np.nan)
        own_mag = AB_NJY - 2.5 * np.log10(flux) if np.isfinite(flux) and flux > 0 else np.nan
        should = [x for x in expected if x is not r]
        should += [x for x in rows if x is not r and id(x) not in {id(s) for s in should} and x["filter"] == r["filter"]
                   and np.isfinite(own_mag) and np.isfinite(x["depth5_ab"])
                   and own_mag < x["depth5_ab"] - SETTINGS["expect_margin_mag"]]
        detail["n_should_have_detected"] = len(should)
        name = r["exposure"] if "exposure" in r else r["detector"]
        if len(should) >= 2:
            return "single-exposure", {**detail, "why": f"only {name} ({r['filter']}) detects it although "
                                                        f"{len(should)} other exposures are deep enough; "
                                                        "cosmic ray or persistence"}
        return "insufficient evidence", {**detail, "why": f"one detection ({name}, {r['filter']}) and "
                                                          f"{len(should)} other exposure(s) deep enough to confirm "
                                                          "or refute it"}
    if n_expected >= 3 and n_expected_detected / n_expected <= SETTINGS["single_max_fraction"]:
        dets = {r["detector"] for r in detected}
        if len(dets) == 1 and len({r["detector"] for r in expected}) > 1:
            return "single-detector", {**detail, "why": f"detected only on {dets.pop()} although "
                                                        f"{len({r['detector'] for r in expected})} detectors cover it"}
        return "single-exposure", {**detail, "why": f"detected in {n_expected_detected} of {n_expected} exposures "
                                                    "deep enough to see it (sporadic)"}
    dets = {r["detector"] for r in detected}
    if len(dets) == 1 and len({r["detector"] for r in rows}) > 1 and n_expected_detected < n_expected:
        return "single-detector", {**detail, "why": f"detected only on {next(iter(dets))}"}
    # A fixed detector feature stays on the same pixel while the dithers move the sky; a real source
    # moves across pixels with the dithers but stays put on the sky.
    spread, dither = pixel_spread(detected)
    detail.update({"pixel_spread": round(spread, 2) if np.isfinite(spread) else None,
                   "dither_spread_pixels": round(dither, 1) if np.isfinite(dither) else None})
    if len(detected) >= 3 and np.isfinite(spread) and np.isfinite(dither) \
            and spread < SETTINGS["min_dither_pixels"] <= dither:
        return "single-detector", {**detail, "why": f"stays on the same detector pixel (spread {spread:.1f} px) while "
                                                    f"the pointing moves {dither:.0f} px: a fixed detector feature"}
    # Motion and variability use clean detections only (no PSF-fit or image flags), when enough remain.
    def finite(r, keys):
        return all(np.isfinite(_num(r.get(k), np.nan)) for k in keys)

    def cleaned(rows_):
        # No PSF-fit or image flags and no saturated core (unreliable fluxes and centroids); fall back
        # to unsaturated rows when fewer than three clean ones remain.
        clean_ = [r for r in rows_ if not int(_num(r.get("psf_flags"))) and not int(_num(r.get("image_flags")))
                  and not int(_num(r.get("dq_or"))) & 2]
        return clean_ if len(clean_) >= 3 else [r for r in rows_ if not int(_num(r.get("dq_or"))) & 2]

    # Motion needs astrometric offsets (catalogue matches); variability needs only flux, error and time,
    # so forced detections without a catalogue match still count for it.
    # At the image stage the forced centroid (measured on the pixels at the lead position) replaces the
    # nearest-catalogue-source offset, which can jump between the lead and a neighbour from exposure to exposure.
    image_stage = any(r.get("forced_status") not in (None, "", "nan") for r in rows)
    keys = ("forced_d_east_arcsec", "forced_d_north_arcsec") if image_stage else ("d_east_arcsec", "d_north_arcsec")
    clean = cleaned([r for r in detected if finite(r, keys + ("mjd",))])
    detail["motion_from"] = "forced centroid" if image_stage else "catalogue match"
    photometric = cleaned([r for r in detected if finite(r, ("psf_flux_njy", "psf_flux_err_njy", "mjd"))])
    detail["n_clean_detections"] = len(clean)
    detail["n_photometric_detections"] = len(photometric)
    if image_stage:
        # Same fit as the pixel-level candidate check: a zero point per filter/detector (centroids shift
        # between them with the PSF and pixel phase), a shared slope, errors scaled by the residual scatter.
        from .candidates import motion

        m = motion(rows)
        detail.update({"motion_rate_arcsec_per_hour": m.get("rate_arcsec_per_hour"),
                       "motion_arcsec_over_visit": m.get("total_shift_arcsec"),
                       "motion_significance": m.get("significance"), "motion_status": m.get("status")})
        if m.get("moving"):
            return "moving", {**detail, "why": f"forced centroid moves {m['rate_arcsec_per_hour']:.3f}″/h toward "
                                               f"PA {m['position_angle_deg']:.0f}° ({m['significance']:.0f}σ)"}
    elif len(clean) >= 3:
        sigma = SETTINGS["astrometric_floor_arcsec"]
        shift, significance = motion_fit([r["mjd"] for r in clean], [_num(r[keys[0]]) for r in clean],
                                         [_num(r[keys[1]]) for r in clean], sigma)
        detail.update({"motion_arcsec_over_visit": round(shift, 3), "motion_significance": round(significance, 1)})
        if shift >= SETTINGS["motion_min_arcsec"] and significance >= SETTINGS["motion_snr"]:
            return "moving", {**detail, "why": f"position drifts {shift:.2f}″ over the visit ({significance:.0f}σ)"}
    for band in FILTERS:
        group = [r for r in photometric if r["filter"] == band]
        if len(group) < 3:
            continue
        chi2, mean = _weighted_chi2([r["psf_flux_njy"] for r in group], [r["psf_flux_err_njy"] for r in group])
        mags = [r["mag_ab"] for r in group if np.isfinite(_num(r.get("mag_ab"), np.nan))]
        amplitude = float(np.subtract(*np.percentile(mags, [90, 10]))) if len(mags) >= 3 else 0.0
        detail[f"{band}_chi2"] = round(chi2, 2)
        detail[f"{band}_amplitude_mag"] = round(amplitude, 3)
        if chi2 >= SETTINGS["variability_chi2"] and amplitude >= SETTINGS["variability_min_amplitude_mag"] \
                and image_stage:
            # Pixel level: the variation has to appear within more than one detector; a spread that is only
            # between detectors is a calibration offset, and one varying detector is a detector effect.
            by_det = {}
            for r in group:
                by_det.setdefault(r.get("detector"), []).append(r)
            varying = [d for d, g in by_det.items() if len(g) >= 3 and _weighted_chi2(
                [r["psf_flux_njy"] for r in g], [r["psf_flux_err_njy"] for r in g])[0] >= SETTINGS["variability_chi2"]]
            detail[f"{band}_detectors_varying"] = ",".join(sorted(map(str, varying)))
            if len(varying) < 2:
                detail.setdefault("variability_note", []).append(  # reported in the "consistent" reason
                    f"{band}: " + (f"varies only within {varying[0]}" if varying else "spread is between detectors"))
                continue
        if chi2 >= SETTINGS["variability_chi2"] and amplitude >= SETTINGS["variability_min_amplitude_mag"]:
            return "variable within the visit", {**detail, "why": f"{band} flux chi2/dof {chi2:.1f}, "
                                                                  f"range {amplitude:.2f} mag over {len(group)} exposures"}
    offsets = {}
    for band in FILTERS:
        # Kron against Kron, both calibrated to the L3 catalogue with the neighbouring stars, so an
        # offset here is specific to this source.
        # Only exposures whose catalogue source is the lead itself (within match_arcsec): a forced
        # detection may carry the Kron magnitude of a neighbour found within the wider tracking radius.
        group = [r.get("kron_mag_ab", np.nan) for r in detected if r["filter"] == band
                 and _num(r.get("sep_arcsec"), np.inf) <= SETTINGS["match_arcsec"]]
        group = [g for g in group if g is not None and np.isfinite(g)]
        coadd = lead.get(f"{band}_kron_abmag")
        # Near the single-exposure limit only upward noise fluctuations are detected, which biases the
        # median of the detections bright: compare only bands where the source is well above that limit.
        depths = [_num(r.get("depth5_ab"), np.nan) for r in rows if r["filter"] == band]
        depth = float(np.nanmedian(depths)) if np.isfinite(depths).any() else np.nan
        if coadd is not None and np.isfinite(coadd) and np.isfinite(depth) \
                and coadd > depth - SETTINGS["coadd_offset_min_depth_margin"]:
            continue
        if group and coadd is not None and np.isfinite(coadd):
            offsets[band] = round(float(coadd - np.median(group)), 3)
    detail["coadd_minus_exposure_mag"] = offsets
    extended = lead.get("F158_is_extended") in (True, "True", "true", 1)
    bad = {b: o for b, o in offsets.items() if abs(o) >= SETTINGS["coadd_offset_mag"]}
    if bad and not extended:
        return "coadd-photometry artefact", {**detail, "why": "coadd magnitude differs from the exposures' median by "
                                             + ", ".join(f"{b} {o:+.2f}" for b, o in bad.items())}
    if n_expected >= 3 and n_expected_detected < n_expected / 2:
        return "coadd-photometry artefact", {**detail, "why": f"detected in only {n_expected_detected} of {n_expected} "
                                                              "exposures deep enough to see it"}
    return "consistent", {**detail, "why": f"detected in {len(detected)} of {len(rows)} covering exposures, "
                                           f"{len(dets)} detectors, steady"
                                           + ("".join(f"; {n}" for n in detail.pop("variability_note", [])))}


# --------------------------------------------------------------------------- driver

def read_leads(lead_dir):
    """Unique leads over every lead CSV: key, ra, dec, lists, coadd magnitudes."""
    leads = {}
    for path in sorted(Path(lead_dir).glob("leads_*.csv")):
        name = path.stem.replace("leads_", "")
        with path.open(encoding="utf-8") as stream:
            for r in csv.DictReader(stream):
                key = r.get("source_id") or f"{r['catalog']}:{r['id']}"
                lead = leads.setdefault(key, {"key": key, "ra": float(r["ra"]), "dec": float(r["dec"]), "lists": []})
                lead["lists"].append(name)
                for band in FILTERS:
                    value = r.get(f"{band}_kron_abmag")
                    if value not in (None, "") or f"{band}_kron_abmag" not in lead:
                        lead[f"{band}_kron_abmag"] = float(value) if value not in (None, "") else np.nan
                if r.get("F158_is_extended") not in (None, "") or "F158_is_extended" not in lead:
                    lead["F158_is_extended"] = r.get("F158_is_extended")
    return leads


VERDICT_COLUMNS = ["l2_verdict", "l2_n_covering", "l2_n_detected", "l2_n_expected", "l2_detail", "l2_stage"]


def annotate(lead_dir, verdicts):
    """Add/refresh the L2 verdict columns in every lead CSV."""
    for path in sorted(Path(lead_dir).glob("leads_*.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = [f for f in reader.fieldnames if f not in VERDICT_COLUMNS]
            rows = list(reader)
        for r in rows:
            key = r.get("source_id") or f"{r['catalog']}:{r['id']}"
            v = verdicts.get(key, {})
            r.update({"l2_verdict": v.get("verdict", ""), "l2_n_covering": v.get("n_covering", ""),
                      "l2_n_detected": v.get("n_detected", ""), "l2_n_expected": v.get("n_expected", ""),
                      "l2_detail": v.get("why", ""), "l2_stage": v.get("stage", "")})
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields + VERDICT_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)


def _write_rows(rows, path):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


def run_l2vet(lead_dir, raw_dir, out_dir, *, catalog_path=None, cal_rows=None, log=print):
    """Catalogue-stage vetting of every lead (and image-stage rows when given); writes tables and verdicts."""
    leads = read_leads(lead_dir)
    exposures = read_exposures(raw_dir)
    if log:
        log(f"{len(leads)} leads, {len(exposures)} L2 exposure catalogues")
    reference = load_reference(catalog_path, list(leads.values())) if catalog_path else None
    rows = catalogue_stage(list(leads.values()), exposures, reference=reference, log=log)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_rows(rows, out_dir / "per_exposure_catalogue.csv")
    by_lead = {}
    for r in rows:
        by_lead.setdefault(r["lead"], []).append(r)
    cal_by_lead = {}
    for r in cal_rows or []:
        cal_by_lead.setdefault(r["lead"], []).append(r)
    verdicts = {}
    for key, lead in leads.items():
        verdict, detail, stage = image_stage_verdict(lead, by_lead.get(key, []), cal_by_lead.get(key))
        verdicts[key] = {"verdict": verdict, "stage": stage, "lists": lead["lists"], **detail}
    annotate(lead_dir, verdicts)
    counts = {}
    for v in verdicts.values():
        for name in v["lists"]:
            counts.setdefault(name, {}).setdefault(v["verdict"], 0)
            counts[name][v["verdict"]] += 1
    summary = {"settings": SETTINGS, "exposures": len(exposures), "lead_exposure_rows": len(rows),
               "counts_by_list": counts, "verdicts": verdicts}
    (out_dir / "l2vet.json").write_text(json.dumps(summary, indent=2, default=_json_default) + "\n", encoding="utf-8")
    return summary


def image_stage_verdict(lead, catalogue_rows, image_rows):
    """(verdict, detail, stage) for one lead.

    The image stage (forced photometry on the _cal pixels) replaces the catalogue stage only when it
    measured every exposure the catalogue stage covers. A forced measurement that could not be made
    (position off the _cal image) is evidence of nothing and is left out, not counted as a non-detection.
    When any covering exposure has no image row or a missing _cal file, the catalogue verdict stands and
    the stage says how much of the image stage exists.
    """
    catalogue_verdict, catalogue_detail = classify(lead, catalogue_rows)
    if not image_rows:
        return catalogue_verdict, catalogue_detail, "catalogue"
    measured = [r for r in image_rows if r.get("forced_status") == "ok"]
    unmeasured = [r for r in image_rows if r.get("forced_status") not in ("ok", "off image", "not selected")]
    covered = {r["exposure"] for r in image_rows}
    absent = [r for r in catalogue_rows if r["exposure"] not in covered]
    if unmeasured or absent:
        gap = len(unmeasured) + len(absent)
        return catalogue_verdict, {**catalogue_detail, "image_stage_missing_exposures": gap}, \
            f"catalogue (image stage incomplete: {gap} of {len(catalogue_rows)} exposures missing)"
    if not measured:  # forced photometry impossible everywhere (aperture off or at the _cal edge)
        return catalogue_verdict, {**catalogue_detail, "n_off_cal_image": len(image_rows)}, \
            f"catalogue (image stage: position off or at the edge of all {len(image_rows)} _cal images)"
    verdict, detail = classify(lead, measured)
    n_skipped = sum(r.get("forced_status") == "not selected" for r in image_rows)
    detail.update({"catalogue_verdict": catalogue_verdict,
                   "n_off_cal_image": sum(r.get("forced_status") == "off image" for r in image_rows),
                   "n_not_selected": n_skipped})
    stage = f"image (subset: {len(image_rows) - n_skipped} of {len(image_rows)} exposures)" if n_skipped else "image"
    return verdict, detail, stage


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return str(value)


TEXT_FIELDS = {"lead", "exposure", "filter", "detector", "start_time", "detected", "catalogue_detected", "dq_flags",
               "forced_status", "is_extended"}


def read_cal_rows(path):
    """Image-stage rows written by the cal forced-photometry step, typed for `classify`."""
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            for k, value in list(r.items()):
                if k in TEXT_FIELDS:
                    continue
                try:
                    r[k] = float(value) if value not in (None, "") else np.nan
                except ValueError:
                    pass
            r["detected"] = str(r["detected"]) == "True"
            rows.append(r)
    return rows

# --------------------------------------------------------------------------- image stage driver

DQ_NAMES = {1: "DO_NOT_USE", 2: "SATURATED", 4: "JUMP_DET", 8: "DROPOUT", 16: "GW_AFFECTED_DATA", 32: "PERSISTENCE",
            64: "AD_FLOOR", 128: "OUTLIER", 256: "UNRELIABLE_ERROR", 512: "NON_SCIENCE", 1024: "DEAD", 2048: "HOT",
            4096: "WARM", 8192: "LOW_QE", 32768: "TELEGRAPH", 65536: "NONLINEAR"}
# Flags that make an aperture measurement unusable (a detection on such pixels is not trusted).
DQ_BAD = 1 | 2 | 8 | 32 | 128 | 512 | 1024 | 2048
LIST_PRIORITY = ("unmatched_bright", "single_band_bright", "motion_or_variability", "external_without_roman",
                 "extreme_colours")


def unusable_dq_pixels(values):
    """Per-pixel unusable bits: DQ_BAD, except that SATURATED and its DO_NOT_USE are dropped on the
    pixels that are themselves saturated."""
    values = np.asarray(values).astype(np.int64)
    bad = values & DQ_BAD
    return np.where(values & 2, bad & ~np.int64(1 | 2), bad)


def row_unusable(r):
    """Unusable DQ bits of a row: the per-pixel aggregate when the image stage measured it, otherwise the
    aperture OR with the saturation exception applied to the whole aperture (catalogue rows)."""
    value = _num(r.get("dq_unusable"), np.nan)
    if np.isfinite(value):
        return int(value)
    return unusable_dq(_num(r.get("dq_or")))


def unusable_dq(value):
    """DQ bits that make an aperture unusable. A saturated core (bright star) comes with DO_NOT_USE on the
    same pixels; that is a saturated star, not a defect, so neither bit counts when SATURATED is set."""
    value = int(value)
    bad = value & DQ_BAD
    if value & 2:
        bad &= ~(1 | 2)
    return bad


def dq_names(value):
    return "|".join(name for bit, name in DQ_NAMES.items() if int(value) & bit)


def lead_priority(lead, first=("34860", "449221")):
    if lead["key"] in first:
        return (0, first.index(lead["key"]))
    return (1, min(LIST_PRIORITY.index(n) if n in LIST_PRIORITY else len(LIST_PRIORITY) for n in lead["lists"]),
            lead["key"])


def merge_forced(r, f):
    """Image-stage row: the catalogue row `r` with the forced measurement `f` on the _cal pixels in place of
    the catalogue flux. The catalogue flux, S/N and magnitude are kept under catalogue_*; the image-stage
    magnitude is derived from the forced flux (with the same local zero-point correction)."""
    row = dict(r)
    row["catalogue_detected"] = r["detected"]
    row["catalogue_mag_ab"] = r.get("mag_ab")
    if f.get("status") != "ok":
        row.update({"forced_status": f.get("status"), "detected": "False", "mag_ab": np.nan,
                    "psf_flux_njy": np.nan, "psf_flux_err_njy": np.nan, "snr": np.nan})
        return row
    snr = f["snr"]
    bad = f["dq_unusable"] if "dq_unusable" in f else unusable_dq(f["dq_or"])
    # Forced fluxes come from the calibrated pixels; ordinary stars measured the same way agree to a few
    # per cent between exposures and detectors (detcal.py), so the catalogue-Kron zero-point tie, which
    # describes the exposure catalogue's photometry, is not applied to them.
    zp_scale = 1.0
    flux = f["flux_njy"] * zp_scale
    row.update({"catalogue_psf_flux_njy": r.get("psf_flux_njy"), "catalogue_snr": r.get("snr"),
                "psf_flux_njy": flux, "psf_flux_err_njy": f["flux_err_njy"] * zp_scale, "snr": snr,
                "mag_ab": AB_NJY - 2.5 * np.log10(flux) if flux > 0 else np.nan,
                "forced_status": "ok", "forced_flux_njy": f["flux_njy"], "forced_flux_err_njy": f["flux_err_njy"],
                "forced_snr": snr, "dq_or": f["dq_or"], "dq_unusable": bad, "dq_flags": dq_names(f["dq_or"]),
                "dq_flagged_pixels": f["dq_flagged_pixels"], "forced_x": f.get("x"), "forced_y": f.get("y"),
                # centroid offsets with the same local astrometric correction as the catalogue offsets
                "forced_d_east_arcsec": _num(f.get("centroid_d_east_arcsec"), np.nan) - _num(r.get("astrom_east_corr")),
                "forced_d_north_arcsec": _num(f.get("centroid_d_north_arcsec"), np.nan) - _num(r.get("astrom_north_corr")),
                "forced_limit5_ab": AB_NJY - 2.5 * np.log10(5 * f["flux_err_njy"]) if f["flux_err_njy"] > 0 else np.nan,
                "detected": str(bool(np.isfinite(snr) and snr >= SETTINGS["detect_snr"] and not bad))})
    return row


def run_cal_stage(lead_dir, raw_dir, catalogue_rows_path, manifests, receipts_path, out_path, *,
                  budget_gb=55.0, min_free_gb=150.0, include=(), per_band=6, subset_budget_gb=40.0,
                  include_all=(), log=print):
    """Download the _cal images covering the highest-priority leads (whole leads, within the budget),
    run forced photometry with DQ, and write image-stage rows merged with the catalogue rows.

    `include` adds leads checked on a subset of their exposures (see plan_subset): every covering
    exposure already on disk plus up to `per_band` per band, within `subset_budget_gb` of new files. Their
    other exposures get rows with forced_status "not selected", which are neither evidence nor gaps."""
    import shutil

    from .archive import bulk_download, read_manifest

    leads = read_leads(lead_dir)
    with Path(catalogue_rows_path).open(encoding="utf-8") as stream:
        cat_rows = list(csv.DictReader(stream))
    coverage = {}
    for r in cat_rows:
        coverage.setdefault(r["lead"], []).append(r["exposure"])
    products = {p.filename.replace("_cal.asdf", ""): p for m in manifests for p in read_manifest(m) if p.kind == "cal"}
    have = {p.name.replace("_cal.asdf", "") for p in Path(raw_dir).glob("*_cal.asdf")}
    size_of = lambda name: 0 if name in have else (products[name].size_bytes or 0) if name in products else 10 ** 15
    free = shutil.disk_usage(Path(raw_dir).resolve().anchor).free
    budget = min(budget_gb * 1e9, max(free - min_free_gb * 1e9, 0))
    chosen, files, total = plan_downloads(leads, coverage, budget, size_of,
                                          priority=lambda key: lead_priority(leads[key]))
    if log:
        log(f"cal stage: {len(chosen)} leads, {len(files)} exposures, {total / 1e9:.1f} GB new "
            f"(budget {budget / 1e9:.1f} GB)")
    extra = [key for key in dict.fromkeys(list(include_all) + list(include)) if key not in chosen and key in coverage]
    free_after = free - total
    subset_budget = min(subset_budget_gb * 1e9, max(free_after - min_free_gb * 1e9, 0))
    planned, subset, subset_total = plan_subset([r for r in cat_rows if r["lead"] in extra], extra, per_band,
                                                have | set(files), size_of, subset_budget, full=set(include_all))
    if log and include:
        log(f"subset stage: {len(planned)} of {len(extra)} extra leads, {len(subset - have - set(files))} new "
            f"exposures, {subset_total / 1e9:.1f} GB (budget {subset_budget / 1e9:.1f} GB)")
    selected = [products[name] for name in sorted(set(files) | subset) if name not in have]
    if selected:
        bulk_download(selected, raw_dir, receipts_path, workers=4, retries=4)
    on_disk = {p.name.replace("_cal.asdf", "") for p in Path(raw_dir).glob("*_cal.asdf")}
    by_exposure, not_selected = {}, []
    for r in cat_rows:
        if r["lead"] in chosen:
            by_exposure.setdefault(r["exposure"], []).append(r)
        elif r["lead"] in planned:
            if r["exposure"] in subset or r["exposure"] in on_disk:
                by_exposure.setdefault(r["exposure"], []).append(r)
            else:
                not_selected.append(merge_forced(r, {"status": "not selected"}))
    merged = list(not_selected)
    for k, (name, rows) in enumerate(sorted(by_exposure.items())):
        path = Path(raw_dir) / f"{name}_cal.asdf"
        if not path.exists():  # failed or skipped download: keep it as an explicit gap, not a silent drop
            merged += [merge_forced(r, {"status": "missing _cal file"}) for r in rows]
            continue
        targets = [{"key": r["lead"], "ra": leads[r["lead"]]["ra"], "dec": leads[r["lead"]]["dec"]} for r in rows]
        forced = {f["lead"]: f for f in forced_photometry_cal(path, targets)}
        merged += [merge_forced(r, forced[r["lead"]]) for r in rows]
        if log and (k + 1) % 25 == 0:
            log(f"  forced photometry {k + 1}/{len(by_exposure)} exposures")
    _write_rows(merged, out_path)
    return {"leads": chosen, "subset_leads": planned, "exposures": len(by_exposure),
            "new_bytes": total + subset_total, "rows": len(merged)}