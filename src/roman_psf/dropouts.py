"""Close look at faint sources seen in some Roman bands and not others (the F062 dropouts).

For each target, every band's L3 coadd covering it is opened read-only and measured with the same
matched aperture at the target position:

* flux in a fixed aperture (radius SETTINGS['aperture_arcsec']) with a sigma-clipped annulus background;
* an aperture correction to total flux from the curve of growth of isolated, unsaturated point sources
  near the target in the same mosaic (median ratio of the flux inside SETTINGS['total_arcsec'] to the flux
  inside the aperture);
* the flux scale (mosaic units to nJy) tied to the L3 catalogue of the same mosaic: the median ratio of
  the catalogue PSF flux to the aperture-corrected flux of the same stars. This avoids assuming the
  mosaic's units;
* the error is the larger of the error-plane sum in quadrature and the scatter of random apertures on
  empty sky (resampled mosaics have correlated noise); 5-sigma limits use the same error;
* the size: a 2-D Gaussian FWHM of the target compared with the stars' FWHM in the same band.

Context checks: neighbours and galaxies in the master catalogue, bright stars nearby (spikes and
ghosts), the mosaic weight/coverage at the position (seams), and earlier exposures on the same
detector pixels (persistence) from the L2 catalogues.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

AB_NJY = 31.4
BANDS = ("F062", "F146", "F158", "F213")
SETTINGS = {
    "aperture_arcsec": 0.25,
    "total_arcsec": 1.0,
    "annulus_arcsec": (0.6, 1.0),  # close in: both targets sit 2-2.5" from bright galaxies
    "star_mag_range": (19.0, 23.5),  # F158 Kron AB: bright enough for a curve of growth, unsaturated
    "star_radius_arcsec": 200.0,
    "star_isolation_arcsec": 2.0,
    "min_stars": 5,
    "random_apertures": 300,
    "stamp_half_arcsec": 12.0,
    "neighbour_arcsec": 5.0,
    "galaxy_arcsec": 15.0,
    "bright_star_arcsec": 90.0,
    "bright_star_mag": 18.0,
    "persistence_pixels": 4.0,
    "persistence_hours": 12.0,
    "persistence_mag": 20.0,
    "seed": 11,
}


# --------------------------------------------------------------------------- photometry primitives

def aperture_sum(data, x, y, radius, annulus):
    """(background-subtracted sum, number of pixels, background) in a circular aperture (exact overlap)."""
    from photutils.aperture import CircularAnnulus, CircularAperture

    ap = CircularAperture((x, y), r=radius)
    an = CircularAnnulus((x, y), r_in=annulus[0], r_out=annulus[1]).to_mask(method="center")
    values = an.get_values(data)
    values = values[np.isfinite(values)]
    if len(values) < 10:
        return np.nan, np.nan, np.nan
    from astropy.stats import sigma_clipped_stats

    _, bg, _ = sigma_clipped_stats(values, sigma=3.0)
    mask = ap.to_mask(method="exact")
    cut = mask.cutout(data, fill_value=np.nan)
    weights = mask.data
    good = np.isfinite(cut) & (weights > 0)
    if np.sum(weights[good]) < 0.95 * np.sum(weights):  # missing pixels would bias the sum low
        return np.nan, float(np.sum(weights[good])), float(bg)
    return float(np.sum((cut - bg)[good] * weights[good])), float(np.sum(weights[good])), float(bg)


def error_sum(err, x, y, radius):
    from photutils.aperture import CircularAperture

    mask = CircularAperture((x, y), r=radius).to_mask(method="exact")
    cut = mask.cutout(err, fill_value=np.nan)
    good = np.isfinite(cut)
    return float(np.sqrt(np.sum((cut[good] * mask.data[good]) ** 2)))


def random_aperture_sigma(data, radius, annulus, *, n, seed, avoid=None, margin=None):
    """Robust scatter of background-subtracted aperture sums at random positions (correlated noise)."""
    rng = np.random.default_rng(seed)
    margin = margin or annulus[1] + 2
    ny, nx = data.shape
    sums = []
    for _ in range(n * 3):
        x, y = rng.uniform(margin, nx - margin), rng.uniform(margin, ny - margin)
        if avoid is not None and np.hypot(x - avoid[0], y - avoid[1]) < 2 * annulus[1]:
            continue
        s, _, _ = aperture_sum(data, x, y, radius, annulus)
        if np.isfinite(s):
            sums.append(s)
        if len(sums) >= n:
            break
    if len(sums) < 20:
        return np.nan
    sums = np.asarray(sums)
    return float(1.4826 * np.median(np.abs(sums - np.median(sums))))


def gaussian_fwhm(data, x, y, half=6):
    """FWHM (pixels, geometric mean of the axes) of a 2-D Gaussian fitted to a small box."""
    from astropy.modeling import fitting, models

    xi, yi = int(round(x)), int(round(y))
    box = data[yi - half:yi + half + 1, xi - half:xi + half + 1]
    if box.shape != (2 * half + 1, 2 * half + 1) or not np.isfinite(box).all():
        return np.nan
    yy, xx = np.mgrid[yi - half:yi + half + 1, xi - half:xi + half + 1]
    bg = float(np.median(np.r_[box[0], box[-1], box[:, 0], box[:, -1]]))
    model = models.Gaussian2D(amplitude=float(box.max() - bg), x_mean=x, y_mean=y, x_stddev=1.5, y_stddev=1.5) \
        + models.Const2D(bg)
    model.x_stddev_0.bounds = (0.3, 20)
    model.y_stddev_0.bounds = (0.3, 20)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fitting.LevMarLSQFitter()(model, xx, yy, box)
    return float(2.3548 * np.sqrt(abs(fit.x_stddev_0.value * fit.y_stddev_0.value)))


def measure_band(data, err, pixscale, x, y, stars_xy_flux, *, seed=0):
    """Matched-aperture measurement of one band at (x, y).

    `stars_xy_flux`: [(x, y, catalogue flux nJy)] of isolated point sources in the same stamp.
    Returns a dict with flux_njy, flux_err_njy, snr, mag_ab, mag_err, limit5_ab, aperture correction,
    flux scale, FWHM of the target and of the stars (arcsec), and the stars used.
    """
    r = SETTINGS["aperture_arcsec"] / pixscale
    r_tot = SETTINGS["total_arcsec"] / pixscale
    annulus = tuple(a / pixscale for a in SETTINGS["annulus_arcsec"])
    annulus_tot = (r_tot + 0.5 / pixscale, r_tot + 1.0 / pixscale)
    corrections, scales, star_fwhm = [], [], []
    for sx, sy, flux_cat in stars_xy_flux:
        f_ap, _, _ = aperture_sum(data, sx, sy, r, annulus)
        f_tot, _, _ = aperture_sum(data, sx, sy, r_tot, annulus_tot)
        if not (np.isfinite(f_ap) and np.isfinite(f_tot) and f_ap > 0 and f_tot > 0):
            continue
        corrections.append(f_tot / f_ap)
        if flux_cat is not None and np.isfinite(flux_cat) and flux_cat > 0:
            scales.append(flux_cat / f_tot)
        star_fwhm.append(gaussian_fwhm(data, sx, sy) * pixscale)
    out = {"n_stars": len(corrections)}
    if len(corrections) < SETTINGS["min_stars"] or len(scales) < SETTINGS["min_stars"]:
        return {**out, "status": "too few calibration stars"}
    apcorr = float(np.median(corrections))
    scale = float(np.median(scales))
    flux, _, _ = aperture_sum(data, x, y, r, annulus)
    sigma_err = error_sum(err, x, y, r) if err is not None else np.nan
    sigma_rand = random_aperture_sigma(data, r, annulus, n=SETTINGS["random_apertures"], seed=seed, avoid=(x, y))
    finite = [s for s in (sigma_err, sigma_rand) if np.isfinite(s)]
    if not finite or not np.isfinite(flux):
        return {**out, "status": "no valid error estimate" if not finite else "no valid aperture flux"}
    sigma = max(finite)
    total, total_err = flux * apcorr * scale, sigma * apcorr * scale
    snr = total / total_err if total_err > 0 else np.nan
    out.update({"status": "ok", "aperture_correction": apcorr, "aperture_correction_scatter": float(np.std(corrections)),
                "flux_scale_njy": scale, "flux_scale_scatter": float(np.std(scales) / max(scale, 1e-30)),
                "flux_njy": total, "flux_err_njy": total_err, "snr": snr,
                "error_from": "random apertures" if np.isfinite(sigma_rand) and sigma == sigma_rand else "error plane",
                "limit5_ab": AB_NJY - 2.5 * np.log10(5 * total_err) if total_err > 0 else np.nan,
                "fwhm_arcsec": gaussian_fwhm(data, x, y) * pixscale if snr >= 5 else np.nan,
                "star_fwhm_arcsec": float(np.nanmedian(star_fwhm)) if star_fwhm else np.nan,
                "star_fwhm_scatter_arcsec": float(np.nanstd(star_fwhm)) if star_fwhm else np.nan})
    if snr >= 5:
        out["mag_ab"] = AB_NJY - 2.5 * np.log10(total)
        out["mag_err"] = 1.0857 / snr
    return out


def colour(a, b):
    """(value, error, kind) of the colour a−b from two band results: a measurement, or a limit when one
    side is undetected ('>' means a−b is redder than the value)."""
    if "mag_ab" in a and "mag_ab" in b:
        return a["mag_ab"] - b["mag_ab"], float(np.hypot(a["mag_err"], b["mag_err"])), "measured"
    if "mag_ab" not in a and "mag_ab" in b and np.isfinite(a.get("limit5_ab", np.nan)):
        return a["limit5_ab"] - b["mag_ab"], b["mag_err"], ">"
    if "mag_ab" in a and "mag_ab" not in b and np.isfinite(b.get("limit5_ab", np.nan)):
        return a["mag_ab"] - b["limit5_ab"], a["mag_err"], "<"
    return np.nan, np.nan, "unconstrained"


# --------------------------------------------------------------------------- data access

def _mosaic(raw_dir, band, ra, dec):
    from .firstlook import _best_mosaic, mosaic_footprints

    return _best_mosaic(mosaic_footprints(raw_dir, band.lower()), ra, dec)


def load_stamp(path, ra, dec, half_arcsec):
    """Read-only stamp of a mosaic: data, err, weight, context count, (x0, y0), pixel scale and the
    world->stamp-pixel function."""
    import asdf

    with asdf.open(path, lazy_load=True, memmap=True) as af:
        roman = af["roman"]
        wcs = roman["meta"]["wcs"]
        x, y = wcs.world_to_pixel_values(ra, dec)
        qx, qy = wcs.pixel_to_world_values(float(x) + 1, float(y))
        pixscale = float(np.hypot((qx - ra) * np.cos(np.radians(dec)), qy - dec) * 3600)
        h = int(np.ceil(half_arcsec / pixscale))
        xi, yi = int(round(float(x))), int(round(float(y)))
        ny, nx = roman["data"].shape
        x0, y0, x1, y1 = max(xi - h, 0), max(yi - h, 0), min(xi + h + 1, nx), min(yi + h + 1, ny)
        data = np.array(roman["data"][y0:y1, x0:x1], dtype=float)
        err = np.array(roman["err"][y0:y1, x0:x1], dtype=float) if "err" in roman else None
        weight = np.array(roman["weight"][y0:y1, x0:x1], dtype=np.float32) if "weight" in roman else None
        context = np.array(roman["context"][..., y0:y1, x0:x1]) if "context" in roman else None
        weight_median = float(np.nanmedian(np.asarray(roman["weight"][::50, ::50], dtype=float))) \
            if "weight" in roman else np.nan
        edge = float(min(x, y, nx - 1 - x, ny - 1 - y)) * pixscale

    def to_pixel(r, d, wcs=wcs, x0=x0, y0=y0):
        px, py = wcs.world_to_pixel_values(r, d)
        return np.asarray(px) - x0, np.asarray(py) - y0

    n_inputs = None
    if context is not None:
        cx, cy = to_pixel(ra, dec)
        # view through uint32 first: an int32 plane with bit 31 set would sign-extend to 64 bits
        bits = np.asarray(context)[..., int(round(float(cy))), int(round(float(cx)))].astype(np.uint32).ravel()
        n_inputs = int(sum(bin(int(b)).count("1") for b in bits))
    return {"data": data, "err": err, "weight": weight, "x0": x0, "y0": y0, "pixscale": pixscale,
            "to_pixel": to_pixel, "weight_median": weight_median, "edge_arcsec": edge, "n_inputs": n_inputs,
            "mosaic": Path(path).name}


def _master(catalog_path, ra, dec, radius_arcsec, columns):
    import pyarrow.dataset as ds

    columns = list(dict.fromkeys(columns))
    d = radius_arcsec / 3600
    dra = d / np.cos(np.radians(dec))
    table = ds.dataset(catalog_path).to_table(
        columns=columns, filter=(ds.field("ra") > ra - dra) & (ds.field("ra") < ra + dra)
        & (ds.field("dec") > dec - d) & (ds.field("dec") < dec + d))
    out = {c: table[c].to_numpy(zero_copy_only=False) for c in columns}
    sep = np.hypot((out["ra"] - ra) * np.cos(np.radians(dec)), out["dec"] - dec) * 3600
    keep = sep <= radius_arcsec
    out = {c: v[keep] for c, v in out.items()}
    out["sep_arcsec"] = sep[keep]
    return out


def calibration_stars(catalog_path, ra, dec, band):
    """Isolated, unsaturated point sources near the target with a catalogue PSF flux in `band`."""
    cols = ["source_id", "ra", "dec", "F158_kron_abmag", "F158_is_extended", "F158_nn_distance",
            f"{band}_psf_flux", f"detected_{band}", f"{band}_is_extended", f"{band}_psf_flags"]
    m = _master(catalog_path, ra, dec, SETTINGS["star_radius_arcsec"], cols)
    lo, hi = SETTINGS["star_mag_range"]
    ok = (m[f"detected_{band}"].astype(bool) & ~m[f"{band}_is_extended"].astype(bool)
          & ~m["F158_is_extended"].astype(bool) & (m["F158_kron_abmag"] > lo) & (m["F158_kron_abmag"] < hi)
          & (m[f"{band}_psf_flags"] == 0) & (m["sep_arcsec"] > 2.0))
    # Isolation: no catalogue neighbour within star_isolation_arcsec brighter than the star + 3 mag (the
    # field is crowded with faint sources, so the plain nearest-neighbour distance would reject nearly all).
    from scipy.spatial import cKDTree

    mags = np.where(np.isfinite(m["F158_kron_abmag"]), m["F158_kron_abmag"], 99.0)
    xy = np.c_[(m["ra"] - ra) * np.cos(np.radians(dec)) * 3600, (m["dec"] - dec) * 3600]
    tree = cKDTree(xy)
    for k in np.flatnonzero(ok):
        for j in tree.query_ball_point(xy[k], SETTINGS["star_isolation_arcsec"]):
            if j != k and mags[j] < mags[k] + 3.0:
                ok[k] = False
                break
    return [(float(r), float(d), float(f)) for r, d, f in zip(m["ra"][ok], m["dec"][ok], m[f"{band}_psf_flux"][ok])]


def context_checks(catalog_path, ra, dec):
    """Neighbours, nearby galaxies and bright stars from the master catalogue."""
    cols = ["source_id", "ra", "dec", "F146_kron_abmag", "F158_kron_abmag", "F158_is_extended",
            "F146_is_extended", "F158_kron_radius", "F146_kron_radius", "gaia_phot_g_mean_mag"]
    m = _master(catalog_path, ra, dec, SETTINGS["bright_star_arcsec"], cols)
    out = {"neighbours": [], "galaxies": [], "bright_stars": []}
    for k in np.argsort(m["sep_arcsec"]):
        sep = float(m["sep_arcsec"][k])
        if sep < 0.3:
            continue
        pa = float(np.degrees(np.arctan2((m["ra"][k] - ra) * np.cos(np.radians(dec)), m["dec"][k] - dec)) % 360)
        mag = m["F158_kron_abmag"][k] if np.isfinite(m["F158_kron_abmag"][k]) else m["F146_kron_abmag"][k]
        entry = {"source_id": int(m["source_id"][k]), "sep_arcsec": round(sep, 2), "pa_deg": round(pa, 1),
                 "mag": None if not np.isfinite(mag) else round(float(mag), 2)}
        extended = bool(m["F158_is_extended"][k]) or bool(m["F146_is_extended"][k])
        if sep <= SETTINGS["neighbour_arcsec"]:
            out["neighbours"].append({**entry, "extended": extended})
        if extended and sep <= SETTINGS["galaxy_arcsec"] and np.isfinite(mag) and mag < 24:
            out["galaxies"].append(entry)
        g = m["gaia_phot_g_mean_mag"][k]
        if (np.isfinite(mag) and mag < SETTINGS["bright_star_mag"] and not extended) or (np.isfinite(g) and g < 17):
            out["bright_stars"].append({**entry, "gaia_g": None if not np.isfinite(g) else round(float(g), 2)})
    return out


def persistence_check(raw_dir, image_rows, ra, dec, *, log=None):
    """For each exposure that detects the target: did an earlier exposure (any band, same detector,
    within SETTINGS['persistence_hours']) have a bright source on the same detector pixels?"""
    import pyarrow.parquet as pq

    from .l2vet import read_exposures

    exposures = {e.name: e for e in read_exposures(raw_dir)}
    hits, checked = [], 0
    for r in image_rows:
        if str(r.get("detected")) != "True":
            continue
        me = exposures.get(r["exposure"])
        if me is None:
            continue
        x, y = float(r.get("forced_x", np.nan) or np.nan), float(r.get("forced_y", np.nan) or np.nan)
        if not (np.isfinite(x) and np.isfinite(y)):  # detector pixel from the _cal WCS
            cal = Path(raw_dir) / f"{r['exposure']}_cal.asdf"
            if not cal.exists():
                continue
            import asdf

            with asdf.open(cal, lazy_load=True) as af:
                x, y = (float(v) for v in af["roman"]["meta"]["wcs"].invert(ra, dec))
        for e in exposures.values():
            if e.detector != me.detector or not (0 < (me.mjd - e.mjd) * 24 <= SETTINGS["persistence_hours"]):
                continue
            checked += 1
            cat = pq.read_table(e.path, columns=["x_psf", "y_psf", "psf_flux"]).to_pydict()
            cx, cy, flux = (np.asarray(cat[k], dtype=float) for k in ("x_psf", "y_psf", "psf_flux"))
            near = np.hypot(cx - x, cy - y) <= SETTINGS["persistence_pixels"]
            mags = AB_NJY - 2.5 * np.log10(np.clip(flux[near], 1e-3, None))
            bright = mags < SETTINGS["persistence_mag"]
            if bright.any():
                hits.append({"exposure": r["exposure"], "earlier": e.name, "hours_before": round((me.mjd - e.mjd) * 24, 2),
                             "mag": round(float(mags[bright].min()), 2)})
    return {"earlier_exposures_checked": checked, "bright_sources_on_same_pixels": hits}


# --------------------------------------------------------------------------- driver

def measure_target(raw_dir, catalog_path, key, ra, dec, *, seed=0):
    bands, stamps = {}, {}
    for k, band in enumerate(BANDS):
        path = _mosaic(raw_dir, band, ra, dec)
        if path is None:
            bands[band] = {"status": "no mosaic on disk"}
            continue
        stamp = load_stamp(path, ra, dec, SETTINGS["stamp_half_arcsec"] + SETTINGS["star_radius_arcsec"])
        tx, ty = stamp["to_pixel"](ra, dec)
        stars = []
        for sr, sd, f in calibration_stars(catalog_path, ra, dec, band):
            sx, sy = stamp["to_pixel"](sr, sd)
            margin = (SETTINGS["total_arcsec"] + 3.0) / stamp["pixscale"]
            if margin < sx < stamp["data"].shape[1] - margin and margin < sy < stamp["data"].shape[0] - margin:
                stars.append((float(sx), float(sy), f))
        result = measure_band(stamp["data"], stamp["err"], stamp["pixscale"], float(tx), float(ty), stars,
                              seed=SETTINGS["seed"] + seed + k)
        weight = stamp["weight"]
        w_here = float(weight[int(round(float(ty))), int(round(float(tx)))]) if weight is not None else np.nan
        result.update({"mosaic": stamp["mosaic"], "pixscale_arcsec": stamp["pixscale"],
                       "weight_over_median": w_here / stamp["weight_median"] if stamp["weight_median"] else np.nan,
                       "n_input_images": stamp["n_inputs"], "edge_distance_arcsec": stamp["edge_arcsec"]})
        bands[band] = result
        stamps[band] = stamp
    colours = {f"{a}-{b}": colour(bands[a], bands[b]) for a, b in (("F062", "F146"), ("F146", "F158"),
                                                                 ("F158", "F213"), ("F062", "F158"))
               if bands.get(a, {}).get("status") == "ok" and bands.get(b, {}).get("status") == "ok"}
    return {"key": key, "ra": ra, "dec": dec, "bands": bands, "colours": colours,
            "context": context_checks(catalog_path, ra, dec)}, stamps


def similar_sources(catalog_path, f146_mag=(25.2, 26.2), f062_depth_margin=1.0):
    """How common the dropout signature is in the master table.

    Counts F146 detections in the given magnitude range that have no F062 detection, restricted to sky
    cells where F062 was observed (an F062 catalogue entry exists for the same sky cell) and, within
    those, to sources whose F146 magnitude is brighter than the typical F062 depth minus
    `f062_depth_margin` (so a flat-spectrum source would show in F062).
    """
    import pyarrow.dataset as ds

    cols = ["detected_F146", "detected_F158", "detected_F062", "detected_F213", "F146_kron_abmag", "F146_tile",
            "F062_tile", "F146_is_extended", "F146_snr_kron", "F062_kron_abmag", "F062_snr_kron",
            "F158_kron_abmag", "F213_kron_abmag"]
    t = ds.dataset(catalog_path).to_table(columns=cols)
    m = {c: t[c].to_numpy(zero_copy_only=False) for c in cols}
    cell = np.array([s.split("_")[-2] if s else "" for s in m["F146_tile"]])
    f062_cells = {s.split("_")[-2] for s in m["F062_tile"] if s}
    in_f062 = np.isin(cell, list(f062_cells)) & (cell != "")
    # F062 depth: the magnitude where F062 Kron S/N falls to 5, from the catalogue itself
    snr, mag = m["F062_snr_kron"].astype(float), m["F062_kron_abmag"].astype(float)
    faint = np.isfinite(snr) & np.isfinite(mag) & (snr > 4) & (snr < 6)
    f062_depth = float(np.median(mag[faint])) if faint.any() else np.nan
    f146 = m["F146_kron_abmag"].astype(float)
    base = m["detected_F146"].astype(bool) & in_f062 & (f146 >= f146_mag[0]) & (f146 <= f146_mag[1])
    no062 = base & ~m["detected_F062"].astype(bool)
    deep = no062 & (f146 < f062_depth - f062_depth_margin)
    out = {"f146_mag_range": list(f146_mag), "f062_depth5_kron_ab": round(f062_depth, 2),
           "f146_detections_in_range_with_f062_coverage": int(base.sum()),
           "of_which_no_f062": int(no062.sum()),
           "no_f062_and_f146_brighter_than_f062_depth_minus_margin": int(deep.sum()),
           "no_f062_also_no_f158_f213 (F146 only)": int((no062 & ~m["detected_F158"].astype(bool)
                                                          & ~m["detected_F213"].astype(bool)).sum()),
           "no_f062_but_f158_detected": int((no062 & m["detected_F158"].astype(bool)).sum()),
           "no_f062_compact": int((no062 & ~m["F146_is_extended"].astype(bool)).sum())}
    return out


def population_forced(raw_dir, catalog_path, cell, calibration, *, f146_range=(25.2, 26.2), seed=0):
    """Forced matched-aperture photometry, in every band, of all F146 catalogue sources of one sky cell in
    the target's F146 magnitude range: how many share the dropout signature when measured the same way.

    `calibration`: {band: (aperture correction, flux scale nJy, aperture-sum sigma)} from the targets, so
    the population is measured exactly like them. Returns counts and the F062−F146 distribution.
    """
    import asdf
    from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture, aperture_photometry
    import pyarrow.dataset as ds

    cols = ["source_id", "ra", "dec", "F146_kron_abmag", "F146_tile", "detected_F062", "F146_is_extended"]
    # Note: the calibration (aperture correction, flux scale, aperture noise) comes from the targets'
    # measurements; the noise there may exceed the cell-wide noise (both targets sit near bright
    # galaxies), which makes the count of red sources below conservative.
    t = ds.dataset(catalog_path).to_table(columns=cols, filter=(ds.field("F146_kron_abmag") >= f146_range[0])
                                          & (ds.field("F146_kron_abmag") <= f146_range[1]))
    m = {c: t[c].to_numpy(zero_copy_only=False) for c in cols}
    keep = np.array([bool(s) and cell in s for s in m["F146_tile"]])
    m = {c: v[keep] for c, v in m.items()}
    fluxes = {}
    for band in BANDS:
        path = next((p for p in Path(raw_dir).glob(f"r01060_p_*_{cell}_{band.lower()}_coadd.asdf")), None)
        if path is None or band not in calibration:  # noqa: SIM102
            continue
        apcorr, scale, sigma = calibration[band]
        with asdf.open(path, lazy_load=True, memmap=True) as af:
            wcs = af["roman"]["meta"]["wcs"]
            data = np.asarray(af["roman"]["data"], dtype=float)
            x, y = wcs.world_to_pixel_values(m["ra"], m["dec"])
        pixscale = calibration["pixscale"][band]
        r = SETTINGS["aperture_arcsec"] / pixscale
        a0, a1 = (a / pixscale for a in SETTINGS["annulus_arcsec"])
        ny, nx = data.shape
        inside = (x > a1 + 1) & (x < nx - a1 - 2) & (y > a1 + 1) & (y < ny - a1 - 2)
        flux = np.full(len(x), np.nan)
        pos = np.c_[x[inside], y[inside]]
        if len(pos):
            from astropy.stats import SigmaClip

            bg = ApertureStats(data, CircularAnnulus(pos, r_in=a0, r_out=a1), sigma_clip=SigmaClip(sigma=3.0)).median
            phot = aperture_photometry(data, CircularAperture(pos, r=r), method="exact")
            area = CircularAperture(pos, r=r).area
            flux[inside] = (np.asarray(phot["aperture_sum"]) - bg * area) * apcorr * scale
        fluxes[band] = (flux, sigma * apcorr * scale)
        del data
    if not {"F062", "F146", "F158"} <= set(fluxes):
        return {"status": "missing mosaics"}
    f062, s062 = fluxes["F062"]
    f146, s146 = fluxes["F146"]
    f158, s158 = fluxes.get("F158", (np.full(len(f062), np.nan), np.nan))
    ok = np.isfinite(f062) & np.isfinite(f146)
    det146 = ok & (f146 / s146 >= 5)
    det158 = det146 & (f158 / s158 >= 5)
    no062 = det158 & (f062 / s062 < 5)
    colour_limit = AB_NJY - 2.5 * np.log10(5 * s062) - (AB_NJY - 2.5 * np.log10(np.clip(f146, 1e-3, None)))
    red = no062 & (colour_limit >= 2.0)
    measured = det158 & (f062 / s062 >= 5)
    c = AB_NJY - 2.5 * np.log10(np.clip(f062[measured], 1e-3, None)) - (AB_NJY - 2.5 * np.log10(f146[measured]))
    return {"sky_cell": cell, "f146_kron_range": list(f146_range), "catalogue_sources": int(len(f062)),
            "measured": int(ok.sum()), "f146_and_f158_snr_ge_5": int(det158.sum()),
            "of_which_f062_snr_lt_5": int(no062.sum()),
            "of_which_f062_minus_f146_limit_ge_2": int(red.sum()),
            "of_which_compact_in_catalogue": int((red & ~m["F146_is_extended"].astype(bool)).sum()),
            "f062_minus_f146_percentiles_10_50_90_detected": [round(float(v), 2) for v in np.percentile(c, [10, 50, 90])]
            if measured.sum() > 10 else None,
            "catalogue_detected_f062_fraction": float(np.mean(m["detected_F062"].astype(bool)))}


PIVOT_UM = {"F062": 0.62, "F146": 1.46, "F158": 1.58, "F213": 2.13}


def panel(result, stamps, path, *, half_arcsec=3.0):
    """Four-band coadd stamps (same scale, a common arcsinh stretch per band) and the photometry."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 5, figsize=(11, 2.6), dpi=110, gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.6]})
    for ax, band in zip(axes[:4], BANDS):
        ax.axis("off")
        stamp = stamps.get(band)
        if stamp is None:
            ax.set_title(f"{band}: no mosaic", fontsize=7)
            continue
        x, y = stamp["to_pixel"](result["ra"], result["dec"])
        h = int(half_arcsec / stamp["pixscale"])
        xi, yi = int(round(float(x))), int(round(float(y)))
        cut = stamp["data"][yi - h:yi + h + 1, xi - h:xi + h + 1]
        # Stretch from the background noise so a ~25-26 mag source shows next to bright neighbours.
        lo = np.nanmedian(cut)
        noise = 1.4826 * np.nanmedian(np.abs(cut - lo))
        ax.imshow(np.clip((cut - lo) / max(noise, 1e-12), -2, 25), origin="lower", cmap="gray_r")
        r = SETTINGS["aperture_arcsec"] / stamp["pixscale"]
        ax.add_patch(plt.Circle((h, h), r, fill=False, color="#d62728", lw=0.7))
        b = result["bands"][band]
        label = f"{b['mag_ab']:.2f}±{b['mag_err']:.2f}" if "mag_ab" in b else f">{b.get('limit5_ab', np.nan):.2f} (5σ)"
        ax.set_title(f"{band}  {label}", fontsize=7)
    ax = axes[4]
    for band in BANDS:
        b = result["bands"].get(band, {})
        if "mag_ab" in b:
            ax.errorbar(PIVOT_UM[band], b["mag_ab"], b["mag_err"], fmt="o", color="k", ms=4)
        elif np.isfinite(b.get("limit5_ab", np.nan)):
            ax.plot(PIVOT_UM[band], b["limit5_ab"], marker="v", color="#1f77b4", ms=7)
    lim = [v for b in result["bands"].values() for v in (b.get("mag_ab"), b.get("limit5_ab")) if v is not None and np.isfinite(v)]
    if lim:
        ax.set_ylim(max(lim) + 0.4, min(lim) - 0.4)
    ax.set_xlabel("wavelength (µm)", fontsize=7)
    ax.set_ylabel("AB mag (▼ = 5σ limit)", fontsize=7)
    ax.tick_params(labelsize=6)
    fig.suptitle(f"#{result['key']}  RA {result['ra']:.5f}  Dec {result['dec']:.5f}  ({2 * half_arcsec:.0f}″ stamps, "
                 f"mosaic orientation, ~north up)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def run_dropouts(targets, raw_dir, catalog_path, out_dir, *, cal_rows=None, receipts=(), population=True, log=print):
    """Measure each target and write `<out>/dropouts.json` (and the per-target stamps for the panel)."""
    from datetime import datetime, timezone

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "settings": SETTINGS,
               "targets": {}}
    stamps_by_target = {}
    for k, (key, ra, dec) in enumerate(targets):
        if log:
            log(f"target {key}")
        result, stamps = measure_target(raw_dir, catalog_path, key, ra, dec, seed=100 * k)
        rows = [r for r in (cal_rows or []) if r["lead"] == key]
        result["persistence"] = persistence_check(raw_dir, rows, ra, dec) if rows else None
        result["panel"] = str(panel(result, stamps, out_dir / f"{key}.png")).replace("\\", "/")
        from .archival import roman_stamps
        from .catalogs import receipt_digests

        cut = roman_stamps(raw_dir, ra, dec, out_dir / f"{key}_cutouts", size_arcsec=12.0,
                           digests=receipt_digests(list(receipts)) if receipts else {})
        result["cutouts"] = {band: prov for band, (_, _, _, prov) in cut.items()}
        results["targets"][key] = result
        stamps_by_target[key] = {}  # the full stamps are large; the panel and the JSON keep what is needed
    results["pair_separation_arcsec"] = None
    if len(targets) == 2:
        (_, r1, d1), (_, r2, d2) = targets
        results["pair_separation_arcsec"] = round(float(np.hypot((r1 - r2) * np.cos(np.radians(d1)), d1 - d2) * 3600), 2)
    if log:
        log("counting similar sources")
    if population:
        results["similar_sources"] = similar_sources(catalog_path)
    if population:
        first = next(iter(results["targets"].values()))
        calibration = {"pixscale": {b: v["pixscale_arcsec"] for b, v in first["bands"].items() if "pixscale_arcsec" in v}}
        for band, b in first["bands"].items():
            if b.get("status") == "ok":
                calibration[band] = (b["aperture_correction"], b["flux_scale_njy"],
                                     b["flux_err_njy"] / (b["aperture_correction"] * b["flux_scale_njy"]))
        cell = first["bands"]["F146"]["mosaic"].split("_")[-3]
        if log:
            log(f"forced photometry of the {cell} F146 population")
        results["similar_sources_forced"] = population_forced(raw_dir, catalog_path, cell, calibration)
    (out_dir / "dropouts.json").write_text(json.dumps(results, indent=2, default=_json_default) + "\n", encoding="utf-8")
    return results, stamps_by_target


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, tuple):
        return list(value)
    return str(value)
