"""Per-exposure calibration check with ordinary stars: the same forced aperture photometry as the
lead, on 20+ compact, isolated catalogue stars of similar brightness near it, in every exposure.

The ratio forced flux / coadd catalogue PSF flux of each star measures that exposure's zero point
times its aperture fraction (the PSF differs between detectors). The median over the stars is the
exposure's offset; dividing the lead's forced flux by it removes calibration and PSF effects that
the stars share, so what remains is the lead's own behaviour."""

import json
from pathlib import Path

import numpy as np

from .l2vet import AB_NJY, _num, forced_photometry_cal, row_unusable

SETTINGS = {"radius_arcsec": 240.0, "isolation_arcsec": 1.5, "mag_window": (-1.5, 2.0), "max_stars": 40,
            "min_stars": 20, "min_snr": 10.0}


def comparison_stars(catalog_path, ra, dec, band, ref_mag, *, exclude_id=None, colour=None):
    """Compact, isolated catalogue sources near (ra, dec) with `band` magnitude within the window around
    `ref_mag`; when `colour` = (band_a, band_b, value) is given the closest colours are preferred."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    from scipy.spatial import cKDTree

    r = SETTINGS["radius_arcsec"] / 3600
    cosd = np.cos(np.radians(dec))
    cols = ["source_id", "ra", "dec"] + [f"{b}_{c}" for b in ("F062", "F146", "F158", "F213")
                                         for c in ("psf_flux", "kron_abmag", "is_extended")]
    data = ds.dataset(catalog_path)
    cols = [c for c in dict.fromkeys(cols) if c in data.schema.names]
    wide = 2.5 * r
    expr = (pc.field("ra") > ra - wide / cosd) & (pc.field("ra") < ra + wide / cosd) & \
           (pc.field("dec") > dec - wide) & (pc.field("dec") < dec + wide)
    t = data.to_table(columns=cols, filter=expr).to_pydict()
    xs = (np.array(t["ra"]) - ra) * cosd * 3600
    ys = (np.array(t["dec"]) - dec) * 3600
    tree = cKDTree(np.c_[xs, ys])
    mags = np.array([_num(v, np.nan) for v in t[f"{band}_kron_abmag"]])
    pairs = tree.query_pairs(SETTINGS["isolation_arcsec"], output_type="ndarray")
    crowded = np.zeros(len(xs), bool)
    for i, j in pairs:  # a neighbour brighter than the star + 3 mag spoils it
        if not np.isfinite(mags[j]) or mags[j] < mags[i] + 3:
            crowded[i] = True
        if not np.isfinite(mags[i]) or mags[i] < mags[j] + 3:
            crowded[j] = True
    lo, hi = ref_mag + SETTINGS["mag_window"][0], ref_mag + SETTINGS["mag_window"][1]
    stars = []
    for i in range(len(xs)):
        if t["source_id"][i] == exclude_id or crowded[i] or not lo <= mags[i] <= hi:
            continue
        if np.hypot(xs[i], ys[i]) > SETTINGS["radius_arcsec"]:
            continue
        if str(t.get(f"{band}_is_extended", [None] * len(xs))[i]) == "True":  # point-like in this band
            continue
        flux = _num(t[f"{band}_psf_flux"][i], np.nan)
        if not np.isfinite(flux) or flux <= 0:
            continue
        c = np.nan
        if colour:
            c = _num(t[f"{colour[0]}_kron_abmag"][i], np.nan) - _num(t[f"{colour[1]}_kron_abmag"][i], np.nan)
        stars.append({"key": str(t["source_id"][i]), "ra": t["ra"][i], "dec": t["dec"][i], "mag": float(mags[i]),
                      "coadd_flux_njy": flux, "colour": float(c), "dist_arcsec": float(np.hypot(xs[i], ys[i]))})
    if colour:
        stars.sort(key=lambda s: (abs(s["colour"] - colour[2]) if np.isfinite(s["colour"]) else 9, s["dist_arcsec"]))
    else:
        stars.sort(key=lambda s: s["dist_arcsec"])
    return stars[: SETTINGS["max_stars"]]


def exposure_offsets(raw_dir, exposures, stars):
    """Forced photometry of the stars in each exposure; per exposure the median and robust scatter of
    forced / coadd flux over stars measured at S/N >= min_snr with clean DQ."""
    out = {}
    for name in exposures:
        path = Path(raw_dir) / f"{name}_cal.asdf"
        if not path.exists():
            continue
        res = forced_photometry_cal(path, stars)
        by = {s["key"]: s for s in stars}
        ratios, per_star = [], {}
        for f in res:
            if f.get("status") != "ok" or f.get("snr", 0) < SETTINGS["min_snr"] or row_unusable(f) or f.get("dq_or", 0) & 2:
                continue
            ratio = f["flux_njy"] / by[f["lead"]]["coadd_flux_njy"]
            ratios.append(ratio)
            per_star[f["lead"]] = {"ratio": ratio, "x": f["x"], "y": f["y"]}
        ratios = np.array(ratios)
        entry = {"n_stars": int(len(ratios)), "per_star": per_star}
        if len(ratios) >= 3:
            med = float(np.median(ratios))
            entry.update({"median_ratio": med, "scatter": float(1.4826 * np.median(np.abs(ratios - med)) / med),
                          "median_err": float(1.2533 * 1.4826 * np.median(np.abs(ratios - med)) / np.sqrt(len(ratios)))})
        out[name] = entry
    return out


def normalised_light_curve(lead_rows, offsets, coadd_flux_by_band):
    """Lead forced flux / (coadd flux x the exposure's star ratio): 1.0 means the lead behaves like the stars."""
    rows = []
    for r in lead_rows:
        if r.get("forced_status") != "ok":
            continue
        off = offsets.get(r["exposure"], {})
        flux, err = _num(r.get("psf_flux_njy"), np.nan), _num(r.get("psf_flux_err_njy"), np.nan)
        ref = coadd_flux_by_band.get(r["filter"], np.nan)
        med = off.get("median_ratio", np.nan)
        rel = flux / (ref * med) if np.isfinite(ref) and med else np.nan
        # absolute error through the normalisation, so it stays finite and nonnegative at zero or negative flux
        rel_err = (float(np.hypot(err / (ref * med), abs(rel) * _num(off.get("median_err"), np.nan) / med))
                   if np.isfinite(rel) else np.nan)
        rows.append({"exposure": r["exposure"], "filter": r["filter"], "detector": r["detector"], "mjd": _num(r["mjd"]),
                     "x": _num(r.get("forced_x"), _num(r.get("x"), np.nan)),
                     "y": _num(r.get("forced_y"), _num(r.get("y"), np.nan)),
                     "flux_njy": flux, "flux_err_njy": err, "star_ratio": med, "star_scatter": off.get("scatter", np.nan),
                     "n_stars": off.get("n_stars", 0), "relative_to_stars": rel, "relative_err": rel_err,
                     "dq_or": int(_num(r.get("dq_or"))), "dq_unusable": int(_num(r.get("dq_unusable"))),
                     "forced_d_east_arcsec": _num(r.get("forced_d_east_arcsec"), np.nan),
                     "forced_d_north_arcsec": _num(r.get("forced_d_north_arcsec"), np.nan)})
    return rows


def detector_table(offsets, exposure_info):
    """Median star ratio per (filter, detector), relative to the filter's median over all detectors."""
    by = {}
    for name, off in offsets.items():
        if "median_ratio" not in off:
            continue
        band, det = exposure_info[name]
        by.setdefault(band, {}).setdefault(det, []).append(off["median_ratio"])
    table = {}
    for band, dets in by.items():
        ref = float(np.median([v for vals in dets.values() for v in vals]))
        table[band] = {d: {"n_exposures": len(v), "offset_mag": round(float(-2.5 * np.log10(np.median(v) / ref)), 3),
                           "exposure_scatter_mag": round(float(1.0857 * np.std(v) / np.median(v)), 3) if len(v) > 1 else None}
                       for d, v in sorted(dets.items())}
    return table


def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda v: None if isinstance(v, float) and not np.isfinite(v)
                                     else float(v) if isinstance(v, (np.floating, np.integer)) else str(v)),
                          encoding="utf-8")
    return path


__all__ = ["comparison_stars", "exposure_offsets", "normalised_light_curve", "detector_table", "AB_NJY"]


def panel(before, after, dip_check, path):
    """Light curves of the lead relative to the comparison stars, before and after the zero-point fix,
    and the star ratios per exposure (the calibration the lead is compared with)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bands = ("F146", "F158", "F213")
    colours = {"F146": "#2ca02c", "F158": "#ff7f0e", "F213": "#d62728"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), dpi=110)
    for band in bands:
        for data, ax, title in ((before, axes[0], "with the catalogue-Kron zero-point tie (old)"),
                                (after, axes[1], "forced pixel flux, no tie (new)")):
            lc = sorted(data["bands"][band]["light_curve"], key=lambda p: p["mjd"])
            t = np.array([(p["mjd"] - 61354) * 24 for p in lc])
            rel = np.array([p["relative_to_stars"] if p["relative_to_stars"] is not None else np.nan for p in lc], float)
            err = np.array([p["relative_err"] if p["relative_err"] is not None else np.nan for p in lc], float)
            ax.errorbar(t, rel, err, fmt="o", ms=3, color=colours[band], label=band)
            ax.set_title(title, fontsize=8)
            ax.set_ylim(0.3, 1.2)
            ax.axhline(1.0, color="0.6", lw=0.6)
            ax.set_xlabel("hours since MJD 61354", fontsize=7)
            ax.set_ylabel("lead flux / (coadd flux x star ratio)", fontsize=7)
            ax.tick_params(labelsize=6)
        lc = sorted(after["bands"][band]["light_curve"], key=lambda p: p["mjd"])
        axes[2].errorbar([(p["mjd"] - 61354) * 24 for p in lc],
                         [p["star_ratio"] if p["star_ratio"] is not None else np.nan for p in lc],
                         [(p["star_scatter"] or 0) * (p["star_ratio"] or 0) for p in lc],
                         fmt="s", ms=3, color=colours[band], label=f"{band} stars")
    axes[0].legend(fontsize=6)
    axes[2].set_title("median forced/coadd flux of 20-40 nearby stars", fontsize=8)
    axes[2].set_xlabel("hours since MJD 61354", fontsize=7)
    axes[2].set_ylabel("star ratio (aperture fraction x zero point)", fontsize=7)
    axes[2].tick_params(labelsize=6)
    axes[2].legend(fontsize=6)
    fig.suptitle("#1102825: per-exposure flux against ordinary stars in the same exposures", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
