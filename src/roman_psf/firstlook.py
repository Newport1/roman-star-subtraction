"""First-look statistics, figures, candidate lists and image stamps for the cross-matched field catalog.

Everything here reads the cross-matched master table and the downloaded F158
mosaics (read-only) and writes new files under the report directory. The
candidate lists are leads for visual inspection, not discoveries.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .catalogs import AB_ZEROPOINT_NJY, chord, separation_arcsec, unit_vectors

NGC1316 = (50.673825, -37.208227)  # NED position of NGC 1316 / Fornax A
NGC1316_MASK_ARCMIN = 6.0  # covers the bright body (D25 about 12 x 8.5 arcmin)
EDGE_MARGIN_PX = 50
SATURATION_SAFE_MAG = 19.0  # brighter sources often have saturated cores in at least one band
BANDS_BY_WAVELENGTH = ("F062", "F146", "F158", "F213")


def load(path):
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    return {name: table[name].to_numpy(zero_copy_only=False) for name in table.column_names}


def _f(values):
    return np.asarray(values, dtype=float)


def nanomaggie_depth_to_mag(ivar, sigma=5.0):
    """Legacy Surveys depth (inverse variance in nanomaggies^-2) to a `sigma` point-source AB limit."""
    ivar = _f(ivar)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ivar > 0, 22.5 - 2.5 * np.log10(sigma / np.sqrt(ivar)), np.nan)


def bright_star_mask(ra, dec, star_ra, star_dec, star_mag, *, base_arcsec=None, ref_mag=None, max_arcsec=None):
    """True near bright stars; the radius grows by x2.5 per 2 mag brighter than `ref_mag` (spikes, ghosts)."""
    from scipy.spatial import cKDTree

    mask = np.zeros(len(ra), dtype=bool)
    if len(star_ra) == 0:
        return mask
    cfg = SELECTION["bright_star_mask"]
    base_arcsec = cfg["base_arcsec"] if base_arcsec is None else base_arcsec
    ref_mag = cfg["ref_mag"] if ref_mag is None else ref_mag
    max_arcsec = cfg["max_arcsec"] if max_arcsec is None else max_arcsec
    radius = np.clip(base_arcsec * 2.5 ** ((ref_mag - _f(star_mag)) / 2), base_arcsec, max_arcsec)
    tree = cKDTree(unit_vectors(ra, dec))
    for point, r in zip(unit_vectors(star_ra, star_dec), radius):
        mask[tree.query_ball_point(point, chord(r))] = True
    return mask


def ngc1316_mask(ra, dec, radius_arcmin=NGC1316_MASK_ARCMIN):
    centre = unit_vectors([NGC1316[0]], [NGC1316[1]])
    return separation_arcsec(unit_vectors(ra, dec), centre) < radius_arcmin * 60


def good_band(m, band):
    """Detected in `band` with clean flags, not near its tile edge."""
    return (m[f"detected_{band}"] & (m[f"{band}_psf_flags"] == 0) & (m[f"{band}_warning_flags"] == 0)
            & (_f(m[f"{band}_edge_px"]) > EDGE_MARGIN_PX))


def five_sigma_limit(mag, snr):
    sel = (snr > 4.5) & (snr < 5.5) & np.isfinite(mag)
    return float(np.median(mag[sel])) if sel.any() else float("nan")


def local_median(ra, dec, ref_ra, ref_dec, values, k=25):
    from scipy.spatial import cKDTree

    good = np.isfinite(values)
    tree = cKDTree(unit_vectors(ref_ra[good], ref_dec[good]))
    _, index = tree.query(unit_vectors(ra, dec), k=k)
    return np.nanmedian(values[good][index], axis=1)


def neighbour_count(ra, dec, ref_ra, ref_dec, radius_arcsec):
    from scipy.spatial import cKDTree

    tree = cKDTree(unit_vectors(ref_ra, ref_dec))
    return np.array([len(i) for i in tree.query_ball_point(unit_vectors(ra, dec), chord(radius_arcsec))])


# ---------------------------------------------------------------- statistics and figures

def statistics(m, manifest, xmatch):
    stats = {"master_rows": int(len(m["ra"])), "bands": {}}
    for band in BANDS_BY_WAVELENGTH:
        det = m[f"detected_{band}"]
        mag, snr = _f(m[f"{band}_kron_abmag"]), _f(m[f"{band}_snr_kron"])
        ext = m[f"{band}_is_extended"].astype(bool)
        stats["bands"][band] = {
            "unique_sources": int(manifest["bands"][band]["unique_sources"]),
            "detected_in_master": int(det.sum()),
            "only_this_band": int(manifest["bands"][band]["only_this_band"]),
            "five_sigma_kron_abmag": five_sigma_limit(mag[det], snr[det]),
            "kron_abmag_percentiles_5_50_95": np.nanpercentile(mag[det], [5, 50, 95]).round(2).tolist(),
            "extended": int((det & ext).sum()), "point_like": int((det & ~ext).sum()),
            "clean_flags": int(good_band(m, band).sum()),
        }
    stats["n_bands_histogram"] = np.bincount(m["n_bands"]).tolist()
    stats["astrometry_vs_gaia"] = xmatch.get("astrometry_vs_gaia")
    stats["external"] = {k: {kk: v.get(kk) for kk in ("service", "rows", "match_radius_arcsec",
                                                        "matched_master_rows", "unavailable", "date_utc")}
                         for k, v in xmatch["catalogs"].items()}
    return stats


def match_fractions(m, bins=np.arange(14, 29, 1.0)):
    mag = _f(m["F158_kron_abmag"])
    det = m["detected_F158"]
    out = {"F158_kron_abmag_bins": bins.tolist(), "fractions": {}}
    prefixes = [p for p in ("gaia", "ls", "simbad", "ned", "vz_ngc1316_gc", "vz_fds_dwarfs") if f"{p}_sep" in m]
    which = np.digitize(mag, bins) - 1
    for prefix in prefixes:
        matched = np.isfinite(_f(m[f"{prefix}_sep"]))
        frac = []
        for i in range(len(bins) - 1):
            sel = det & (which == i)
            frac.append(float(matched[sel].mean()) if sel.sum() >= 20 else None)
        out["fractions"][prefix] = frac
    return out


def figures(m, stats, fractions, outdir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    paths = {}
    colours = {"F062": "#3b6fb6", "F146": "#2a9d8f", "F158": "#e9a03b", "F213": "#c44e52"}

    fig, ax = plt.subplots(figsize=(6.4, 4), dpi=110)
    bins = np.arange(14, 30.01, 0.25)
    for band in BANDS_BY_WAVELENGTH:
        det = m[f"detected_{band}"]
        ax.hist(_f(m[f"{band}_kron_abmag"])[det], bins, histtype="step", lw=1.4, color=colours[band],
                label=f"{band} (5σ ≈ {stats['bands'][band]['five_sigma_kron_abmag']:.1f})")
    ax.set_yscale("log"); ax.set_xlabel("Kron AB magnitude"); ax.set_ylabel("sources / 0.25 mag")
    ax.legend(frameon=False, fontsize=8); ax.set_title("Fornax A, program 1060: unique L3 sources per band", fontsize=9)
    paths["depth"] = _save(fig, outdir / "magnitude_histograms.png")

    fig, ax = plt.subplots(figsize=(6.4, 4), dpi=110)
    centres = np.array(fractions["F158_kron_abmag_bins"][:-1]) + 0.5
    for prefix, frac in fractions["fractions"].items():
        ax.plot(centres, [np.nan if f is None else f for f in frac], marker="o", ms=3, label=prefix)
    ax.set_xlabel("F158 Kron AB magnitude"); ax.set_ylabel("fraction with a counterpart")
    ax.set_ylim(-0.02, 1.02); ax.legend(frameon=False, fontsize=8)
    ax.set_title("External match fraction vs Roman F158 magnitude", fontsize=9)
    paths["match_fractions"] = _save(fig, outdir / "match_fractions.png")

    four = good_band(m, "F062") & good_band(m, "F146") & good_band(m, "F158") & good_band(m, "F213")
    ext = m["F158_is_extended"].astype(bool)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=110)
    for ax, sel, title in ((axes[0], four & ~ext, "point-like"), (axes[1], four & ext, "extended")):
        x, y = _f(m["F062_aper04_mag"])[sel] - _f(m["F158_aper04_mag"])[sel], _f(m["F158_kron_abmag"])[sel]
        ok = np.isfinite(x) & np.isfinite(y)
        ax.hexbin(x[ok], y[ok], gridsize=120, bins="log", extent=(-2, 5, 14, 28), cmap="viridis", mincnt=1)
        ax.set_xlabel("F062 − F158 (0.4″ aperture)"); ax.set_title(f"{title}, clean in 4 bands (n={ok.sum()})", fontsize=9)
        ax.invert_yaxis()
    axes[0].set_ylabel("F158 Kron AB")
    paths["cmd"] = _save(fig, outdir / "colour_magnitude.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=110)
    for ax, sel, title in ((axes[0], four & ~ext, "point-like"), (axes[1], four & ext, "extended")):
        x = _f(m["F062_F146"])[sel] + _f(m["F146_F158"])[sel]
        y = _f(m["F158_F213"])[sel]
        ok = np.isfinite(x) & np.isfinite(y) & (_f(m["F158_snr_kron"])[sel] > 20)
        ax.hexbin(x[ok], y[ok], gridsize=120, bins="log", extent=(-2, 5, -1.5, 2), cmap="magma", mincnt=1)
        ax.set_xlabel("F062 − F158"); ax.set_title(f"{title}, F158 S/N > 20 (n={ok.sum()})", fontsize=9)
    axes[0].set_ylabel("F158 − F213")
    paths["colour_colour"] = _save(fig, outdir / "colour_colour.png")

    if "gaia_sep" in m:
        sel = np.isfinite(_f(m["gaia_sep"])) & m["detected_F158"]
        fig, ax = plt.subplots(figsize=(4.4, 4.2), dpi=110)
        ast = stats["astrometry_vs_gaia"] or {}
        ax.hist(_f(m["gaia_sep"])[sel], np.linspace(0, ast.get("match_radius_arcsec", 0.5), 50), color="#555")
        ax.set_xlabel("Roman − Gaia separation (arcsec)"); ax.set_ylabel("matches")
        ax.set_title(f"median offset ({ast.get('median_dra_arcsec', 0):+.3f}, {ast.get('median_ddec_arcsec', 0):+.3f})″, "
                     f"σ ≈ {ast.get('sigma_dra_arcsec', 0):.3f}″", fontsize=8)
        paths["astrometry"] = _save(fig, outdir / "gaia_separation.png")
    return paths


def _save(fig, path):
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- candidate lists

LEAD_COLUMNS = ["source_id", "ra", "dec", "F062_kron_abmag", "F146_kron_abmag", "F158_kron_abmag",
                "F213_kron_abmag", "F062_F146", "F146_F158", "F158_F213", "F158_is_extended", "F158_fwhm",
                "n_bands", "F158_psf_flags", "F158_edge_px", "F158_tile"]


BRIGHT_STAR_MAG = 17.0

# Every cut used to build the lead lists. `leads` reads its thresholds from here and the report
# manifest records this table, so a saved list can be tied to the settings that produced it.
SELECTION = {
    "edge_margin_px": EDGE_MARGIN_PX,
    "saturation_safe_mag": SATURATION_SAFE_MAG,
    "ngc1316": {"ra": NGC1316[0], "dec": NGC1316[1], "mask_radius_arcmin": NGC1316_MASK_ARCMIN},
    "bright_star_mask": {"gaia_g_or_f158_brighter_than": BRIGHT_STAR_MAG, "base_arcsec": 6.0, "ref_mag": 16.0,
                         "max_arcsec": 90.0, "rule": "radius x2.5 per 2 mag brighter than ref_mag"},
    "resolved_galaxy": {"min_size_arcsec": 1.0, "scale": 3.0},
    "unmatched_bright": {"min_f062_snr": 20.0, "no_external_within_arcsec": 1.5, "min_margin_over_ls_depth_mag": 2.0,
                         "ls_coverage_radius_arcsec": 60.0, "ls_coverage_min_sources": 10, "min_bands": 3},
    "extreme_colours": {"min_snr_each_band": 15.0, "min_robust_sigma": 6.0},
    "external_without_roman": {"coverage_radius_arcsec": 20.0, "coverage_min_roman_sources": 20,
                               "no_roman_within_arcsec": 1.5, "ls_min_snr_r": 10.0, "ls_r_brighter_than": 22.0,
                               "gaia_g_fainter_than": 18.0, "gaia_g_brighter_than": 20.5},
    "motion_or_variability": {"min_proper_motion_mas_yr": 50.0, "min_ls_snr_r": 20.0, "min_f062_snr": 20.0,
                              "min_residual_mag": 1.0, "min_residual_sigma": 6.0, "min_fit_sources": 10},
    "single_band_bright": {"min_snr": 30.0, "coverage_radius_arcsec": 30.0, "coverage_min_sources": 10,
                           "fwhm_over_stellar_min": 0.85, "fwhm_over_stellar_max": 2.0,
                           "mag_above_five_sigma_limit": 2.5, "no_other_band_within_arcsec": 2.0},
    "top_leads_per_list": {"unmatched_bright": 6, "extreme_colours": 8, "external_without_roman": 6,
                           "motion_or_variability": 4, "single_band_bright": 6},
    "stamp_size_px": 96,
}


def _context(m, external_dir=None):
    """Bright stars to mask around: the whole cached Gaia catalogue plus bright Roman detections.

    Saturated stars are often missing from Roman's prompt catalogue, so the Gaia stars are read
    from the cache, moved to the Roman epoch, and used whether or not Roman matched them. The
    Gaia columns attached to the master table are the fallback when there is no cache.
    """
    star_ra, star_dec, star_mag = [], [], []
    cache = Path(external_dir) / "gaia_dr3.parquet" if external_dir is not None else None
    if cache is not None and cache.exists():
        import pyarrow.parquet as pq

        from .external import propagate_gaia

        g = pq.read_table(cache)
        g = {c: g[c].to_numpy(zero_copy_only=False) for c in g.column_names}
        gra, gdec = propagate_gaia(g)
        mag = _f(g["phot_g_mean_mag"])
        bright_g = np.isfinite(mag) & (mag < BRIGHT_STAR_MAG)
        star_ra.append(gra[bright_g]); star_dec.append(gdec[bright_g]); star_mag.append(mag[bright_g])
    elif "gaia_phot_g_mean_mag" in m:
        g = _f(m["gaia_phot_g_mean_mag"])
        bright_g = np.isfinite(g) & (g < BRIGHT_STAR_MAG)
        star_ra.append(m["ra"][bright_g]); star_dec.append(m["dec"][bright_g]); star_mag.append(g[bright_g])
    # Bright stars from the Roman catalogue itself (saturated cores are often missing; use the
    # brightest Roman detections and external bright stars together).
    bright = m["detected_F158"] & (_f(m["F158_kron_abmag"]) < BRIGHT_STAR_MAG) & ~m["F158_is_extended"].astype(bool)
    star_ra.append(m["ra"][bright]); star_dec.append(m["dec"][bright]); star_mag.append(_f(m["F158_kron_abmag"])[bright])
    return np.concatenate(star_ra), np.concatenate(star_dec), np.concatenate(star_mag)


def leads(m, external_dir, outdir, *, star_catalog=None, raw_dir=None, unavailable=None):
    """Write the candidate CSV files and return {list name: indices into m, reasons}.

    Lists that need an external catalogue absent from `external_dir` come back empty, and the
    reason goes into the optional `unavailable` dict (list name -> reason).
    """
    unavailable = {} if unavailable is None else unavailable
    outdir.mkdir(parents=True, exist_ok=True)
    ra, dec = m["ra"], m["dec"]
    s_ra, s_dec, s_mag = star_catalog if star_catalog is not None else _context(m, external_dir)
    near_star = bright_star_mask(ra, dec, s_ra, s_dec, s_mag)
    in_ngc1316 = ngc1316_mask(ra, dec)
    clean158 = good_band(m, "F158")
    base_ok = ~near_star & ~in_ngc1316
    no_external = np.ones(len(ra), dtype=bool)
    for prefix in ("gaia", "ls", "simbad", "ned"):
        if f"{prefix}_sep" in m:
            no_external &= ~np.isfinite(_f(m[f"{prefix}_sep"]))
    for key in [k for k in m if k.startswith("vz_") and k.endswith("_sep")]:
        no_external &= ~np.isfinite(_f(m[key]))

    import pyarrow.parquet as pq

    legacy_path = Path(external_dir) / "legacy_dr10.parquet"
    legacy = None
    if legacy_path.exists():
        legacy = pq.read_table(legacy_path)
        legacy = {c: legacy[c].to_numpy(zero_copy_only=False) for c in legacy.column_names}
    results = {}

    # 1. Bright in F062 (close to LS r/i) well above the local Legacy depth, but no external counterpart.
    cut = SELECTION["unmatched_bright"]
    cand = base_ok & good_band(m, "F062") & no_external & (_f(m["F062_snr_kron"]) > cut["min_f062_snr"])
    idx = np.flatnonzero(cand)
    if legacy is None:
        # This list compares against the local Legacy depth and coverage, so without Legacy it is not made;
        # the other Legacy-based cuts (galaxy light, LS external sources) are skipped.
        unavailable["unmatched_bright"] = f"no Legacy Surveys DR10 cache ({legacy_path.name}) in {external_dir}"
        idx = idx[:0]
        legacy = {name: np.array([], dtype=float)
                  for name in ("ra", "dec", "psfdepth_r", "shape_r", "snr_r", "maskbits", "mag_r", "ls_id")}
    ls_depth_r = nanomaggie_depth_to_mag(legacy["psfdepth_r"])
    local_r = (local_median(ra[idx], dec[idx], _f(legacy["ra"]), _f(legacy["dec"]), ls_depth_r) if len(idx)
               else np.array([], dtype=float))
    # No source from any external catalogue within 1.5 arcsec (stricter than the matching radii).
    all_ra, all_dec = _all_external_positions(external_dir)
    far = _no_neighbour(ra[idx], dec[idx], all_ra, all_dec, cut["no_external_within_arcsec"])
    margin = local_r - _f(m["F062_kron_abmag"])[idx]
    ls_ra, ls_dec = _f(legacy["ra"]), _f(legacy["dec"])
    ls_covered = neighbour_count(ra[idx], dec[idx], ls_ra, ls_dec, cut["ls_coverage_radius_arcsec"]) \
        >= cut["ls_coverage_min_sources"]
    # Not inside the light of an LS-resolved galaxy (Roman splits large galaxies into knots).
    outside_galaxy = ~_inside_resolved_galaxies(ra[idx], dec[idx], legacy)
    # Compact in both F062 and F158: large Roman-resolved galaxies are split into many knots that
    # have no one-to-one LS counterpart, so extended sources are left out of this list.
    compact = ~m["F062_is_extended"][idx].astype(bool) & ~m["F158_is_extended"][idx].astype(bool)
    keep = (margin > cut["min_margin_over_ls_depth_mag"]) & far & ls_covered & outside_galaxy & compact \
        & (m["n_bands"][idx] >= cut["min_bands"])
    results["unmatched_bright"] = (idx[keep], [f"F062={_f(m['F062_kron_abmag'])[i]:.2f} is {g:.1f} mag above local "
                                                f"LS DR10 r 5σ depth {d:.2f}; no LS/Gaia/SIMBAD/NED source within 1.5″"
                                                for i, g, d in zip(idx[keep], margin[keep], local_r[keep])],
                                   -margin[keep])

    # 2. Extreme colours across the four bands with clean flags in all of them.
    four = good_band(m, "F062") & good_band(m, "F146") & good_band(m, "F158") & good_band(m, "F213") & base_ok
    cut = SELECTION["extreme_colours"]
    four &= np.all([_f(m[f"{b}_snr_kron"]) > cut["min_snr_each_band"] for b in BANDS_BY_WAVELENGTH], axis=0)
    # Bright stars have saturated, masked cores whose aperture photometry differs between bands.
    four &= np.all([_f(m[f"{b}_kron_abmag"]) > SATURATION_SAFE_MAG for b in BANDS_BY_WAVELENGTH], axis=0)
    colours = ["F062_F146", "F146_F158", "F158_F213"]
    score = np.zeros(len(ra))
    detail = {}
    for c in colours:
        values, errors = _f(m[c]), _f(m[f"{c}_err"])
        ref = values[four & np.isfinite(values)]
        centre, spread = np.median(ref), 1.4826 * np.median(np.abs(ref - np.median(ref)))
        z = (values - centre) / np.hypot(spread, errors)
        detail[c] = (values, z)
        score = np.maximum(score, np.abs(np.nan_to_num(z)))
    idx = np.flatnonzero(four & (score > cut["min_robust_sigma"]))
    results["extreme_colours"] = (idx, [", ".join(f"{c}={detail[c][0][i]:+.2f} ({detail[c][1][i]:+.1f}σ)" for c in colours)
                                        for i in idx], -score[idx])

    # 3. External sources inside good Roman coverage with no Roman counterpart.
    rows, reasons, scores = [], [], []
    roman_points = (ra, dec)
    cut = SELECTION["external_without_roman"]
    for name, ext_ra, ext_dec, mag, label, limit in _external_point_sets(external_dir, legacy):
        dense = neighbour_count(ext_ra, ext_dec, *roman_points, cut["coverage_radius_arcsec"]) \
            >= cut["coverage_min_roman_sources"]  # inside Roman coverage
        missing = _no_neighbour(ext_ra, ext_dec, *roman_points, cut["no_roman_within_arcsec"])
        ok = dense & missing & (mag < limit) & ~ngc1316_mask(ext_ra, ext_dec) \
            & ~bright_star_mask(ext_ra, ext_dec, s_ra, s_dec, s_mag)
        candidates = np.flatnonzero(ok)
        if raw_dir is not None and len(candidates):
            weight = mosaic_weight(raw_dir, ext_ra[candidates], ext_dec[candidates])
            candidates = candidates[weight > 0]
        for i in candidates:
            rows.append((name, label[i], float(ext_ra[i]), float(ext_dec[i]), float(mag[i])))
            reasons.append(f"{name} {label[i]} mag {mag[i]:.2f}: no Roman source within 1.5″ although "
                           f"≥20 Roman sources lie within 20″")
            scores.append(mag[i])
    _write_external_leads(outdir / "leads_external_without_roman.csv", rows, reasons)
    results["external_without_roman"] = (rows, reasons, np.array(scores))

    # 4. High proper motion, or a large brightness change against Legacy DR10.
    rows4, reasons4, score4 = [], [], []
    cut = SELECTION["motion_or_variability"]
    if "gaia_pmra" in m:
        pm = np.hypot(_f(m["gaia_pmra"]), _f(m["gaia_pmdec"]))
        hp = np.flatnonzero(np.isfinite(pm) & (pm > cut["min_proper_motion_mas_yr"]) & base_ok)
        rows4 += hp.tolist()
        reasons4 += [f"Gaia DR3 proper motion {pm[i]:.0f} mas/yr (G={_f(m['gaia_phot_g_mean_mag'])[i]:.2f})" for i in hp]
        score4 += (-pm[hp]).tolist()
    if "ls_mag_r" not in m:
        unavailable["motion_or_variability: Legacy brightness check"] = "no Legacy Surveys DR10 match columns"
    if "ls_mag_r" in m:
        sel = good_band(m, "F062") & np.isfinite(_f(m["ls_mag_r"])) & np.isfinite(_f(m["ls_mag_z"])) & base_ok \
            & (_f(m["ls_snr_r"]) > cut["min_ls_snr_r"]) & (_f(m["F062_snr_kron"]) > cut["min_f062_snr"]) \
            & ~m["F062_is_extended"].astype(bool) \
            & np.char.equal(m["ls_type"].astype(str), "PSF")
        delta = _f(m["F062_aper04_mag"]) - _f(m["ls_mag_r"])
        colour = _f(m["ls_mag_r"]) - _f(m["ls_mag_z"])
        big, resid, spread = variability_outliers(delta, colour, sel, cut)
        rows4 += big.tolist()
        reasons4 += [f"F062 vs LS r differs by {resid[i]:+.2f} mag from the colour trend (σ≈{spread:.2f}); "
                     f"possible variable/transient" for i in big]
        score4 += (-np.abs(resid[big])).tolist()
    results["motion_or_variability"] = (np.array(rows4, dtype=int), reasons4, np.array(score4))

    # 5. Bright sources found in exactly one band: the bands were observed hours apart, so these may
    #    be moving solar-system objects or transients (or artefacts).
    single = (m["n_bands"] == 1) & base_ok
    cut = SELECTION["single_band_bright"]
    single_ok = np.zeros(len(ra), dtype=bool)
    for band in BANDS_BY_WAVELENGTH:
        single_ok |= single & good_band(m, band) & (_f(m[f"{band}_snr_kron"]) > cut["min_snr"]) \
            & ~m[f"{band}_is_extended"].astype(bool)
    idx = np.flatnonzero(single_ok)
    # Every other band must have data here: at least 10 of its detections within 30 arcsec.
    covered = np.ones(len(idx), dtype=bool)
    for band in BANDS_BY_WAVELENGTH:
        det = m[f"detected_{band}"]
        counts = neighbour_count(ra[idx], dec[idx], ra[det], dec[det], cut["coverage_radius_arcsec"])
        covered &= counts >= cut["coverage_min_sources"]
    idx = idx[covered]
    # Cosmic-ray and hot-pixel residuals are sharper than the PSF; real objects are at least PSF-wide
    # and comfortably above the band's 5-sigma limit.
    keep = np.zeros(len(idx), dtype=bool)
    for band in BANDS_BY_WAVELENGTH:
        on = m[f"detected_{band}"][idx]
        star_fwhm = _stellar_fwhm(m, band)
        limit = five_sigma_limit(_f(m[f"{band}_kron_abmag"])[m[f"detected_{band}"]],
                                 _f(m[f"{band}_snr_kron"])[m[f"detected_{band}"]])
        fwhm, mag = _f(m[f"{band}_fwhm"])[idx], _f(m[f"{band}_kron_abmag"])[idx]
        keep |= on & (fwhm > cut["fwhm_over_stellar_min"] * star_fwhm) \
            & (fwhm < cut["fwhm_over_stellar_max"] * star_fwhm) & (mag < limit - cut["mag_above_five_sigma_limit"])
    idx = idx[keep]
    # Nothing from any other band within 2 arcsec (a saturated star can be missing from the other
    # bands' catalogues or be offset beyond the 0.2 arcsec band-matching radius), not inside a resolved
    # galaxy, and too faint to saturate in the other bands.
    others = np.ones(len(idx), dtype=bool)
    for band in BANDS_BY_WAVELENGTH:
        det = m[f"detected_{band}"]
        alone = _no_neighbour(ra[idx], dec[idx], ra[det], dec[det], cut["no_other_band_within_arcsec"])
        others &= np.where(m[f"detected_{band}"][idx], True, alone)
    single_mag = np.array([_f(m[f"{next(b for b in BANDS_BY_WAVELENGTH if m[f'detected_{b}'][i])}_kron_abmag"])[i]
                           for i in idx])
    idx = idx[others & (single_mag > SATURATION_SAFE_MAG) & ~_inside_resolved_galaxies(ra[idx], dec[idx], legacy)]
    band_of = np.array([next(b for b in BANDS_BY_WAVELENGTH if m[f"detected_{b}"][i]) for i in idx])
    snr = np.array([_f(m[f"{b}_snr_kron"])[i] for b, i in zip(band_of, idx)])
    results["single_band_bright"] = (idx, [f"only in {b} (S/N {s:.0f}); other bands observed hours apart"
                                           for b, s in zip(band_of, snr)], -snr)

    for name, (idx, reasons, score) in results.items():
        if name == "external_without_roman":
            continue
        order = np.argsort(score, kind="stable")
        _write_leads(outdir / f"leads_{name}.csv", m, np.asarray(idx)[order], [reasons[i] for i in order],
                     near_star, in_ngc1316)
    return results


def variability_outliers(delta, colour, selected, cut=None):
    """Indices whose Roman-minus-Legacy magnitude departs from the colour trend, with residuals and spread.

    Only sources with a finite difference and colour enter the fit; with too few of them there is
    no trend to compare against and nothing is returned.
    """
    cut = cut or SELECTION["motion_or_variability"]
    delta, colour = _f(delta), _f(colour)
    idx = np.flatnonzero(np.asarray(selected, dtype=bool) & np.isfinite(delta) & np.isfinite(colour))
    if len(idx) < cut["min_fit_sources"]:
        return np.array([], dtype=int), np.full(len(delta), np.nan), float("nan")
    fit = np.polyfit(colour[idx], delta[idx], 2)
    resid = delta - np.polyval(fit, colour)
    centred = resid[idx] - np.median(resid[idx])
    spread = 1.4826 * np.median(np.abs(centred))
    big = idx[np.abs(centred) > max(cut["min_residual_mag"], cut["min_residual_sigma"] * spread)]
    return big, resid, float(spread)


def _inside_resolved_galaxies(ra, dec, legacy, *, min_size=SELECTION["resolved_galaxy"]["min_size_arcsec"],
                              scale=SELECTION["resolved_galaxy"]["scale"]):
    """True within `scale` x the half-light radius (+2 arcsec) of any LS source larger than `min_size`."""
    from scipy.spatial import cKDTree

    size = np.nan_to_num(_f(legacy["shape_r"]))
    big = size > min_size
    inside = np.zeros(len(ra), dtype=bool)
    if not big.any() or len(ra) == 0:
        return inside
    tree = cKDTree(unit_vectors(ra, dec))
    for point, r in zip(unit_vectors(_f(legacy["ra"])[big], _f(legacy["dec"])[big]), size[big]):
        inside[tree.query_ball_point(point, chord(scale * r + 2.0))] = True
    return inside


def _stellar_fwhm(m, band):
    sel = good_band(m, band) & ~m[f"{band}_is_extended"].astype(bool) & (_f(m[f"{band}_snr_kron"]) > 50) \
        & (_f(m[f"{band}_snr_kron"]) < 500)
    return float(np.nanmedian(_f(m[f"{band}_fwhm"])[sel]))


def _all_external_positions(external_dir):
    """Positions of every cached external source (Gaia moved to the Roman epoch)."""
    import pyarrow.parquet as pq

    from .external import propagate_gaia

    ras, decs = [], []
    for path in sorted(Path(external_dir).glob("*.parquet")):
        table = pq.read_table(path)
        cols = {c: table[c].to_numpy(zero_copy_only=False) for c in table.column_names}
        if "ra" not in cols or len(cols["ra"]) == 0:
            continue
        if path.stem == "gaia_dr3":
            r, d = propagate_gaia(cols)
            ras.append(_f(cols["ra"])); decs.append(_f(cols["dec"]))  # 2016 position too
        else:
            r, d = _f(cols["ra"]), _f(cols["dec"])
        ras.append(r); decs.append(d)
    if not ras:
        return np.array([], dtype=float), np.array([], dtype=float)
    ra, dec = np.concatenate(ras), np.concatenate(decs)
    ok = np.isfinite(ra) & np.isfinite(dec)
    return ra[ok], dec[ok]


def _nearest_with_sep(ra, dec, ref_ra, ref_dec, radius_arcsec):
    from scipy.spatial import cKDTree

    points, ref = unit_vectors(ra, dec), unit_vectors(ref_ra, ref_dec)
    distance, index = cKDTree(ref).query(points, distance_upper_bound=chord(radius_arcsec))
    found = np.isfinite(distance)
    sep = np.full(len(points), np.nan)
    sep[found] = separation_arcsec(points[found], ref[index[found]])
    return np.where(found, index, -1), sep


def _no_neighbour(ra, dec, ref_ra, ref_dec, radius_arcsec):
    from scipy.spatial import cKDTree

    if len(ref_ra) == 0 or len(ra) == 0:
        return np.ones(len(ra), dtype=bool)
    distance, _ = cKDTree(unit_vectors(ref_ra, ref_dec)).query(unit_vectors(ra, dec),
                                                                distance_upper_bound=chord(radius_arcsec))
    return ~np.isfinite(distance)


def _external_point_sets(external_dir, legacy):
    import pyarrow.parquet as pq

    # Legacy: compact, confidently detected sources brighter than r = 22.
    cut = SELECTION["external_without_roman"]
    good = (np.asarray(legacy["snr_r"], dtype=float) > cut["ls_min_snr_r"]) & (np.asarray(legacy["maskbits"]) == 0)
    if good.any():
        yield ("LS-DR10", _f(legacy["ra"])[good], _f(legacy["dec"])[good], _f(legacy["mag_r"])[good],
               np.asarray(legacy["ls_id"])[good].astype(str), cut["ls_r_brighter_than"])
    path = Path(external_dir) / "gaia_dr3.parquet"
    if path.exists():
        from .external import propagate_gaia

        g = pq.read_table(path)
        g = {c: g[c].to_numpy(zero_copy_only=False) for c in g.column_names}
        gra, gdec = propagate_gaia(g)
        # Fainter than G = 18 to avoid saturated stars, which Roman's prompt catalogue drops.
        mag = _f(g["phot_g_mean_mag"])
        yield ("Gaia-DR3", gra, gdec, np.where(mag > cut["gaia_g_fainter_than"], mag, np.inf),
               np.asarray(g["source_id"]).astype(str), cut["gaia_g_brighter_than"])


def _write_leads(path, m, idx, reasons, near_star, in_ngc1316):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(LEAD_COLUMNS + ["near_bright_star", "in_ngc1316_body", "reason"])
        for i, reason in zip(idx, reasons):
            row = []
            for c in LEAD_COLUMNS:
                v = m[c][i]
                row.append(f"{v:.7f}" if c in ("ra", "dec") else (f"{v:.3f}" if isinstance(v, (float, np.floating)) else v))
            writer.writerow(row + [bool(near_star[i]), bool(in_ngc1316[i]), reason])


def _write_external_leads(path, rows, reasons):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["catalog", "id", "ra", "dec", "mag", "reason"])
        for (cat, ident, r, d, mag), reason in sorted(zip(rows, reasons), key=lambda x: x[0][4]):
            writer.writerow([cat, ident, f"{r:.7f}", f"{d:.7f}", f"{mag:.3f}", reason])


# ---------------------------------------------------------------- image stamps

def mosaic_footprints(raw_dir, band="f158"):
    """(path, ra/dec polygon) for each mosaic, read from the matching catalogue's metadata (cheap)."""
    import pyarrow.parquet as pq

    out = []
    for cat in sorted(Path(raw_dir).glob(f"r01060_p_*_{band}_cat.parquet")):
        meta = pq.read_schema(cat).metadata
        poly = np.array(meta[b"roman.meta.wcsinfo.s_region"].decode().split()[2:], dtype=float).reshape(-1, 2)
        mosaic = cat.with_name(cat.name.replace("_cat.parquet", "_coadd.asdf"))
        if mosaic.exists():
            out.append((mosaic, poly))
    return out


def _best_mosaic(footprints, ra, dec):
    best = None
    for mosaic, poly in footprints:
        if _inside(poly, ra, dec):
            centre = poly.mean(axis=0)
            d = np.hypot((centre[0] - ra) * np.cos(np.radians(dec)), centre[1] - dec)
            if best is None or d < best[1]:
                best = (mosaic, d)
    return None if best is None else best[0]


def mosaic_weight(raw_dir, ra, dec, *, box=5):
    """Minimum F158 mosaic weight in a small box at each position (0 where there is no data)."""
    import asdf
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    footprints = mosaic_footprints(raw_dir)
    weight = np.zeros(len(ra))
    groups = {}
    for k, (r, d) in enumerate(zip(ra, dec)):
        mosaic = _best_mosaic(footprints, r, d)
        if mosaic is not None:
            groups.setdefault(mosaic, []).append(k)
    for mosaic, items in groups.items():
        with asdf.open(mosaic, lazy_load=True, memmap=True) as af:
            w, data, wcs = af["roman"]["weight"], af["roman"]["data"], af["roman"]["meta"]["wcs"]
            for k in items:
                x, y = wcs.world_to_pixel(SkyCoord(ra[k] * u.deg, dec[k] * u.deg))
                x, y = int(round(float(x))), int(round(float(y)))
                if not (box <= x < w.shape[1] - box and box <= y < w.shape[0] - box):
                    continue
                patch = np.asarray(w[y - box:y + box + 1, x - box:x + box + 1], dtype=float)
                pix = np.asarray(data[y - box:y + box + 1, x - box:x + box + 1], dtype=float)
                weight[k] = 0.0 if not np.isfinite(pix).all() else float(np.nanmin(patch))
    return weight


def _inside(poly, ra, dec):
    from matplotlib.path import Path as MPath

    return MPath(poly).contains_point((ra, dec))


MOSAIC_PLANES = ("data", "err", "weight", "var_poisson", "var_rnoise", "var_flat", "var_sky", "context", "dq")
PNG_STRETCH = {"kind": "arcsinh((clip((pixel - lo) / (hi - lo), -0.1, inf)) * 10)",
               "lo_percentile": 5.0, "hi_percentile": 99.7, "softening": 10.0, "clip_low": -0.1}


def sliced_wcs(wcs, x0, y0, shape):
    """Copy of a GWCS whose pixel (0, 0) is parent pixel (x0, y0); the parent object is untouched."""
    import copy

    from astropy.modeling.models import Shift

    out = copy.deepcopy(wcs)
    out.insert_transform(out.input_frame, Shift(x0) & Shift(y0), after=True)
    out.bounding_box = ((-0.5, shape[1] - 0.5), (-0.5, shape[0] - 0.5))
    return out


def cutout_product(roman, mosaic_name, mosaic_sha256, ra, dec, out_path, *, size=96, target=None,
                   digest_source=None, planes=None,
                   note="Pixels copied unchanged from the L3 prompt mosaic (read-only); no resampling."):
    """Write an ASDF cut-out of an L3 mosaic node (read-only) and return (pixels, provenance).

    Every 2-D/3-D plane listed in MOSAIC_PLANES that the mosaic has is sliced without any change of
    value or dtype. The cut-out GWCS is the mosaic GWCS shifted to the cut-out origin.
    """
    import asdf
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    data, wcs = roman["data"], roman["meta"]["wcs"]
    x, y = wcs.world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg))
    xi, yi = int(round(float(x))), int(round(float(y)))
    h = size // 2
    y0, y1 = max(yi - h, 0), min(yi + h, data.shape[0])
    x0, x1 = max(xi - h, 0), min(xi + h, data.shape[1])
    if y1 <= y0 or x1 <= x0:
        return None, None
    planes, present, missing = {}, [], []
    for name in (planes or MOSAIC_PLANES):
        if name not in roman:
            missing.append(name)
            continue
        plane = roman[name]
        planes[name] = np.array(plane[..., y0:y1, x0:x1])
        present.append(name)
    cut = planes["data"]
    finite = cut[np.isfinite(cut)]
    lo, hi = (np.percentile(finite, [PNG_STRETCH["lo_percentile"], PNG_STRETCH["hi_percentile"]])
              if finite.size else (0.0, 1.0))
    provenance = {
        "cutout": str(out_path).replace("\\", "/"),
        "source_mosaic": mosaic_name,
        "source_mosaic_sha256": mosaic_sha256,
        "source_mosaic_sha256_source": digest_source,
        "pixel_bounds": {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "convention": "0-based, end-exclusive, [y0:y1, x0:x1]"},
        "target_pixel_in_cutout": [float(x) - x0, float(y) - y0],
    }
    tree = {
        "target": {"ra": float(ra), "dec": float(dec), **(target or {})},
        "provenance": provenance,
        "planes_present": present,
        "planes_missing": missing,
        **planes,
        "wcs": sliced_wcs(wcs, x0, y0, cut.shape),
        "origin_xy": [x0, y0],
        "png_stretch": {**PNG_STRETCH, "lo": float(lo), "hi": float(hi)},
        "note": note,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with asdf.AsdfFile(tree) as product:
        product.write_to(out_path)
    return (cut, float(lo), float(hi), float(x) - x0, float(y) - y0), provenance


def _slug(text):
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_")


def stamps(targets, raw_dir, path, *, size=SELECTION["stamp_size_px"], columns=6, cutout_dir=None, digests=None):
    """Contact sheet of F158 cut-outs around (ra, dec, title) targets, read-only from the mosaics.

    With `cutout_dir`, an ASDF product per target keeps the unstretched pixels, the ancillary planes and
    the cut-out WCS. Returns (path, provenance list aligned with `targets`; None where no mosaic).
    """
    if not targets:  # no leads is a valid outcome: no sheet, and the report still completes
        Path(path).unlink(missing_ok=True)  # a sheet left from an earlier run would no longer match the leads
        return None, []
    import asdf
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .catalogs import verified_digest

    digests = digests or {}
    cutout_dir = Path(cutout_dir) if cutout_dir else Path(path).parent / "cutouts"
    footprints = mosaic_footprints(raw_dir)
    rows = int(np.ceil(len(targets) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 1.9, rows * 2.15), dpi=100)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    by_mosaic, provenance = {}, [None] * len(targets)
    for k, (ra, dec, title) in enumerate(targets):
        mosaic = _best_mosaic(footprints, ra, dec)
        if mosaic is None:
            axes[k].set_title(f"{title}\n(no F158 mosaic)", fontsize=6)
            continue
        by_mosaic.setdefault(mosaic, []).append((k, ra, dec, title))
    for mosaic, items in by_mosaic.items():
        # Hash the file being opened, so the provenance names the pixels actually rendered.
        digest, source = verified_digest(mosaic, digests)
        with asdf.open(mosaic, lazy_load=True, memmap=True) as af:
            for k, ra, dec, title in items:
                out = cutout_dir / f"{k + 1:02d}_{_slug(title)}.asdf"
                cut, prov = cutout_product(af["roman"], mosaic.name, digest, ra, dec, out, size=size,
                                           target={"panel": title, "order": k + 1}, digest_source=source)
                provenance[k] = prov
                ax = axes[k]
                if cut is not None:
                    pixels, lo, hi, tx, ty = cut
                    scale = max(hi - lo, 1e-12)
                    stretched = np.arcsinh(np.clip((pixels.astype(float) - lo) / scale, PNG_STRETCH["clip_low"], None)
                                           * PNG_STRETCH["softening"])
                    ax.imshow(stretched, origin="lower", cmap="gray")
                    ax.plot([tx], [ty], marker="+", color="#ff4040", ms=10, mew=0.6, alpha=0.6)
                ax.set_title(title, fontsize=6)
    fig.suptitle(f"F158 L3 mosaic stamps, {size} px ≈ {size * 0.055:.1f}″ (north not necessarily up)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path, provenance

# ---------------------------------------------------------------- report

def top_leads(results, m, per_list=None):
    """Up to ~30 targets across the lists for the contact sheet: (ra, dec, title, list, reason)."""
    per_list = per_list or SELECTION["top_leads_per_list"]
    short = {"unmatched_bright": "noLS", "extreme_colours": "colour", "external_without_roman": "noRoman",
             "motion_or_variability": "pm/var", "single_band_bright": "1band"}
    targets = []
    for name, count in per_list.items():
        idx, reasons, score = results[name]
        order = np.argsort(score, kind="stable")[:count]
        for k in order:
            if name == "external_without_roman":
                cat, ident, r, d, mag = idx[k]
                targets.append((r, d, f"{short[name]} {cat} {mag:.1f}", name, reasons[k]))
            else:
                i = int(np.asarray(idx)[k])
                targets.append((float(m["ra"][i]), float(m["dec"][i]), f"{short[name]} #{int(m['source_id'][i])}",
                                name, reasons[k]))
    return targets


def software_versions():
    import platform
    from importlib import metadata

    versions = {"python": platform.python_version()}
    for name in ("roman-star-subtraction", "numpy", "scipy", "pyarrow", "astropy", "matplotlib", "asdf", "gwcs"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _input_digests(catalog_dir, external_dir):
    """Digests of the tables this report read: the cross-matched master and the external caches."""
    from .catalogs import file_sha256

    paths = [Path(catalog_dir) / "master_l3_xmatch.parquet", *sorted(Path(external_dir).glob("*.parquet"))]
    return [{"filename": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path)}
            for path in paths if path.exists()]


def run_firstlook(catalog_dir, external_dir, raw_dir, report_dir, *, receipts=(), log=print):
    catalog_dir, report_dir = Path(catalog_dir), Path(report_dir)
    figdir = report_dir / "figures"
    leaddir = report_dir / "leads"
    m = load(catalog_dir / "master_l3_xmatch.parquet")
    manifest = json.loads((catalog_dir / "master_l3.json").read_text(encoding="utf-8"))
    xmatch = json.loads((catalog_dir / "master_l3_xmatch.json").read_text(encoding="utf-8"))
    stats = statistics(m, manifest, xmatch)
    fractions = match_fractions(m)
    paths = figures(m, stats, fractions, figdir)
    unavailable = {}
    results = leads(m, external_dir, leaddir, raw_dir=raw_dir, unavailable=unavailable)
    targets = top_leads(results, m)
    from .catalogs import receipt_digests

    sheet, provenance = stamps([(r, d, t) for r, d, t, _, _ in targets], raw_dir, figdir / "lead_stamps_f158.png",
                               cutout_dir=leaddir / "cutouts", digests=receipt_digests(receipts))
    stats["inputs"] = _input_digests(catalog_dir, external_dir)
    stats["selection"] = SELECTION
    stats["software"] = software_versions()
    stats["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    stats["leads"] = {name: len(value[1]) for name, value in results.items()}
    stats["leads_unavailable"] = unavailable
    stats["top_leads"] = [{"panel": t, "ra": r, "dec": d, "list": name, "reason": reason, **(prov or {})}
                          for (r, d, t, name, reason), prov in zip(targets, provenance)]
    stats["match_fractions"] = fractions
    (report_dir / "firstlook.json").write_text(json.dumps(stats, indent=2, default=float) + "\n", encoding="utf-8")
    with (leaddir / "top_leads.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "ra", "dec", "list", "reason", "cutout", "source_mosaic", "source_mosaic_sha256",
                         "x0", "x1", "y0", "y1"])
        for (r, d, t, name, reason), prov in zip(targets, provenance):
            prov = prov or {}
            bounds = prov.get("pixel_bounds", {})
            writer.writerow([t, f"{r:.7f}", f"{d:.7f}", name, reason, prov.get("cutout", ""),
                             prov.get("source_mosaic", ""), prov.get("source_mosaic_sha256", ""),
                             *(bounds.get(key, "") for key in ("x0", "x1", "y0", "y1"))])
    if log:
        log(json.dumps(stats["leads"]))
    return stats, paths, sheet, targets