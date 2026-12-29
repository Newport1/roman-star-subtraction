"""Vetting of the uncatalogued detections in the sky released by the bright-star subtraction.

Every `new` zone detection that is not in master_l3 is measured the same way as a reference sample
(catalogued sources in the same zones and in blank sky):

- shape and flux on the star-subtracted F158 cut-out;
- forced photometry on every local L2 `_cal` exposure in the four bands. On a spike, the flux at the
  position mirrored through the star is subtracted, which cancels the spike and halo light;
- persistence, single-exposure and variability checks per exposure;
- association with larger catalogued Roman sources and with the cached external catalogues.

Colours are aperture colours compared with the reference sample measured in the same apertures, so no
zero-point tie to nearby Kron magnitudes is needed (that tie fails near NGC 1316).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import l2vet
from . import spike_stats as T
from . import spikes as S

AB_NJY = 31.4
BANDS = ("F062", "F146", "F158", "F213")
COLOURS = (("F062", "F158"), ("F146", "F158"), ("F158", "F213"))

SETTINGS = {
    "aperture_arcsec": 0.2, "annulus_arcsec": (0.6, 1.0), "edge_margin_arcsec": 1.5,
    "on_spike_deg": 3.0,  # closer than this to a spike: mirror-differenced fluxes
    "mirror_source_snr": 5.0,  # a mirror position brighter than the target's own ring by this: contaminated
    "confirm_snr": 3.0,  # all other bands together, or
    "confirm_single_snr": 4.0,  # any one of them: a source may be absent from some bands
    "n_locus_blank": 3000,
    "min_locus": 25, "locus_neighbours": 150, "colour_err_floor": 0.05,
    "outlier_sigma": 3.5,
    "variable_chi2": 4.0, "flux_floor": 0.03,
    "persistence_hours": 12.0, "persistence_pixels": 4.0, "persistence_mag": 20.0,
    "shape_radius_px": 12, "shape_background_px": (14, 20),
    # Inside this many F158 semi-major axes (second moment) of a catalogued source: in its light. At 8-20"
    # from the detections 17-25% of positions pass; at 3 axes, or with any band's size, 30-90% do.
    "known_source_semimajor": 1.5,
    # A straight streak is a spike piece of a star farther away than its model reaches.
    "streak_snr": 8.0, "streak_spike_deg": 1.5, "streak_along_deg": 5.0, "model_radius_px": 1560,
    "distant_star_px": 9000, "distant_star_mag": 9.5,
    "seed": 20261212,
}


# ---------------------------------------------------------------- association with catalogued sources

def parent_source(ra, dec, master, *, stars=None, radius_arcsec=15.0, settings=SETTINGS):
    """For each position, the catalogued F158 source whose light covers it: (index or -1, sep, sep/semimajor).

    Only F158 sizes are used: entries found in another band alone often have sizes of many arcsec in
    stellar halos. Catalogue entries within 1.5" of `stars` (ra, dec of the modelled stars) are skipped. The
    master has no position angle, so the semi-major axis is used in every direction. Without a covering
    source the separation is that of the nearest entry.
    """
    from scipy.spatial import cKDTree
    from .catalogs import chord, unit_vectors

    size = np.array(master["F158_semimajor"], float)
    tree = cKDTree(unit_vectors(master["ra"], master["dec"]))
    if stars is not None and len(stars[0]):
        for hit in tree.query_ball_point(unit_vectors(*stars), chord(1.5)):
            size[hit] = np.nan
    out = []
    for r, d in zip(np.atleast_1d(ra), np.atleast_1d(dec)):
        near = np.array(tree.query_ball_point(unit_vectors([r], [d])[0], chord(radius_arcsec)), int)
        if not len(near):
            out.append((-1, np.nan, np.nan))
            continue
        e, n = l2vet._tangent(np.asarray(master["ra"])[near], np.asarray(master["dec"])[near], r, d)
        sep = np.hypot(e, n)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = sep / size[near]
        inside = np.flatnonzero(q <= settings["known_source_semimajor"])
        k = inside[np.argmin(q[inside])] if len(inside) else int(np.argmin(sep))
        out.append((int(near[k]) if len(inside) else -1, float(sep[k]), float(q[k])))
    return out


# ---------------------------------------------------------------- shape on the subtracted cut-out

def measure_shape(image, err, x, y, settings=SETTINGS):
    """Flux, half-light radius and adaptive-Gaussian-weighted second moments about the centroid (pixels)."""
    R = settings["shape_radius_px"]
    b0, b1 = settings["shape_background_px"]
    nan = {k: np.nan for k in ("flux_l3", "snr_l3", "r50_px", "fwhm_px", "ellipticity", "pa_deg", "asymmetry",
                               "dx_px", "dy_px")}
    xi, yi = int(round(x)), int(round(y))
    y0, x0 = yi - b1 - 1, xi - b1 - 1
    if y0 < 0 or x0 < 0 or yi + b1 + 2 > image.shape[0] or xi + b1 + 2 > image.shape[1]:
        return nan
    im = np.asarray(image[y0:yi + b1 + 2, x0:xi + b1 + 2], float)
    er = np.asarray(err[y0:yi + b1 + 2, x0:xi + b1 + 2], float)
    yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]
    cx, cy = x - x0, y - y0
    r = np.hypot(xx - cx, yy - cy)
    ring = im[(r >= b0) & (r < b1) & np.isfinite(im)]
    if len(ring) < 50 or not np.isfinite(im[r < R]).all():
        return nan
    im = im - np.median(ring)
    cov = np.diag([4.0, 4.0])
    px, py = cx, cy
    for _ in range(30):
        inv = np.linalg.inv(cov)
        dx, dy = xx - px, yy - py
        w = np.exp(-0.5 * (inv[0, 0] * dx * dx + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy)) * (r < R)
        f = np.where(r < R, w * im, 0.0)  # pixels beyond the aperture may be NaN; 0 * NaN is NaN
        s = f.sum()
        if s <= 0:
            return nan
        mx, my = (f * xx).sum() / s, (f * yy).sum() / s
        if np.hypot(mx - cx, my - cy) > 4:
            return nan
        m = np.array([[(f * dx * dx).sum(), (f * dx * dy).sum()], [(f * dx * dy).sum(), (f * dy * dy).sum()]]) / s
        new = 2 * m  # a Gaussian weighted by itself has half its covariance
        if not np.isfinite(new).all() or np.linalg.eigvalsh(new)[0] <= 0.1 or np.linalg.eigvalsh(new)[1] > 60:
            return nan
        done = np.abs(new - cov).max() < 1e-3 and np.hypot(mx - px, my - py) < 1e-3
        px, py, cov = mx, my, 0.5 * (new + cov)
        if done:
            break
    val, vec = np.linalg.eigh(cov)
    rr = np.hypot(xx - px, yy - py)
    inside = (rr < R - 2) & np.isfinite(im) & np.isfinite(er)  # the centroid may sit up to 4 px from r = 0
    order = np.argsort(rr[inside])
    curve = np.cumsum(im[inside][order])
    total = float(im[inside].sum())
    r50 = float(rr[inside][order][np.argmax(curve >= total / 2)]) if total > 0 else np.nan
    noise = float(np.sqrt((er[inside] ** 2).sum()))
    # Rotational asymmetry about the centroid, bright pixels only.
    from scipy.ndimage import map_coordinates
    rot = map_coordinates(im, [2 * py - yy, 2 * px - xx], order=1, mode="nearest")
    core = rr < 5
    asym = float(np.abs(im - rot)[core].sum() / (2 * np.abs(im[core]).sum()))
    return {"flux_l3": total, "snr_l3": total / noise if noise > 0 else np.nan, "r50_px": r50,
            "fwhm_px": float(2.3548 * np.linalg.det(cov) ** 0.25), "ellipticity": float(1 - np.sqrt(val[0] / val[1])),
            "pa_deg": float(np.degrees(np.arctan2(vec[1, 1], vec[0, 1])) % 180), "asymmetry": asym,
            "dx_px": float(px - cx), "dy_px": float(py - cy)}


def cutout_path(work, mosaic, star_id):
    return Path(work) / "cutouts" / f"{mosaic.replace('_coadd.asdf', '')}_{star_id.replace(':', '-')}_spikesub.asdf"


def _shape_worker(args):
    import asdf
    path, rows = args
    with asdf.open(path, lazy_load=True, memmap=False) as af:
        b = af["provenance"]["pixel_bounds"]
        image, err, flags = (np.asarray(af[k]) for k in ("residual", "err", "flags"))
    out = []
    for key, x, y in rows:
        m = measure_shape(np.where(flags & 1, np.nan, image), err, x - b["x0"], y - b["y0"])
        out.append({"key": key, **m})
    return out


# ---------------------------------------------------------------- targets

def build_targets(work, master, light_targets, rng, settings=SETTINGS):
    """Detections to vet (`test`) with their mirrors, and the reference sets.

    Keys follow the confirmed-light run (`test:<row of residual_detections>`), so its mirrors and control
    positions are reused. `locus` adds catalogued new-zone and blank-sky sources for the colour locus.
    """
    det = S._table_read(Path(work) / "residual_detections.parquet")
    im, _ = S._match_sky(det["ra"], det["dec"], master["ra"], master["dec"], S.SPIKES["match_radius_arcsec"])
    owned = np.asarray(det["owned"], bool)
    test = np.flatnonzero((det["zone"] == "new") & owned & (im < 0))
    keep = [dict(zip(light_targets, v)) for v in zip(*light_targets.values())]
    out = [{"key": t["key"], "set": t["set"], "ra": float(t["ra"]), "dec": float(t["dec"])} for t in keep]
    have = {t["key"] for t in out}
    missing = [k for k in test if f"test:{k}" not in have]
    if missing or len(test) != sum(t["set"] == "test" for t in out):
        raise ValueError(f"the confirmed-light targets do not belong to these detections ({len(missing)} missing)")
    zone_new = np.flatnonzero((det["zone"] == "new") & owned & (im >= 0) & (np.asarray(det["dtheta_spike"]) >=
                                                                           settings["on_spike_deg"]))
    blank = np.flatnonzero((det["zone"] == "blank") & owned & (im >= 0))
    blank = rng.choice(blank, min(settings["n_locus_blank"], len(blank)), replace=False)
    for kind, idx in (("locus_new", zone_new), ("locus_blank", blank)):
        out += [{"key": f"{kind}:{k}", "set": kind, "ra": float(det["ra"][k]), "dec": float(det["dec"][k])} for k in idx]
    return det, test, im, out


# ---------------------------------------------------------------- photometry

def _forced_worker(args):
    cal, targets, settings = args
    return [dict(r, exposure=Path(cal).name.replace("_cal.asdf", "")) for r in l2vet.forced_photometry_cal(
        cal, targets, radius_arcsec=settings["aperture_arcsec"], annulus_arcsec=settings["annulus_arcsec"])]


def usable(row):
    return (row.get("status") == "ok" and not row.get("dq_unusable", 0)
            and np.isfinite(row.get("flux_err_njy", np.nan)) and row["flux_err_njy"] > 0)


def combine(rows, settings=SETTINGS):
    """Weighted mean per (target, band), chi2 with a relative flux floor, and the S/N left after the
    exposure that contributes most is dropped (a source in one exposure only fails that)."""
    groups = {}
    for r in rows:
        if usable(r):
            groups.setdefault((r["lead"], r["band"]), []).append(r)
    out = {}
    for key, v in groups.items():
        f = np.array([r["flux_njy"] for r in v], float)
        e = np.array([r["flux_err_njy"] for r in v], float)
        w = 1 / e ** 2
        mean, err = float((w * f).sum() / w.sum()), float(1 / np.sqrt(w.sum()))
        tot = np.hypot(e, settings["flux_floor"] * abs(mean))
        chi2 = float((((f - mean) / tot) ** 2).sum() / max(len(f) - 1, 1))
        rest = np.nan
        if len(f) > 1:
            k = int(np.argmax(w * f))
            ww, ff = np.delete(w, k), np.delete(f, k)
            rest = float((ww * ff).sum() / np.sqrt(ww.sum()))
        out[key] = {"flux": mean, "err": err, "snr": mean / err, "n": len(f), "chi2r": chi2, "snr_without_top": rest,
                    "dq_or": int(np.bitwise_or.reduce([int(r["dq_or"]) for r in v]))}
    return out


def band_flux(combined, key, band, on_spike, settings=SETTINGS):
    """(flux, err, n, how) of one target. On a spike: target minus mirror, when the mirror was measured."""
    c = combined.get((key, band))
    if c is None:
        return np.nan, np.nan, 0, "none"
    m = combined.get((key + "~m", band)) if on_spike else None
    if m is None:
        return c["flux"], c["err"], c["n"], "plain" if not on_spike else "plain (no mirror)"
    return c["flux"] - m["flux"], float(np.hypot(c["err"], m["err"])), c["n"], "mirror"


def confirmation(snrs, settings=SETTINGS):
    """(Stouffer S/N, largest S/N, confirmed) of the bands other than F158 (the detection band); (None,
    None, False) when none was measured."""
    v = [s for b, s in snrs.items() if b != "F158" and np.isfinite(s)]
    if not v:
        return None, None, False
    total, top = float(np.sum(v) / np.sqrt(len(v))), float(np.max(v))
    return total, top, bool(total >= settings["confirm_snr"] or top >= settings["confirm_single_snr"])


# ---------------------------------------------------------------- colours against the locus

def colour(fa, ea, fb, eb):
    """AB colour a-b with its error; a 2-sigma limit (kind 'lower' if a is undetected, 'upper' if b is)."""
    if not all(np.isfinite([fa, ea, fb, eb])):
        return np.nan, np.nan, "none"
    da, db = fa >= 3 * ea, fb >= 3 * eb
    if da and db:
        return float(-2.5 * np.log10(fa / fb)), float(1.0857 * np.hypot(ea / fa, eb / fb)), "measured"
    if db:
        return float(-2.5 * np.log10((max(fa, 0) + 2 * ea) / fb)), float(1.0857 * eb / fb), "lower"
    if da:
        return float(-2.5 * np.log10(fa / (max(fb, 0) + 2 * eb))), float(1.0857 * ea / fa), "upper"
    return np.nan, np.nan, "none"


def locus_offset(value, err, kind, mag, locus_mag, locus_value, settings=SETTINGS):
    """How far a colour lies outside the reference colours at matched F158 magnitude.

    Returns (sigma, fraction of the reference at least as extreme). The spread is the reference's own
    asymmetric 16-84% range, with the target's error added in quadrature. A limit counts only when it
    already lies beyond the median on its own side.
    """
    if kind == "none" or not np.isfinite(mag):
        return np.nan, np.nan
    ok = np.isfinite(locus_mag) & np.isfinite(locus_value)
    lm, lv = np.asarray(locus_mag)[ok], np.asarray(locus_value)[ok]
    if len(lv) < settings["min_locus"]:
        return np.nan, np.nan
    near = np.argsort(np.abs(lm - mag))[:settings["locus_neighbours"]]
    v = lv[near]
    lo, med, hi = np.percentile(v, [16, 50, 84])
    d = value - med
    if (kind == "lower" and d < 0) or (kind == "upper" and d > 0):
        return 0.0, 1.0
    spread = (hi - med) if d > 0 else (med - lo)
    sig = d / np.hypot(max(spread, settings["colour_err_floor"]), err)
    frac = float(np.mean(v >= value) if d > 0 else np.mean(v <= value))
    return float(sig), frac


# ---------------------------------------------------------------- persistence

def persistence(raw_dir, rows, exposures, settings=SETTINGS):
    """Per (target, exposure): the brightest earlier source (AB) on the same detector pixels, if it is
    bright enough to leave persistence. Same rule as dropouts.persistence_check, for many targets."""
    import pyarrow.parquet as pq
    from scipy.spatial import cKDTree

    by_name = {e.name: e for e in exposures}
    by_det = {}
    for e in exposures:
        by_det.setdefault(e.detector, []).append(e)
    want = {}
    for r in rows:
        if usable(r):
            want.setdefault(r["exposure"], []).append((r["lead"], r["x"], r["y"]))
    cache, hits = {}, {}

    def bright(e):
        if e.name not in cache:
            c = pq.read_table(e.path, columns=["x_psf", "y_psf", "psf_flux"]).to_pydict()
            x, y, f = (np.asarray(c[k], float) for k in ("x_psf", "y_psf", "psf_flux"))
            mag = AB_NJY - 2.5 * np.log10(np.clip(np.where(np.isfinite(f), f, 1e-3), 1e-3, None))
            ok = (mag < settings["persistence_mag"]) & np.isfinite(x) & np.isfinite(y)
            cache[e.name] = (cKDTree(np.c_[x[ok], y[ok]]) if ok.any() else None, mag[ok])
        return cache[e.name]

    for name, targets in want.items():
        me = by_name[name]
        for e in by_det[me.detector]:
            if not 0 < (me.mjd - e.mjd) * 24 <= settings["persistence_hours"]:
                continue
            tree, mag = bright(e)
            if tree is None:
                continue
            for (lead, _, _), idx in zip(targets, tree.query_ball_point([(x, y) for _, x, y in targets],
                                                                       settings["persistence_pixels"])):
                if idx:
                    m = float(mag[idx].min())
                    hits[(lead, name)] = min(m, hits.get((lead, name), 99.0))
    return hits


# ---------------------------------------------------------------- verdicts

def verdict(t, settings=SETTINGS):
    """One class per detection, from the first rule that applies.

    Whether it lies in the light of a catalogued source is recorded separately (`parent_id`).
    """
    if t.get("n_f158") and np.isfinite(t.get("f158_snr_without_top", np.nan)) and t["f158_snr"] >= 5 \
            and t["f158_snr_without_top"] < 2:
        return "artefact: one exposure only"
    if t.get("persistence_fraction", 0) >= 0.5 and not t.get("confirmed"):
        return "artefact: persistence"
    if t.get("confirm_stat") is None:
        return "not testable (F158 only)"
    if t["confirmed"]:
        return "confirmed"
    return "not confirmed in other bands"


MARKER = "measured.json"


def cache_stamp(raw, work, master, external, settings=SETTINGS):
    """What the stored measurements depend on: the detections, the targets, the master and external catalogues
    (the latter by name, size and time) and the settings."""
    work = Path(work)
    cal = "\n".join(sorted(p.name for p in Path(raw).glob("*_cal.asdf")))  # new exposures mean new photometry
    listing = [f"{p.name} {p.stat().st_size} {p.stat().st_mtime_ns}" for p in sorted(Path(external).glob("*.parquet"))]
    return {"settings": json.loads(json.dumps(S._jsonable(settings))), "exposures": hashlib.sha256(cal.encode()).hexdigest(),
            "master": S.sha256(master), "external": hashlib.sha256("\n".join(listing).encode()).hexdigest(),
            **{n: S.sha256(work / f"{n}.parquet") for n in ("residual_detections", "confirmed_light_targets")}}


def is_measured(out, raw, work, master, external, settings=SETTINGS):
    """True when `out` holds a finished measurement of these detections with these settings."""
    out = Path(out)
    files = [out / n for n in ("forced.parquet", "shapes.parquet", "targets.json", MARKER)]
    return all(f.exists() for f in files) and json.loads(files[-1].read_text()) == cache_stamp(raw, work, master, external, settings)


def measure(raw, master_path, external, work, out, *, workers=6, log=print, settings=SETTINGS):
    """All measurements; writes `forced.parquet`, `shapes.parquet` and `targets.json` in `out`."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).unlink(missing_ok=True)  # written again only when every output is complete
    work = Path(work)
    master = S.load_master(master_path)
    rng = np.random.default_rng(settings["seed"])
    det, test, im, targets = build_targets(work, master, S._table_read(work / "confirmed_light_targets.parquet"), rng, settings)
    log(f"targets: {len(test)} to vet, {len(targets)} positions in all")

    want = {}
    for t in targets:
        if t["set"] in ("test", "locus_new"):
            k = int(t["key"].split(":")[1])
            want.setdefault((str(det["mosaic"][k]), str(det["star_id"][k])), []).append(
                (t["key"], float(det["x"][k]), float(det["y"][k])))
    shape_jobs = [(cutout_path(work, *k), v) for k, v in want.items()]
    absent = [str(p) for p, _ in shape_jobs if not p.exists()]
    if absent:  # checked first: the photometry takes minutes
        raise FileNotFoundError(f"{len(absent)} cut-outs missing, first {absent[0]}")

    exposures = l2vet.read_exposures(raw)
    ra, dec = np.array([t["ra"] for t in targets]), np.array([t["dec"] for t in targets])
    jobs, coverage = [], {}
    from matplotlib.path import Path as MPath
    for e in exposures:
        # One tangent plane per exposure; the margin is applied by shrinking towards the centre.
        c = e.polygon.mean(axis=0)
        px, py = l2vet._tangent(e.polygon[:, 0], e.polygon[:, 1], *c)
        x, y = l2vet._tangent(ra, dec, *c)
        inside = MPath(np.c_[px, py]).contains_points(np.c_[x, y], radius=0.0)
        local = (Path(raw) / f"{e.name}_cal.asdf").exists()
        for k in np.flatnonzero(inside):
            if targets[k]["set"] == "test":
                coverage.setdefault(targets[k]["key"], {}).setdefault(e.filter_name, []).append((e.name, local))
        if local and inside.any():
            jobs.append((str(Path(raw) / f"{e.name}_cal.asdf"), [targets[k] for k in np.flatnonzero(inside)], settings))
    log(f"forced photometry on {len(jobs)} exposures")
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_forced_worker, j) for j in jobs]
        for n, f in enumerate(as_completed(futures)):
            rows += [dict(r, band=r["exposure"][-4:].upper()) for r in f.result()]
            if (n + 1) % 50 == 0:
                log(f"  {n + 1}/{len(jobs)} exposures")
    S._table_write(rows, out / "forced.parquet")
    shapes = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_shape_worker, shape_jobs):
            shapes += r
    S._table_write(shapes, out / "shapes.parquet")
    (out / "targets.json").write_text(json.dumps(S._jsonable({"settings": settings, "targets": targets,
                                                              "coverage": coverage})))
    (out / MARKER).write_text(json.dumps(cache_stamp(raw, work, master_path, external, settings)))
    log(f"shapes: {len(shapes)}; forced rows: {len(rows)}")


# ---------------------------------------------------------------- exposure catalogues (cover every band)

def catalogue_detections(positions, coverage, exposures, *, radius_arcsec=0.25):
    """How often each position has an entry in the L2 exposure catalogues, per band.

    These catalogues exist for all exposures, so they test the bands whose images are not on disk, but
    only for sources a single unsubtracted exposure detects. Returns {key: {band: (n found, n covering)}}
    and, for shifted positions, use the same call with other coordinates to measure the chance rate.
    """
    import pyarrow.parquet as pq
    from scipy.spatial import cKDTree

    paths = {e.name: e.path for e in exposures}
    by_exp = {}
    for key, bands in coverage.items():
        for band, names in bands.items():
            for name, _ in names:
                by_exp.setdefault(name, []).append((key, band))
    out = {}
    for name, want in by_exp.items():
        t = pq.read_table(paths[name], columns=["ra", "dec"]).to_pydict()
        ra, dec = np.asarray(t["ra"], float), np.asarray(t["dec"], float)
        ok = np.isfinite(ra) & np.isfinite(dec)
        if not ok.any():
            continue
        r0, d0 = float(np.median(ra[ok])), float(np.median(dec[ok]))
        tree = cKDTree(np.c_[l2vet._tangent(ra[ok], dec[ok], r0, d0)])
        p = np.array([positions[k] for k, _ in want], float)
        d, _ = tree.query(np.c_[l2vet._tangent(p[:, 0], p[:, 1], r0, d0)], distance_upper_bound=radius_arcsec)
        for (key, band), hit in zip(want, np.isfinite(d)):
            n, m = out.setdefault(key, {}).get(band, (0, 0))
            out[key][band] = (n + int(hit), m + 1)
    return out


# ---------------------------------------------------------------- external catalogues

def external_matches(ra, dec, external_dir, *, radius_arcsec=1.0):
    """Nearest entry of every cached field catalogue within `radius_arcsec` (2" for TNS and NED)."""
    import csv
    import pyarrow.parquet as pq
    from .external import propagate_gaia

    external_dir = Path(external_dir)
    out = [dict() for _ in range(len(ra))]

    def add(name, cra, cdec, label, radius):
        if np.asarray(cra).dtype.kind in "OUS" and any(" " in str(v) or ":" in str(v) for v in cra[:5]):
            from astropy.coordinates import SkyCoord
            c = SkyCoord([str(v) for v in cra], [str(v) for v in cdec], unit=("hourangle", "deg"))
            cra, cdec = c.ra.deg, c.dec.deg
        cra, cdec = np.asarray(cra, float), np.asarray(cdec, float)
        ok = np.isfinite(cra) & np.isfinite(cdec)
        if not ok.any():
            return
        index = np.flatnonzero(ok)
        m, sep = S._match_sky(ra, dec, cra[ok], cdec[ok], radius)
        for k in np.flatnonzero(np.asarray(m) >= 0):
            out[k][name] = {"label": label(index[m[k]]), "sep_arcsec": round(float(sep[k]), 3)}

    def table(path):
        t = pq.read_table(path)
        return {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}

    for path in sorted(external_dir.glob("*.parquet")):
        t = table(path)
        rc = next((c for c in ("ra", "RAJ2000", "_RAJ2000", "RA_ICRS") if c in t), None)
        dc = next((c for c in ("dec", "DEJ2000", "_DEJ2000", "DE_ICRS") if c in t), None)
        if rc is None or dc is None:
            raise ValueError(f"no coordinates in {path.name}: {list(t)[:8]}")
        cra, cdec = (propagate_gaia(t) if path.stem == "gaia_dr3" else (t[rc], t[dc]))
        names = [c for c in ("main_id", "object_name", "ls_id", "source_id") if c in t]
        extra = [c for c in ("otype", "phys_type", "type", "redshift", "rvz_redshift", "mag_r", "mag_z",
                             "phot_g_mean_mag") if c in t]
        add(path.stem, cra, cdec, lambda i, t=t, n=names, x=extra: " ".join(str(t[c][i]) for c in n + x) or f"row {i}",
            2.0 if path.stem == "ned" else radius_arcsec)
    for path in sorted((external_dir / "tns").glob("*.csv")):
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        if rows:
            from astropy.coordinates import SkyCoord
            c = SkyCoord([r["RA"] for r in rows], [r["DEC"] for r in rows], unit=("hourangle", "deg"))
            add("tns", c.ra.deg, c.dec.deg, lambda i, rows=rows: rows[i]["Name"], 2.0)
    return out


# ---------------------------------------------------------------- analysis

def percentile_rank(value, mag, ref_mag, ref_value, n=200):
    """Fraction of the `n` reference sources nearest in magnitude with a smaller value."""
    ok = np.isfinite(ref_mag) & np.isfinite(ref_value)
    if not (np.isfinite(value) and np.isfinite(mag)) or ok.sum() < 25:
        return np.nan
    m, v = np.asarray(ref_mag)[ok], np.asarray(ref_value)[ok]
    return float(np.mean(v[np.argsort(np.abs(m - mag))[:n]] < value))


def drift(rows, *, min_snr=8.0, sigma_arcsec=0.03):
    """Linear motion of the per-exposure centroids (any band): (arcsec over the span, sigma, exposures)."""
    use = [r for r in rows if usable(r) and r["flux_njy"] / r["flux_err_njy"] >= min_snr
           and np.isfinite(r["centroid_d_east_arcsec"]) and np.isfinite(r.get("mjd", np.nan))]
    if len(use) < 4:
        return np.nan, np.nan, len(use)
    d, s = l2vet.motion_fit([r["mjd"] for r in use], [r["centroid_d_east_arcsec"] for r in use],
                            [r["centroid_d_north_arcsec"] for r in use], sigma_arcsec)
    return float(d), float(s), len(use)


def analyse(raw, master_path, external, work, out, *, log=print, settings=SETTINGS):
    """Join the measurements into one row per detection; writes vetting.json and vetting.csv in `out`."""
    import csv

    out, work = Path(out), Path(work)
    saved = json.loads((out / "targets.json").read_text())
    targets, coverage = saved["targets"], saved["coverage"]
    master = S.load_master(master_path, ["source_id", "ra", "dec", "detected_F158", "F158_kron_abmag",
                                         "F158_is_extended", "F158_semimajor"])
    stars, _ = S.build_targets(master, external)
    det = S._table_read(work / "residual_detections.parquet")
    light = S._table_read(work / "confirmed_light_targets.parquet")
    exposures = l2vet.read_exposures(raw)
    mjd = {e.name: e.mjd for e in exposures}
    f = S._table_read(out / "forced.parquet")
    names = list(f)
    rows = [dict(zip(names, v)) for v in zip(*f.values())]
    for r in rows:
        r["mjd"] = mjd[r["exposure"]]
    combined = combine(rows, settings)
    by_key = {}
    for r in rows:
        by_key.setdefault(r["lead"], []).append(r)
    shapes = S._table_read(out / "shapes.parquet")
    shape = {k: {c: shapes[c][i] for c in shapes if c != "key"} for i, k in enumerate(shapes["key"])}

    def photometry(key, on):
        p = {b: band_flux(combined, key, b, on, settings) for b in BANDS}
        fx = p["F158"]
        mag = AB_NJY - 2.5 * np.log10(fx[0]) if fx[0] > 0 and fx[0] >= 3 * fx[1] else np.nan
        return p, float(mag)

    # ---- the reference sample: catalogued sources measured the same way, off spikes
    ref = {"mag": [], "chi2": [], "fwhm": [], "r50": [], "ellip": [], "asym": [], "key": [], "confirm": []}
    ref_col = {c: ([], []) for c in COLOURS}
    for t in targets:
        if t["set"] not in ("locus_new", "locus_blank"):
            continue
        p, mag = photometry(t["key"], False)
        if not np.isfinite(mag):
            continue
        ref["mag"].append(mag)
        ref["key"].append(t["key"])
        ref["chi2"].append(combined[(t["key"], "F158")]["chi2r"])
        sh = shape.get(t["key"], {})
        for a, b in (("fwhm", "fwhm_px"), ("r50", "r50_px"), ("ellip", "ellipticity"), ("asym", "asymmetry")):
            ref[a].append(sh.get(b, np.nan))
        ref["confirm"].append(confirmation({b: p[b][0] / p[b][1] if p[b][2] else np.nan for b in BANDS}, settings))
        for c in COLOURS:
            v, e, kind = colour(*p[c[0]][:2], *p[c[1]][:2])
            # Undetected in the bluer band: kept as a limit at its value, so red sources stay in the locus.
            if kind == "measured" or (kind == "lower" and c[0] != "F158") or (kind == "upper" and c[0] == "F158"):
                ref_col[c][0].append(mag)
                ref_col[c][1].append(v)
    ref = {k: np.asarray(v, float) if k not in ("key", "confirm") else v for k, v in ref.items()}
    log(f"reference: {len(ref['mag'])} sources; colours " + ", ".join(f"{a}-{b} {len(v[0])}" for (a, b), v in ref_col.items()))

    test = [t for t in targets if t["set"] == "test"]
    pers = persistence(raw, [r for t in test for r in by_key.get(t["key"], [])], exposures, settings)
    position = {t["key"]: (t["ra"], t["dec"]) for t in test}
    cat = catalogue_detections(position, coverage, exposures)
    shift = {k: (r + 1.5 / 3600 / np.cos(np.radians(d)), d + 1.5 / 3600) for k, (r, d) in position.items()}
    chance = catalogue_detections(shift, coverage, exposures)
    ra, dec = np.array([t["ra"] for t in test]), np.array([t["dec"] for t in test])
    parents = parent_source(ra, dec, master, stars=([q["ra"] for q in stars], [q["dec"] for q in stars]),
                            settings=settings)
    ext = external_matches(ra, dec, external)

    result = []
    for t, (pi, psep, pq_), x in zip(test, parents, ext):
        k = int(t["key"].split(":")[1])
        r_px, dth = float(det["r_px"][k]), float(det["dtheta_spike"][k])
        on = dth < settings["on_spike_deg"]
        p, mag = photometry(t["key"], on)
        snr = {b: p[b][0] / p[b][1] if p[b][2] else np.nan for b in BANDS}
        c158 = combined.get((t["key"], "F158"), {})
        sh = shape.get(t["key"], {})
        rr = by_key.get(t["key"], [])
        good158 = [r for r in rr if r["band"] == "F158" and usable(r)]
        ph = [pers[(t["key"], r["exposure"])] for r in good158 if (t["key"], r["exposure"]) in pers]
        mirror_bright = {b: (combined.get((t["key"] + "~m", b)) or {}).get("snr", np.nan) for b in BANDS}
        row = {"key": t["key"], "mosaic": str(det["mosaic"][k]), "x": float(det["x"][k]), "y": float(det["y"][k]),
               "ra": t["ra"], "dec": t["dec"], "star_id": str(det["star_id"][k]), "star_mag": float(det["star_mag"][k]),
               "r_px": r_px, "dtheta_spike": dth, "on_spike": on, "area_px": float(det["area"][k]),
               "edge_px": float(det["edge_px"][k]), "cut_by_mask_edge": bool(det["touches_edge"][k]),
               "peak_snr": float(det["peak_snr"][k]), "model_dominated": bool(det["model_dominated"][k]),
               "f158_mag_seg": float(S.data_flux_to_mag(det["flux"][k])),
               "f158_mag_aper": mag, "n_f158": c158.get("n", 0), "f158_snr": c158.get("snr", np.nan),
               "f158_snr_without_top": c158.get("snr_without_top", np.nan), "f158_chi2r": c158.get("chi2r", np.nan),
               "persistence_fraction": len(ph) / len(good158) if good158 else 0.0,
               "persistence_mag": min(ph) if ph else None,
               "parent_id": str(master["source_id"][pi]) if pi >= 0 else None, "parent_sep_arcsec": psep,
               "parent_sep_over_semimajor": pq_,
               "parent_mag": float(master["F158_kron_abmag"][pi]) if pi >= 0 else None,
               "external": x, **{k2: float(v) for k2, v in sh.items()}}
        for b in BANDS:
            row[f"{b}_flux_njy"], row[f"{b}_err_njy"], row[f"{b}_n"], row[f"{b}_how"] = p[b]
            row[f"{b}_snr"] = snr[b]
            row[f"{b}_mirror_snr"] = mirror_bright[b]
            row[f"{b}_catalogued"], row[f"{b}_covering"] = cat.get(t["key"], {}).get(b, (0, 0))
            row[f"{b}_chance"] = chance.get(t["key"], {}).get(b, (0, 0))[0]
        row["confirm_stat"], row["confirm_top"], row["confirmed"] = confirmation(snr, settings)
        for c in COLOURS:
            v, e, kind = colour(*p[c[0]][:2], *p[c[1]][:2])
            s, frac = locus_offset(v, e, kind, mag, np.array(ref_col[c][0]), np.array(ref_col[c][1]), settings)
            n = f"{c[0]}_{c[1]}"
            row.update({n: v, n + "_err": e, n + "_kind": kind, n + "_sigma": s, n + "_frac": frac})
        row["chi2_rank"] = percentile_rank(row["f158_chi2r"], mag, ref["mag"], ref["chi2"]) if not on else np.nan
        for a, b in (("fwhm", "fwhm_px"), ("r50", "r50_px"), ("ellip", "ellipticity"), ("asym", "asymmetry")):
            row[a + "_rank"] = percentile_rank(row.get(b, np.nan), mag, ref["mag"], ref[a])
        row["drift_arcsec"], row["drift_sigma"], row["drift_n"] = drift(rr)
        row["verdict"] = verdict(row, settings)
        result.append(row)
    # Chance and efficiency of the confirmation: empty positions at the same radii, and matched real sources.
    rates = {}
    angle = dict(zip(light["key"], light["dtheta_spike"]))
    for kind in ("random", "real", "blank"):
        for on in (False, True):
            c = []
            for t in targets:
                if t["set"] == kind and (float(angle[t["key"]]) < settings["on_spike_deg"]) == on:
                    p = {b: band_flux(combined, t["key"], b, on, settings) for b in BANDS}
                    r = confirmation({b: p[b][0] / p[b][1] if p[b][2] else np.nan for b in BANDS}, settings)
                    if r[0] is not None:
                        c.append(r[2])
            rates[f"{kind}_{'on' if on else 'off'}_spike"] = {"n": len(c), "confirmed": int(np.sum(c))}
    log(f"confirmation rates: {rates}")
    (out / "vetting.json").write_text(json.dumps(S._jsonable({"settings": settings, "n_reference": len(ref["mag"]),
                                                              "confirmation_rates": rates,
                                                              "rows": result}), indent=0))
    flat = [{**{a: b for a, b in r.items() if a != "external"},
             "external": "; ".join(f"{n}: {v['label']} ({v['sep_arcsec']}\")" for n, v in r["external"].items())}
            for r in result]
    with (out / "vetting.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    return result, ref, ref_col


# ---------------------------------------------------------------- shortlist and figures

def odd_flags(r, settings=SETTINGS):
    """Reasons to look at a detection (not verdicts): each is checked by eye afterwards."""
    out = []
    for a, b in COLOURS:
        s = r.get(f"{a}_{b}_sigma", np.nan)
        if r.get("confirmed") and np.isfinite(s) and abs(s) >= settings["outlier_sigma"]:
            out.append(f"{a}-{b} {'red' if s > 0 else 'blue'} {abs(s):.1f} sigma")
    if r.get("confirmed") and r.get("F062_n", 0) and r["F062_snr"] < 2 and r.get("F062_F158_frac", 1) <= 0.05:
        out.append("F062 dropout")
    if not r["on_spike"] and r["f158_chi2r"] >= settings["variable_chi2"] and r.get("chi2_rank", 0) >= 0.99:
        out.append(f"F158 varies between exposures, chi2 {r['f158_chi2r']:.0f}")
    if np.isfinite(r["drift_sigma"]) and r["drift_sigma"] >= 5:
        out.append(f"centroid drifts {r['drift_arcsec']:.2f}\"")
    if r["verdict"] == "not confirmed in other bands" and r["f158_snr"] >= 5:
        out.append("F158 only")
    if r["f158_mag_seg"] < 23 and r["parent_id"] is None and not r["external"]:
        out.append("bright, no counterpart")
    return out


def thumbnails(work, rows, path, *, half_px=40, columns=20, label=None, size=0.95, marks=False):
    """Star-subtracted F158 thumbnails (4.4 arcsec wide, asinh stretch in units of the local scatter)."""
    import asdf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_rows = int(np.ceil(len(rows) / columns))
    fig, axes = plt.subplots(n_rows, columns, figsize=(columns * size, n_rows * (size + 0.13)), squeeze=False)
    cache = {}
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, r in zip(axes.flat, rows):
        p = cutout_path(work, r["mosaic"], r["star_id"])
        if p not in cache:
            with asdf.open(p, lazy_load=True, memmap=False) as af:
                cache[p] = (np.asarray(af["residual"]), af["provenance"]["pixel_bounds"])
        im, b = cache[p]
        x, y = int(round(r["x"] - b["x0"])), int(round(r["y"] - b["y0"]))
        pad = np.pad(im.astype(float), half_px, constant_values=np.nan)[y:y + 2 * half_px + 1, x:x + 2 * half_px + 1]
        med = np.nanmedian(pad)
        sig = 1.4826 * np.nanmedian(np.abs(pad - med))
        ax.imshow(np.arcsinh((pad - med) / (2 * sig)), origin="lower", cmap="gray_r", vmin=-1, vmax=3.5)
        if marks:
            ax.plot([half_px - 12, half_px - 6], [half_px] * 2, "r-", lw=0.7)
            ax.plot([half_px] * 2, [half_px + 6, half_px + 12], "r-", lw=0.7)
        ax.set_title(label(r) if label else r["key"].split(":")[1], fontsize=4.5 if size < 1.2 else 6, pad=1)
    fig.subplots_adjust(0.003, 0.003, 0.997, 0.985, 0.03, 0.12)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _stamp_worker(args):
    """Resample one cal image onto north-up tangent grids around the targets it covers (nJy per arcsec2)."""
    import asdf
    from scipy.ndimage import map_coordinates

    cal, targets, half, step = args
    out = []
    with asdf.open(cal, lazy_load=True, memmap=False) as af:
        m = af["roman"]
        wcs = m["meta"]["wcs"]
        ph = m["meta"]["photometry"]
        scale = float(ph["conversion_megajanskys"]) * 1e15 / 206264.806 ** 2
        data = np.asarray(m["data"], float)
        bad = l2vet.unusable_dq_pixels(np.asarray(m["dq"])) != 0
        err = np.asarray(m["err"], float)
    data = np.where(bad, np.nan, data)
    g = np.arange(-half, half + step / 2, step)
    east, north = np.meshgrid(g[::-1], g)
    for key, ra, dec in targets:
        d = dec + north / 3600
        x, y = wcs.invert(ra + east / 3600 / np.cos(np.radians(dec)), d)
        s = map_coordinates(data, [np.ravel(y), np.ravel(x)], order=1, cval=np.nan).reshape(east.shape) * scale
        e = map_coordinates(err, [np.ravel(y), np.ravel(x)], order=0, cval=np.nan).reshape(east.shape) * scale
        out.append((key, Path(cal).name, s, float(np.nanmedian(e)) if np.isfinite(e).any() else np.nan))
    return out


def band_panels(raw, work, rows, coverage, path, *, half_arcsec=2.2, step=0.055, workers=6, per_page=10, notes=None):
    """One line per detection: F158 mosaic, star-subtracted F158, then the mean L2 image of each band."""
    import asdf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from concurrent.futures import ProcessPoolExecutor

    jobs = {}
    for r in rows:
        for names in coverage[r["key"]].values():
            for name, local in names:
                if local:
                    jobs.setdefault(name, []).append((r["key"], r["ra"], r["dec"]))
    stacks = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_stamp_worker, [(str(Path(raw) / f"{n}_cal.asdf"), t, half_arcsec, step) for n, t in jobs.items()]):
            for key, name, s, e in res:
                if np.isfinite(s).mean() > 0.5 and np.isfinite(e) and e > 0:
                    stacks.setdefault((key, name.replace("_cal.asdf", "")[-4:].upper()), []).append((s - np.nanmedian(s), e))
    half = int(round(half_arcsec / 0.055))
    paths = []
    for page in range(0, len(rows), per_page):
        chunk = rows[page:page + per_page]
        fig, axes = plt.subplots(len(chunk), 6, figsize=(9.6, 1.72 * len(chunk)), squeeze=False)
        for line, r in zip(axes, chunk):
            with asdf.open(cutout_path(work, r["mosaic"], r["star_id"]), lazy_load=True, memmap=False) as af:
                b = af["provenance"]["pixel_bounds"]
                x, y = int(round(r["x"] - b["x0"])), int(round(r["y"] - b["y0"]))
                images = [np.pad(np.asarray(af[k], float), half, constant_values=np.nan)[y:y + 2 * half + 1, x:x + 2 * half + 1]
                          for k in ("data", "residual")]
            for band in ("F062", "F146", "F158", "F213"):
                v = stacks.get((r["key"], band))
                if not v:
                    images.append(None)
                    continue
                w = np.array([1 / e ** 2 for _, e in v])[:, None, None]
                s = np.array([s for s, _ in v])
                ok = np.isfinite(s)
                images.append(np.where(ok.any(0), np.nansum(w * np.where(ok, s, 0), 0) / np.maximum((w * ok).sum(0), 1e-30), np.nan))
            for ax, im, name in zip(line, images, ("F158 L3 (sky grid)", "star-subtracted", "F062", "F146", "F158 L2", "F213")):
                ax.set_xticks([])
                ax.set_yticks([])
                if im is None:
                    ax.text(0.5, 0.5, "not on disk", ha="center", va="center", fontsize=6, transform=ax.transAxes)
                else:
                    med = np.nanmedian(im)
                    sig = 1.4826 * np.nanmedian(np.abs(im - med))
                    ax.imshow(np.arcsinh((im - med) / (2 * sig)), origin="lower", cmap="gray_r", vmin=-1, vmax=3.5)
                c = (im.shape[0] - 1) / 2 if im is not None else 0
                if im is not None:
                    ax.plot([c - 14, c - 7], [c, c], "r-", lw=0.8)
                    ax.plot([c, c], [c + 7, c + 14], "r-", lw=0.8)
                ax.set_title(name, fontsize=5, pad=1.5)
            line[0].set_ylabel(r["key"].split(":")[1], fontsize=6)
            line[2].set_xlabel((notes or {}).get(r["key"], ""), fontsize=5, loc="left")
        fig.subplots_adjust(0.03, 0.02, 0.995, 0.985, 0.03, 0.2)
        out = Path(str(path).replace(".png", f"-{page // per_page + 1}.png"))
        fig.savefig(out, dpi=130)
        plt.close(fig)
        paths.append(out)
    return paths


# ---------------------------------------------------------------- straight streaks (spike light of any star, trails)

def streak(image, err, x, y, *, half_px=36, gap_px=8, width_px=2, offset_px=(8, 14), step_deg=1.0):
    """The straight line through (x, y) with the most light on both sides of it.

    For every angle: median brightness along each arm (gap_px to half_px from the position, +-width_px
    wide) minus that of parallel strips on both sides. Returns the angle (deg, 0-180, image frame), the
    S/N of the weaker arm (pixel errors) and the mean brightness of both arms. Medians make single
    sources on an arm harmless; a galaxy's light falls off along the arm, so its weaker arm is faint.
    """
    from scipy.ndimage import map_coordinates

    s = np.arange(gap_px, half_px + 1.0)
    t = np.arange(-width_px, width_px + 1.0)
    side = np.r_[np.arange(-offset_px[1], -offset_px[0] + 1.0), np.arange(offset_px[0], offset_px[1] + 1.0)]
    im = np.asarray(image, float)
    best = (np.nan, 0.0, np.nan)

    def strip(c, sn, sign, across):
        S_, T_ = np.meshgrid(sign * s, across, indexing="ij")
        return map_coordinates(im, [y + S_ * sn + T_ * c, x + S_ * c - T_ * sn], order=1, cval=np.nan)

    yi, xi = int(round(y)), int(round(x))
    e = np.asarray(err, float)[max(yi - half_px, 0):yi + half_px + 1, max(xi - half_px, 0):xi + half_px + 1]
    sigma = float(np.nanmedian(e[np.isfinite(e) & (e > 0)])) if np.any(np.isfinite(e) & (e > 0)) else np.nan
    if not np.isfinite(sigma):
        return best
    noise = 1.2533 * sigma / np.sqrt(len(s) * len(t))  # standard error of a median
    for a in np.arange(0, 180, step_deg):
        c, sn = np.cos(np.radians(a)), np.sin(np.radians(a))
        arms = []
        for sign in (1, -1):
            on, off = strip(c, sn, sign, t), strip(c, sn, sign, side)
            if np.isfinite(on).mean() < 0.6 or np.isfinite(off).mean() < 0.6:
                arms = []
                break
            arms.append(np.nanmedian(on) - np.nanmedian(off))
        if arms and min(arms) / noise > best[1]:
            best = (float(a), float(min(arms) / noise), float(np.mean(arms)))
    return best


def _streak_worker(args):
    import asdf
    path, rows = args
    with asdf.open(path, lazy_load=True, memmap=False) as af:
        b = af["provenance"]["pixel_bounds"]
        image, err, flags = (np.asarray(af[k]) for k in ("residual", "err", "flags"))
    image = np.where(flags & 1, np.nan, image)
    return [(key, *streak(image, err, x - b["x0"], y - b["y0"])) for key, x, y in rows]


# ---------------------------------------------------------------- spike light of stars outside their model

def on_distant_spike(dtheta, streak_angle, direction, streak_snr, settings=SETTINGS):
    """Is this straight streak a piece of a star's spike? `direction` is the angle (image frame) from the
    star to the position, `dtheta` its distance from the star's nearest spike direction (degrees)."""
    if not all(np.isfinite([dtheta, streak_angle, direction, streak_snr])):
        return False
    along = abs((direction - streak_angle + 90) % 180 - 90)
    return bool(dtheta < settings["streak_spike_deg"] and along < settings["streak_along_deg"]
                and streak_snr >= settings["streak_snr"])


def add_streaks(rows, raw, master_path, external, work, *, workers=6, settings=SETTINGS):
    """Add `streak_*` and `distant_star` (the brightest star beyond its model radius whose spike explains it)."""
    from concurrent.futures import ProcessPoolExecutor

    work = Path(work)
    jobs = {}
    for r in rows:
        jobs.setdefault((r["mosaic"], r["star_id"]), []).append((r["key"], r["x"], r["y"]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        got = {s[0]: s[1:] for out in pool.map(_streak_worker, [(cutout_path(work, *k), v) for k, v in jobs.items()])
               for s in out}
    prep = S.prepare(Path(raw), Path(master_path), Path(external), work, log=lambda *a: None)
    info = {i["name"]: i for i in prep["infos"]}
    psf = T.production_model(work)
    stars = [t for t in prep["targets"] if t["mag"] < settings["distant_star_mag"]]
    for m in sorted({r["mosaic"] for r in rows}):
        turn = np.asarray(json.loads((work / "fits" / m.replace(".asdf", ".json")).read_text())["to_canonical"])
        sx, sy = S.star_pixels(info[m]["wcs"], [t["ra"] for t in stars], [t["dec"] for t in stars])
        for r in (r for r in rows if r["mosaic"] == m):
            r["streak_angle"], r["streak_snr"], r["streak_brightness"] = got[r["key"]]
            r["distant_star"] = None
            found = []
            for t, a, b in zip(stars, sx, sy):
                d = np.array([r["x"] - a, r["y"] - b])
                dist = float(np.hypot(*d))
                if not settings["model_radius_px"] < dist < settings["distant_star_px"]:
                    continue  # also skips stars without a position (nan)
                c = turn @ d
                dth = float(S.angle_to_spike(psf, np.array([c[0]]), np.array([c[1]]))[0])
                if on_distant_spike(dth, r["streak_angle"], float(np.degrees(np.arctan2(d[1], d[0]))), r["streak_snr"], settings):
                    found.append({"star_id": str(t["star_id"]), "mag": float(t["mag"]), "r_px": dist, "dtheta": dth})
            if found:
                r["distant_star"] = min(found, key=lambda f: f["mag"])
    return rows


# ---------------------------------------------------------------- final classes

REAL = ("distinct faint source", "galaxy or part of one")
STARLIGHT = ("spike of a very bright star outside its model", "spike residual", "unmodelled star")
OTHER = ("smooth halo", "bright galaxy core", "detector defect", "unclear")


def assign_classes(rows, classes, radius_arcsec=0.3):
    """Give every detection the `id` and `class` of the entry of `classes` nearest to it on the sky.

    Detection numbers change whenever the products are remade, so the entries {id: {ra, dec, class}} are
    matched by position, one to one. `class_sep_arcsec` is the distance to the entry, so that a class taken
    over from a different neighbour can be found. Returns the ids no longer detected; a detection without an entry is
    an error, because it has not been looked at.
    """
    unknown = {c["class"] for c in classes.values()} - set(REAL + STARLIGHT + OTHER)
    if unknown:
        raise ValueError(f"unknown classes: {sorted(unknown)}")
    ids = list(classes)
    cra, cdec = (np.array([classes[i][c] for i in ids], float) for c in ("ra", "dec"))
    pairs = []
    for k, r in enumerate(rows):
        sep = np.hypot(*l2vet._tangent(cra, cdec, r["ra"], r["dec"]))
        pairs += [(float(sep[j]), k, int(j)) for j in np.flatnonzero(sep <= radius_arcsec)]
    mine, used = {}, set()
    for d, k, j in sorted(pairs):
        if k not in mine and j not in used:
            mine[k], rows[k]["class_sep_arcsec"] = j, round(d, 4)
            used.add(j)
    missing = [r["key"] for k, r in enumerate(rows) if k not in mine]
    if missing:
        raise ValueError(f"{len(missing)} detections have no class yet: {', '.join(missing[:20])}")
    for k, r in enumerate(rows):
        r["id"], r["class"] = ids[mine[k]], classes[ids[mine[k]]]["class"]
    return [i for j, i in enumerate(ids) if j not in used]


def share_by_star(rows, test, *, n_boot=1000, seed=SETTINGS["seed"]):
    """Share of `rows` that pass `test`, with a 95% interval from resampling stars."""
    if not rows:
        return {"share": None, "ci95": None, "n": 0}
    stars = {}
    for r in rows:
        stars.setdefault(r["star_id"], []).append(bool(test(r)))
    c = np.array([(sum(v), len(v)) for v in stars.values()], float)
    pick = np.random.default_rng(seed).integers(0, len(c), (n_boot, len(c)))
    draws = c[pick].sum(axis=1)
    return {"share": float(c[:, 0].sum() / c[:, 1].sum()), "n": len(rows), "stars": len(c),
            "ci95": [float(q) for q in np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])]}


def summarise(rows):
    """Counts by visual class and band test. The real share is the purity; the confirmed share is not."""
    table = {c: {"all": 0} for c in REAL + STARLIGHT + OTHER}
    for r in rows:
        table[r["class"]]["all"] += 1
        table[r["class"]][r["verdict"]] = table[r["class"]].get(r["verdict"], 0) + 1
    real = [r for r in rows if r["class"] in REAL]
    tested = [r for r in rows if r["confirm_stat"] is not None]
    passed = [r for r in tested if r["confirmed"]]
    return {"n": len(rows), "by_class": table, "real": len(real),
            "real_confirmed": sum(bool(r["confirmed"]) for r in real),
            "real_untested": sum(r["confirm_stat"] is None for r in real),
            "real_in_catalogued_light": sum(r["parent_id"] is not None for r in real),
            "star_light": sum(r["class"] in STARLIGHT for r in rows),
            "tested": len(tested), "tested_real": sum(r["class"] in REAL for r in tested),
            "passed": len(passed), "passed_not_real": sum(r["class"] not in REAL for r in passed),
            "purity": {"all": share_by_star(rows, lambda r: r["class"] in REAL),
                       "on_spike": share_by_star([r for r in rows if r["dtheta_spike"] < 2], lambda r: r["class"] in REAL),
                       "off_spike": share_by_star([r for r in rows if r["dtheta_spike"] >= 2], lambda r: r["class"] in REAL),
                       "tested": share_by_star(tested, lambda r: r["class"] in REAL),
                       "confirmed_in_another_band": share_by_star(passed, lambda r: r["class"] in REAL),
                       "note": "from the visual classes; brackets cover the sample of stars, not errors of the eye"},
            "class_matched_beyond_0.1_arcsec": sum(r.get("class_sep_arcsec", 0.0) > 0.1 for r in rows),
            "cut_by_mask_edge": {c: sum(bool(r.get("cut_by_mask_edge")) and r["class"] == c for r in rows) for c in table},
            "distant_spike_rule": sum(r.get("distant_star") is not None for r in rows)}


# ---------------------------------------------------------------- shortlist

def _stacks(raw, rows, coverage, half, step, workers):
    """Median L2 image per (detection, band), north up, nJy per arcsec2."""
    from concurrent.futures import ProcessPoolExecutor

    jobs = {}
    for r in rows:
        for names in coverage[r["key"]].values():
            for name, local in names:
                if local:
                    jobs.setdefault(name, []).append((r["key"], r["ra"], r["dec"]))
    got = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_stamp_worker, [(str(Path(raw) / f"{n}_cal.asdf"), t, half, step) for n, t in jobs.items()]):
            for key, name, s, e in res:
                if np.isfinite(s).mean() > 0.3 and np.isfinite(e) and e > 0:
                    got.setdefault((key, name.replace("_cal.asdf", "")[-4:].upper()), []).append(s - np.nanmedian(s))
    out = {}
    for k, v in got.items():
        v = np.array(v)
        ok = np.isfinite(v).any(axis=0)
        med = np.full(v.shape[1:], np.nan)
        med[ok] = np.nanmedian(v[:, ok], axis=0)
        out[k] = (med, len(v))
    return out


def controlled_flux(image, half, step, star=None, settings=SETTINGS):
    """Aperture flux at the centre of a north-up stamp against the same aperture at control positions.

    With `star` = (east, north) in arcsec, the controls lie on the circle around the star that passes
    through the target, so they see the same halo and rays; otherwise they fill the stamp. Returns
    (flux - median control, robust scatter of the controls, number of controls), in nJy.
    """
    g = np.arange(-half, half + step / 2, step)
    east, north = np.meshgrid(g[::-1], g)
    radius = settings["aperture_arcsec"]
    b0, b1 = settings["annulus_arcsec"]

    def flux(e, n):
        r = np.hypot(east - e, north - n)
        core, ring = image[r < radius], image[(r >= b0) & (r < b1)]
        if abs(e) > half - b1 or abs(n) > half - b1 or not np.isfinite(core).all() or np.isfinite(ring).mean() < 0.5:
            return np.nan
        return float((core.mean() - np.nanmedian(ring)) * np.pi * radius ** 2)

    if star is None:
        s = np.arange(-half + b1, half - b1 + 1e-6, 0.9)
        places = [(a, b) for a in s for b in s if np.hypot(a, b) > 1.2]
    else:
        d = np.hypot(*star)
        a0 = np.arctan2(-star[1], -star[0])
        gap = 1.0 / d  # radians: keep 1 arcsec from the target
        places = [(star[0] + d * np.cos(a0 + t), star[1] + d * np.sin(a0 + t))
                  for t in np.arange(gap, 2 * np.pi - gap, 0.6 / d)]
    c = np.array([flux(*p) for p in places], float)
    c = c[np.isfinite(c)]
    if len(c) < 10:
        return np.nan, np.nan, len(c)
    med = np.median(c)
    return flux(0.0, 0.0) - float(med), float(1.4826 * np.median(np.abs(c - med))), len(c)


def shortlist(raw, external, rows, coverage, path, *, half=8.0, step=0.055, workers=6, settings=SETTINGS):
    """Control-aperture photometry of the shortlisted detections and their contact sheet."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyarrow.parquet as pq
    from .external import propagate_gaia

    t = pq.read_table(Path(external) / "gaia_dr3.parquet")
    t = {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}
    gra, gdec = propagate_gaia(t)
    stacks = _stacks(raw, rows, coverage, half, step, workers)
    out = []
    ncol = 4
    fig, axes = plt.subplots(int(np.ceil(len(rows) / ncol)), 2 * ncol, figsize=(17, 2.35 * np.ceil(len(rows) / ncol)), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for i, r in enumerate(rows):
        e, n = l2vet._tangent(gra, gdec, r["ra"], r["dec"])
        k = int(np.nanargmin(np.hypot(e, n)))
        sep = float(np.hypot(e[k], n[k]))
        star = (float(e[k]), float(n[k])) if 1.0 < sep < 7 else None
        flux = {}
        for b in BANDS:
            if (r["key"], b) in stacks:
                im, count = stacks[(r["key"], b)]
                f, s, m = controlled_flux(im, half, step, star, settings)
                flux[b] = {"flux_njy": f, "scatter_njy": s, "controls": m, "exposures": count}
        out.append({"key": r["key"], "ra": r["ra"], "dec": r["dec"], "f158_mag_segment": r["f158_mag_seg"],
                    "nearest_gaia_arcsec": sep, "nearest_gaia_g": float(t["phot_g_mean_mag"][k]), "aperture": flux})
        grey, col = axes.flat[2 * i], axes.flat[2 * i + 1]
        ext = [half, -half, -half, half]
        if (r["key"], "F158") in stacks:
            im = stacks[(r["key"], "F158")][0]
            s = 1.4826 * np.nanmedian(np.abs(im - np.nanmedian(im)))
            grey.imshow(np.arcsinh(im / (2 * s)), origin="lower", cmap="gray_r", vmin=-1, vmax=5, extent=ext)
        if all((r["key"], b) in stacks for b in ("F213", "F146", "F062")):
            # Weights make a typical faint galaxy of the field near white.
            q = [np.nan_to_num(stacks[(r["key"], b)][0]) * w for b, w in (("F213", 0.9), ("F146", 1.0), ("F062", 2.2))]
            lum = sum(q) / 3
            s = 1.4826 * np.median(np.abs(lum - np.median(lum)))
            f = np.arcsinh(np.clip(lum, 0, None) / (3 * s)) / 4.2 / np.maximum(lum, 1e-9)
            col.imshow(np.clip(np.dstack([a * f for a in q]), 0, 1), origin="lower", extent=ext)
        else:
            col.text(0.5, 0.5, "only F158 images on disk", ha="center", va="center", fontsize=7, transform=col.transAxes)
        for ax in (grey, col):
            ax.set_xlim(5, -5)
            ax.set_ylim(-5, 5)
        grey.set_title(f"{r.get('id', r['key'].split(':')[1])}  {r['ra']:.5f} {r['dec']:.5f}", fontsize=8, pad=2)
        col.set_title("F213 / F146 / F062", fontsize=7, pad=2)
    fig.subplots_adjust(0.003, 0.003, 0.997, 0.955, 0.02, 0.1)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- command line

def step_newzone(args, work, report):
    return run(args, log=S._log)


def run(args, log=print):
    """`spikes newzone`: measure (unless stored), analyse, classify; writes the summary to `--report`."""
    import csv
    from datetime import datetime, timezone
    out = Path(args.newzone_output)
    if args.remeasure or not is_measured(out, args.raw, args.work, args.master, args.external):
        measure(args.raw, args.master, args.external, args.work, out, workers=args.workers, log=log)
    rows, _, _ = analyse(args.raw, args.master, args.external, args.work, out, log=log)
    add_streaks(rows, args.raw, args.master, args.external, args.work, workers=args.workers)
    class_path = Path(args.classes)
    visual = json.loads(class_path.read_text(encoding="utf-8"))
    gone = assign_classes(rows, visual["classes"])
    summary = summarise(rows)
    summary["classified_but_no_longer_detected"] = {i: visual["classes"][i]["class"] for i in gone}
    by_id = {r["id"]: r for r in rows}
    short_ids = [k for k in visual["shortlist"] if k in by_id]
    coverage = json.loads((out / "targets.json").read_text())["coverage"]
    short = shortlist(args.raw, args.external, [by_id[k] for k in short_ids], coverage, out / "shortlist.png",
                      workers=args.workers)
    for s in short:
        s["id"] = next(i for i in short_ids if by_id[i]["key"] == s["key"])
        s["note"] = visual["shortlist"][s["id"]]
    stored = json.loads((out / "vetting.json").read_text())
    stored["rows"] = rows
    (out / "vetting.json").write_text(json.dumps(S._jsonable(stored), indent=0))
    flat = [{**r, "external": "; ".join(f"{n}: {v['label']} ({v['sep_arcsec']}\")" for n, v in r["external"].items()),
             "distant_star": r["distant_star"]["star_id"] if r["distant_star"] else ""} for r in rows]
    with (out / "vetting.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    inputs = {"master": Path(args.master), "classes": class_path,
              "residual_detections": Path(args.work) / "residual_detections.parquet",
              "light_targets": Path(args.work) / "confirmed_light_targets.parquet",
              "forced": out / "forced.parquet", "shapes": out / "shapes.parquet"}
    doc = {"schema_version": 1, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "settings": SETTINGS,
           "inputs": {n: {"path": p.as_posix(), "sha256": S.sha256(p)} for n, p in inputs.items()},
           "exposures": len(set(S._table_read(out / "forced.parquet")["exposure"])),
           "confirmation_rates": stored["confirmation_rates"], "summary": summary, "shortlist": short}
    target = Path(args.report) / "summary_newzone.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(S._jsonable(doc), indent=2) + "\n", encoding="utf-8", newline="\n")
    log(json.dumps(summary))
    return doc
