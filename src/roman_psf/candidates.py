"""Pixel-level follow-up of variable and moving lead candidates from the L2 image-stage rows.

* Light curves: per band, forced flux and error in every measured exposure, with the detector and DQ.
  The variability statistic (chi2/dof about the weighted mean, with the l2vet systematic floor) is
  computed on all measured exposures and again on DQ-clean exposures only, and per detector, so a
  detector-to-detector calibration offset is not taken for variability.
* Motion: a weighted linear fit of the forced centroid offsets (east, north; corrected with the same
  local astrometric correction as the catalogue) against time, giving the rate (arcsec/hour), position
  angle (east of north) and its significance.
* Solar-system check: IMCCE SkyBoT cone search (geocentric; Roman sits near Sun–Earth L2, about
  0.01 au from Earth, so a main-belt asteroid can appear up to ~0.5 degrees from its geocentric
  position: the search radius is 3 degrees; SkyBoT answers HTTP 204 with no body when no known object is in the cone), then JPL Horizons positions of each returned object for an
  observer at the Sun–EMB L2 point (centre 500@32) at the exposure epochs, compared with the lead.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .l2vet import AB_NJY, SETTINGS as L2, _num, _weighted_chi2, dq_names, row_unusable

USER_AGENT = "roman-star-subtraction/0.1 (research use)"
SETTINGS = {"min_points": 3, "min_motion_dof": 4, "motion_snr": 5.0, "min_centroid_snr": 5.0, "centroid_floor_arcsec": 0.02,
            "skybot_radius_deg": 3.0, "match_arcsec": 30.0}


def light_curves(rows):
    """{band: [points]} and per-band statistics from image-stage rows."""
    curves, stats = {}, {}
    for r in rows:
        if r.get("forced_status") != "ok":
            continue
        flux, err = _num(r.get("psf_flux_njy"), np.nan), _num(r.get("psf_flux_err_njy"), np.nan)
        if not (np.isfinite(flux) and np.isfinite(err) and err > 0):
            continue
        curves.setdefault(r["filter"], []).append({
            "exposure": r["exposure"], "mjd": float(r["mjd"]), "detector": r["detector"], "flux_njy": flux,
            "flux_err_njy": err, "snr": flux / err, "dq_unusable": row_unusable(r),
            "dq_flags": r.get("dq_flags") or dq_names(int(_num(r.get("dq_or")))),
            "saturated": bool(int(_num(r.get("dq_or"))) & 2)})
    for band, pts in curves.items():
        pts.sort(key=lambda p: p["mjd"])
        s = {"n": len(pts)}
        for label, sel in (("all", pts), ("dq_clean", [p for p in pts if not p["dq_unusable"] and not p["saturated"]])):
            if len(sel) >= SETTINGS["min_points"]:
                chi2, mean = _weighted_chi2([p["flux_njy"] for p in sel], [p["flux_err_njy"] for p in sel])
                fl = np.array([p["flux_njy"] for p in sel])
                pos = fl[fl > 0]
                amp = float(np.subtract(*np.percentile(-2.5 * np.log10(pos), [90, 10]))) if len(pos) >= 3 else np.nan
                s[label] = {"n": len(sel), "chi2_dof": round(float(chi2), 2), "mean_flux_njy": round(float(mean), 2),
                            "amplitude_10_90_mag": round(amp, 3) if np.isfinite(amp) else None}
        by_det = {}
        for p in pts:  # DQ-clean points only, like the band statistic the verdict starts from
            if not p["dq_unusable"] and not p["saturated"]:
                by_det.setdefault(p["detector"], []).append(p)
        s["per_detector"] = {}
        for det, sel in by_det.items():
            entry = {"n": len(sel), "mean_flux_njy": round(float(np.mean([p["flux_njy"] for p in sel])), 2)}
            if len(sel) >= SETTINGS["min_points"]:
                entry["chi2_dof"] = round(float(_weighted_chi2([p["flux_njy"] for p in sel],
                                                               [p["flux_err_njy"] for p in sel])[0]), 2)
            s["per_detector"][det] = entry
        variable_dets = [d for d, e in s["per_detector"].items() if e.get("chi2_dof", 0) >= L2["variability_chi2"]]
        s["detectors_varying_within"] = variable_dets
        stats[band] = s
    return curves, stats


def variability_verdict(stats):
    """'variable' only when a band varies on DQ-clean exposures and within more than one detector (or
    within the only detector there is); otherwise a reason it is not established."""
    reasons, variable = [], []
    for band, s in stats.items():
        clean = s.get("dq_clean")
        if not clean:
            continue
        clean_varies = clean["chi2_dof"] >= L2["variability_chi2"]
        if clean_varies and clean["amplitude_10_90_mag"] is None:
            reasons.append(f"{band}: DQ-clean chi2 is high but too few positive fluxes for an amplitude")
        elif clean_varies and clean["amplitude_10_90_mag"] >= L2["variability_min_amplitude_mag"]:
            n_det = len(s["per_detector"])
            within = s["detectors_varying_within"]
            if len(within) >= 2 or (n_det == 1 and within):
                variable.append(band)
            elif not within:
                reasons.append(f"{band}: the spread is between detectors, each detector steady (calibration offset)")
            else:
                reasons.append(f"{band}: varies only within {within[0]} of {n_det} detectors")
        elif clean_varies:
            reasons.append(f"{band}: DQ-clean range {clean['amplitude_10_90_mag']} mag is below the amplitude cut")
        elif s.get("all") and s["all"]["chi2_dof"] >= L2["variability_chi2"]:
            reasons.append(f"{band}: varies only when DQ-flagged or saturated exposures are included")
    if variable:
        return "variable (pixel level)", f"DQ-clean variation in {', '.join(variable)} on more than one detector"
    return "not variable at pixel level", "; ".join(reasons) or "no band varies beyond the noise and the 3% floor"


def motion(rows):
    """Weighted linear fit of the forced centroid offsets against time."""
    pts = []
    for r in rows:
        e, n = _num(r.get("forced_d_east_arcsec"), np.nan), _num(r.get("forced_d_north_arcsec"), np.nan)
        snr = _num(r.get("snr"), np.nan)
        # row_unusable keeps a saturated core (fine for detection), but a saturated centroid is biased.
        if r.get("forced_status") == "ok" and np.isfinite(e) and np.isfinite(n) and snr >= SETTINGS["min_centroid_snr"] \
                and not row_unusable(r) and not int(_num(r.get("dq_or"))) & 2:
            sigma = max(SETTINGS["centroid_floor_arcsec"], 0.1 / snr)  # ~FWHM/(2.35 S/N) for a ~0.2" PSF
            pts.append((float(r["mjd"]), e, n, sigma, r["filter"], r["detector"]))
    if len(pts) < SETTINGS["min_points"]:
        return {"status": f"only {len(pts)} usable centroids"}
    t = np.array([p[0] for p in pts])
    hours = (t - t.mean()) * 24
    w = 1 / np.array([p[3] for p in pts]) ** 2
    out = {"status": "ok", "n": len(pts), "span_hours": round(float(np.ptp(hours)), 2), "points": [
        {"mjd": p[0], "d_east_arcsec": p[1], "d_north_arcsec": p[2], "sigma_arcsec": p[3], "filter": p[4],
         "detector": p[5]} for p in pts]}
    # Each detector/filter combination gets its own zero point (PSF and pixel-phase differences shift
    # centroids between them); the shared slope is the motion. The covariance is scaled by the residual
    # chi2/dof when that exceeds 1, so unmodelled centroid scatter does not look like significant motion.
    # A filter/detector group with a single centroid only fixes its own zero point and carries no
    # information on the slope; drop those, and require a few degrees of freedom for the fit.
    counts = {}
    for p in pts:
        counts[(p[4], p[5])] = counts.get((p[4], p[5]), 0) + 1
    pts = [p for p in pts if counts[(p[4], p[5])] >= 2]
    groups = sorted({(p[4], p[5]) for p in pts})
    if len(pts) - len(groups) - 1 < SETTINGS["min_motion_dof"]:
        return {"status": f"too few repeated centroids ({len(pts)} in {len(groups)} filter/detector groups)"}
    out["n"] = len(pts)
    t = np.array([p[0] for p in pts])
    w = 1.0 / np.array([p[3] for p in pts]) ** 2
    hours = (t - t.min()) * 24
    design = np.zeros((len(pts), len(groups) + 1))
    for i, p in enumerate(pts):
        design[i, groups.index((p[4], p[5]))] = 1.0
    design[:, -1] = hours
    rates, errs = [], []
    for k in (1, 2):
        y = np.array([p[k] for p in pts])
        dof = len(y) - design.shape[1]
        if dof < 1:
            return {"status": f"too few centroids ({len(pts)}) for {len(groups)} detector/filter offsets"}
        cov = np.linalg.pinv(design.T @ (design * w[:, None]))
        coef = cov @ (design.T @ (w * y))
        resid = y - design @ coef
        chi2_dof = float(np.sum(w * resid ** 2) / dof)
        rates.append(float(coef[-1]))
        errs.append(float(np.sqrt(cov[-1, -1] * max(1.0, chi2_dof))))
        out[("east" if k == 1 else "north") + "_chi2_dof"] = round(chi2_dof, 2)
    out["offset_groups"] = [f"{f}/{d}" for f, d in groups]
    rate = float(np.hypot(*rates))
    err = float(np.hypot(rates[0] * errs[0], rates[1] * errs[1]) / rate) if rate > 0 else float(np.hypot(*errs))
    out.update({"rate_east_arcsec_per_hour": round(rates[0], 4), "rate_north_arcsec_per_hour": round(rates[1], 4),
                "rate_arcsec_per_hour": round(rate, 4), "rate_err_arcsec_per_hour": round(err, 4),
                "significance": round(rate / err, 1) if err > 0 else None,
                "position_angle_deg": round(float(np.degrees(np.arctan2(rates[0], rates[1])) % 360), 1),
                "total_shift_arcsec": round(rate * float(np.ptp(hours)), 3)})
    out["moving"] = bool(out["significance"] and out["significance"] >= SETTINGS["motion_snr"]
                         and out["total_shift_arcsec"] >= L2["motion_min_arcsec"])
    return out


def skybot(cache, key, ra, dec, mjd):
    """SkyBoT objects within SETTINGS['skybot_radius_deg'] of (ra, dec) at mjd (geocentric)."""
    path = cache.fetch(f"skybot/{key}_{mjd:.4f}_r{SETTINGS['skybot_radius_deg']:g}.txt", "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php",
                       params={"-ep": f"{mjd + 2400000.5:.6f}", "-ra": f"{ra:.6f}", "-dec": f"{dec:.6f}",
                               "-rd": SETTINGS["skybot_radius_deg"], "-mime": "text", "-output": "object",
                               "-loc": "500", "-filter": "0", "-objFilter": "111", "-refsys": "EQJ2000",
                               "-from": "roman-star-subtraction"}, timeout=180)
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    objects = []
    for line in text.splitlines():
        if line.startswith("#") or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 8:
            objects.append({"number": parts[0], "name": parts[1], "ra_hms": parts[2], "dec_dms": parts[3],
                            "class": parts[4], "vmag": parts[5]})
    return objects, text.splitlines()[:3]


def horizons_positions(cache, designation, mjds, centre="500@32"):
    """(ra, dec) arrays of an object at the given epochs for an observer at `centre` (default Sun–EMB L2)."""
    tlist = " ".join(f"'{m + 2400000.5:.6f}'" for m in mjds)
    path = cache.fetch(f"horizons/{designation.replace(' ', '_').replace('/', '_')}_{mjds[0]:.3f}.json",
                       "https://ssd.jpl.nasa.gov/api/horizons.api",
                       params={"format": "json", "COMMAND": f"'{designation};'", "OBJ_DATA": "NO", "MAKE_EPHEM": "YES",
                               "EPHEM_TYPE": "OBSERVER", "CENTER": f"'{centre}'", "TLIST": tlist, "TLIST_TYPE": "JD",
                               "QUANTITIES": "'1'", "ANG_FORMAT": "DEG", "CSV_FORMAT": "YES"}, timeout=180)
    result = json.loads(Path(path).read_text(encoding="utf-8")).get("result", "")
    if "$$SOE" not in result:
        return None, result[:300]
    body = result.split("$$SOE")[1].split("$$EOE")[0]
    ra, dec = [], []
    for line in body.strip().splitlines():
        cols = [c.strip() for c in line.split(",")]
        nums = [c for c in cols[1:] if c and _isfloat(c)]
        if len(nums) >= 2:
            ra.append(float(nums[0]))
            dec.append(float(nums[1]))
    return (np.array(ra), np.array(dec)), None


def _isfloat(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def solar_system_check(cache, key, ra, dec, mjds, measured_motion=None):
    """Known objects near the lead during the visit, with their L2-observer offsets from it."""
    mid = float(np.median(mjds))
    objects, header = skybot(cache, key, ra, dec, mid)
    out = {"skybot_epoch_mjd": mid, "skybot_radius_deg": SETTINGS["skybot_radius_deg"], "skybot_objects": len(objects),
           "skybot_header": header, "matches": [], "nearest": None}
    sample = np.array(sorted(mjds))[np.unique(np.linspace(0, len(mjds) - 1, min(len(mjds), 5)).round().astype(int))]
    best = None
    for obj in objects:
        designation = obj["number"] if obj["number"] not in ("", "-") else obj["name"]
        try:
            pos, error = horizons_positions(cache, designation, list(sample))
        except Exception as exc:  # noqa: BLE001
            pos, error = None, str(exc)
        if pos is None:
            continue
        sep = np.hypot((pos[0] - ra) * np.cos(np.radians(dec)), pos[1] - dec) * 3600
        entry = {"object": f"{obj['number']} {obj['name']}".strip(), "class": obj["class"], "vmag": obj["vmag"],
                 "min_sep_arcsec": round(float(sep.min()), 1)}
        if best is None or entry["min_sep_arcsec"] < best["min_sep_arcsec"]:
            best = entry
        if sep.min() <= SETTINGS["match_arcsec"]:
            out["matches"].append(entry)
    out["nearest"] = best
    return out


def analyse(lead, rows, *, cache=None, check_solar_system=False):
    curves, stats = light_curves(rows)
    verdict, why = variability_verdict(stats)
    result = {"lead": lead["key"], "ra": lead["ra"], "dec": lead["dec"], "lists": lead.get("lists"),
              "n_rows": len(rows), "n_measured": sum(r.get("forced_status") == "ok" for r in rows),
              "variability": {"verdict": verdict, "why": why, "bands": stats}, "light_curves": curves,
              "motion": motion(rows)}
    if check_solar_system and cache is not None:
        mjds = [float(r["mjd"]) for r in rows if r.get("forced_status") == "ok"]
        try:
            result["solar_system"] = solar_system_check(cache, lead["key"].replace(":", "-"), lead["ra"], lead["dec"], mjds)
        except Exception as exc:  # noqa: BLE001
            result["solar_system"] = {"status": f"failed: {type(exc).__name__}: {exc}"}
    return result


CAL_PLANES = ("data", "err", "dq", "var_poisson", "var_rnoise", "var_flat")


def cal_cutout(cal_path, ra, dec, out_path, *, size, digests=None, target=None):
    """ASDF cut-out of an L2 _cal image (science, error, DQ and variance planes unchanged, sliced GWCS,
    the file's SHA-256 checked against the download receipts, pixel bounds). Returns (pixels, provenance)."""
    import asdf
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    from .catalogs import verified_digest
    from .firstlook import cutout_product

    digest, source = verified_digest(Path(cal_path), digests or {})
    with asdf.open(cal_path, lazy_load=True, memmap=False) as af:
        roman = af["roman"]
        wcs = roman["meta"]["wcs"]
        if not hasattr(wcs, "world_to_pixel"):
            return None, None
        node = {name: roman[name] for name in CAL_PLANES if name in roman}
        node["meta"] = {"wcs": wcs}
        cut, prov = cutout_product(node, Path(cal_path).name, digest, ra, dec, out_path, size=size,
                                   target=target, digest_source=source, planes=CAL_PLANES,
                                   note="Pixels copied unchanged from the L2 _cal image (read-only); "
                                        "DN/s, see the source file's meta.photometry for the nJy conversion.")
    if cut is None:
        return None, None
    return np.asarray(cut[0], dtype=float), prov


def panel(result, raw_dir, path, *, half_arcsec=2.5, cutout_dir=None, digests=None):
    """One row of _cal stamps (first, middle, last measured exposure per band) and the light curve /
    motion track. Every stamp is backed by a cut-out product in `cutout_dir` (listed in
    result["cutouts"])."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = []
    for band, pts in sorted(result["light_curves"].items()):
        idx = sorted({0, len(pts) // 2, len(pts) - 1})
        picks += [(band, pts[i]) for i in idx]
    picks = picks[:12]
    cutout_dir = Path(cutout_dir or Path(path).with_suffix(""))
    cutouts = result.setdefault("cutouts", [])
    cutouts.clear()
    ncol = max(len(picks), 1)
    fig = plt.figure(figsize=(max(ncol, 6) * 1.25, 4.6), dpi=110)
    grid = fig.add_gridspec(2, max(ncol, 6), height_ratios=[1, 1.6])
    for k, (band, p) in enumerate(picks):
        ax = fig.add_subplot(grid[0, k])
        ax.axis("off")
        cal = Path(raw_dir) / f"{p['exposure']}_cal.asdf"
        if not cal.exists():
            continue
        h = int(half_arcsec / 0.11)
        data, prov = cal_cutout(cal, result["ra"], result["dec"], Path(cutout_dir) / f"{p['exposure']}.asdf",
                                size=2 * h + 1, digests=digests, target={"lead": result["lead"]})
        if prov:
            cutouts.append(prov)
        if data is not None and data.size:
            lo, hi = np.nanpercentile(data, [5, 99.5])
            ax.imshow(data, origin="lower", cmap="gray_r", vmin=lo, vmax=hi)
            ax.plot([h], [h], marker="+", color="#d62728", ms=8)
        ax.set_title(f"{band} {p['detector']}\nMJD {p['mjd']:.3f}", fontsize=6)
    ax = fig.add_subplot(grid[1, : max(ncol, 6) // 2])
    colours = {"F062": "#1f77b4", "F146": "#2ca02c", "F158": "#ff7f0e", "F213": "#d62728"}
    for band, pts in sorted(result["light_curves"].items()):
        t = np.array([p["mjd"] for p in pts])
        f = np.array([p["flux_njy"] for p in pts])
        e = np.array([p["flux_err_njy"] for p in pts])
        bad = np.array([bool(p["dq_unusable"] or p["saturated"]) for p in pts])
        ax.errorbar((t[~bad] - 61354) * 24, f[~bad], e[~bad], fmt="o", ms=3, color=colours.get(band), label=band)
        if bad.any():
            ax.errorbar((t[bad] - 61354) * 24, f[bad], e[bad], fmt="x", ms=4, color=colours.get(band), alpha=0.5)
    ax.set_xlabel("hours since MJD 61354")
    ax.set_ylabel("forced flux (nJy)")
    ax.legend(fontsize=6)
    ax.set_title(f"light curve: {result['variability']['verdict']} (x = DQ-flagged or saturated)", fontsize=7)
    m = result["motion"]
    ax = fig.add_subplot(grid[1, max(ncol, 6) // 2:])
    if m.get("status") == "ok":
        pts = m["points"]
        t = np.array([p["mjd"] for p in pts])
        sc = ax.scatter([p["d_east_arcsec"] for p in pts], [p["d_north_arcsec"] for p in pts], c=(t - t.min()) * 24,
                        s=10, cmap="viridis")
        fig.colorbar(sc, ax=ax, label="hours")
        ax.invert_xaxis()
        ax.set_xlabel("east offset (arcsec)")
        ax.set_ylabel("north offset (arcsec)")
        ax.set_title(f"centroids: {m['rate_arcsec_per_hour']:.3f}″/h PA {m['position_angle_deg']:.0f}° "
                     f"({m['significance']}σ)", fontsize=7)
    else:
        ax.axis("off")
        ax.text(0.1, 0.5, f"motion: {m.get('status')}", fontsize=7)
    fig.suptitle(f"Lead {result['lead']}  RA {result['ra']:.5f}  Dec {result['dec']:.5f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def run_candidates(lead_dir, cal_rows, raw_dir, out_dir, keys, *, cache_dir, check_solar_system_for=(), receipts=(),
                   log=print):
    from .archival import Cache
    from .l2vet import read_leads

    leads = read_leads(lead_dir)
    cache = Cache(cache_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from .catalogs import receipt_digests

    digests = receipt_digests(list(receipts)) if receipts else {}
    results = {}
    for key in keys:
        rows = [r for r in cal_rows if r["lead"] == key]
        if log:
            log(f"{key}: {len(rows)} image rows")
        res = analyse(leads[key], rows, cache=cache, check_solar_system=key in check_solar_system_for)
        slug = key.replace(":", "-")
        res["panel"] = str(panel(res, raw_dir, out_dir / f"{slug}.png", cutout_dir=out_dir / f"{slug}_cutouts",
                                 digests=digests)).replace("\\", "/") if rows else None
        results[key] = res
    summary = {"settings": SETTINGS, "failures": cache.failures, "candidates": {
        k: {kk: vv for kk, vv in v.items() if kk != "light_curves"} for k, v in results.items()}}
    (out_dir / "candidates.json").write_text(json.dumps(summary, indent=2, default=_default) + "\n", encoding="utf-8")
    (out_dir / "light_curves.json").write_text(json.dumps({k: v["light_curves"] for k, v in results.items()},
                                                          indent=1, default=_default) + "\n", encoding="utf-8")
    return results


def _default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return str(value)
