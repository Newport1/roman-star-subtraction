"""Statistics for the spike-subtraction validation: independent trust-radius test and star bootstrap.

The injection-recovery and false-positive measurements come from `spikes validate` (dense) or
`spikes validate-sparse`. Here they are reused, without new image processing, for

* an independent test of the trust rule: stars are split by a stable hash into a derivation half,
  on which the rule is derived, and an evaluation half, on which the released zones are scored;
* a bootstrap that resamples stars (and blank fields), not individual injections, for confidence
  intervals on completeness, trust radii, usable area and detection densities.

Usable area for an arbitrary rule needs the mask geometry of every star, so `spikes geometry`
samples each mosaic on a coarse grid once and stores, per grid cell inside an old mask, which stars
cover it and at what distance (work/geometry/*.npz). The area for a rule is then a cheap lookup.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import spikes as S

GEOMETRY_STEP_PX = 5
OFF_SPIKE_FRACTION = 1 - 48 / 360  # sky more than 2 deg from any of the 12 spike half-axes


# ---------------------------------------------------------------- inputs

def load_validation(work, tag=""):
    """Per-star injection results, blank fields, residual detections and ring areas of a validation run."""
    work = Path(work)
    val = json.loads((work / f"validation{tag}.json").read_text())
    vdir = work / f"validate{tag}"
    stars = [json.loads(p.read_text()) for p in sorted(vdir.glob("*.json"))
             if not p.name.startswith("blank-")]
    blanks = [json.loads(p.read_text()) for p in sorted((work / "validate").glob("blank-*.json"))]
    wanted = {p["star_id"] for p in val["per_star"]}
    stars = [r for r in stars if r["star"]["star_id"] in wanted]
    for r in stars:  # areas without the flagged distant spikes, when the validation left them out
        if r["star"]["star_id"] in val.get("ring_px", {}):
            r["area"] = r["area"] | {"usable_px_by_frac": val["ring_px"][r["star"]["star_id"]]}
    fp_tab = S._table_read(work / f"residual_detections_validation{tag}.parquet")
    keys = list(fp_tab)
    fp = [dict(zip(keys, vals)) for vals in zip(*[list(fp_tab[k]) for k in keys])]
    for f in fp:
        for k in ("in_master", "in_legacy", "in_gaia"):
            if k in f:
                f[k] = bool(f[k])
    return {"stars": stars, "blanks": blanks, "fp": fp, "validation": val}


def stable_split(star_ids, salt="trust-split-v1", fraction=0.5):
    """Split star ids into (derive, evaluate) by a SHA-256 hash: stable across runs and processes."""
    derive, evaluate = [], []
    for sid in star_ids:
        h = int.from_bytes(hashlib.sha256(f"{salt}:{sid}".encode()).digest()[:8], "big") / 2 ** 64
        (derive if h < fraction else evaluate).append(sid)
    return derive, evaluate


def _reference_density(stars, fp):
    """Non-master detection density in the 1.0-1.2 x r_old control ring, pooled over `stars`."""
    lo, hi = S.FRACTION_RINGS[1.0]
    r_old = {r["star"]["star_id"]: r["area"]["r_old_px"] for r in stars}
    px = sum(r["area"]["usable_px_by_frac"].get(f"{lo}-{hi}", 0) for r in stars)
    n = sum(1 for f in fp if f["image"] == "sub" and not f.get("in_master", False) and f["star_id"] in r_old
            and lo * r_old[f["star_id"]] <= f["r_px"] < hi * r_old[f["star_id"]])
    return n / max(px, 1), n, px


def _blank_density(blanks, fp):
    ids = {r["star"]["star_id"] for r in blanks}
    px = sum(r["area"]["usable_px"] for r in blanks)
    n = sum(1 for f in fp if f["image"] == "sub" and f["star_id"] in ids and not f.get("in_master", False))
    return n / max(px, 1)


def derive(stars, blanks, fp):
    """The trust rule from a set of star results (as step_validate derives it)."""
    rows = [row for r in stars for row in r["rows"]]
    blank_rows = [row for r in blanks for row in r["rows"]]
    ring_px = {r["star"]["star_id"]: r["area"]["usable_px_by_frac"] for r in stars}
    ids = {r["star"]["star_id"] for r in stars}
    ref = max(_reference_density(stars, fp)[0], _blank_density(blanks, fp))
    rule, per_star = S.derive_trust_rule(rows, [f for f in fp if f["star_id"] in ids], ring_px, blank_rows, ref)
    return rule, per_star, ref


def _test_mags_and_blank_completeness(blanks):
    rows = [row for r in blanks for row in r["rows"]]
    bm = np.array([r["mag"] for r in rows], float)
    bf = np.array([bool(r["found_sub"]) for r in rows])
    good = [float(m) for m in np.unique(bm) if bf[bm == m].mean() >= 0.9]
    return good, float(bf[np.isin(bm, good)].mean())


# ---------------------------------------------------------------- independent evaluation

def evaluate_released(rule, stars, blanks, fp, ref_density, *, min_completeness_ratio=0.8, max_flux_bias=0.1,
                      max_fp_ratio=3.0, min_sector_samples=2):
    """Score the zones a rule releases around stars it was not derived from.

    For each star the trust fraction is trust_radius_px(mag, rule, r_in) / r_old. The released zone is
    every tested ring that reaches beyond the trust radius, out to (not including) the old mask edge: the
    rings FRACTION_RINGS[f] with upper edge > the trust fraction and f < 1.0. Injections sit only at the
    ring fractions, so a trust fraction inside a ring (say 0.84, inside 0.8-1.0) is scored with that whole
    ring, sources at 0.8 included: slightly stricter than the zone actually released. Scores pooled over
    the stars:
    completeness on and between spikes at the test magnitudes (and its ratio to blank sky), median
    flux bias of recovered sources, and the density of residual detections absent from master_l3
    (and its ratio to the reference density). Each star also gets its own pass/fail with the
    derivation criteria, so the share of evaluation stars whose own data support the released
    radius is reported. As in derive_trust_rule, the criteria apply to each released ring separately and
    the star passes only if every ring passes; every ring needs at least `min_sector_samples` test
    injections on and between spikes. A star with a failing ring fails; otherwise a thinner sector, or a
    ring with no recovered source for the flux bias, makes it inconclusive. Inconclusive stars are not
    counted as passing.
    """
    test, cb = _test_mags_and_blank_completeness(blanks)
    test = set(test)
    pooled = {"on": [], "between": []}
    bias, fp_n, fp_px = [], 0, 0
    per_star = []
    for r in stars:
        sid, mag = r["star"]["star_id"], float(r["star"]["mag"])
        r_old = float(r["area"]["r_old_px"])
        r_in = float(r["area"]["r_in"])
        tfrac = float(S.trust_radius_px(mag, rule, r_in)) / r_old
        fracs = [f for f, (_, hi) in S.FRACTION_RINGS.items() if hi > tfrac + 1e-9 and f < 1.0]
        rows = [x for x in r["rows"] if x["r_frac"] in fracs and float(x["mag"]) in test]
        rec = {"star_id": sid, "mag": mag, "trust_fraction": tfrac, "released_fractions": fracs}
        # Per released ring, as in derive_trust_rule: completeness on and between spikes, flux bias and
        # false detections must each pass in every ring; pooled values are kept only as diagnostics.
        rings, thin, ok = {}, [], True
        for f in fracs:
            rr = [x for x in rows if x["r_frac"] == f]
            ring = {}
            for sp in ("on", "between"):
                found = [bool(x["found_sub"]) for x in rr if x["spike"] == sp]
                ring[f"n_{sp}"] = len(found)
                ring[f"completeness_{sp}"] = float(np.mean(found)) if found else None
                if len(found) < min_sector_samples:
                    thin.append((f, sp))
                elif ring[f"completeness_{sp}"] < min_completeness_ratio * cb:
                    ok = False
            fbr = [x["flux_sub"] / x["true_flux"] - 1 for x in rr if x["found_sub"] and x.get("flux_sub") is not None
                   and np.isfinite(x["flux_sub"])]
            ring["flux_bias"] = S._med(fbr)
            if ring["flux_bias"] is not None and abs(ring["flux_bias"]) > max_flux_bias:
                ok = False
            lo, hi = S.FRACTION_RINGS[f]
            rpx = r["area"]["usable_px_by_frac"].get(f"{lo}-{hi}", 0)
            rn = sum(1 for q in fp if q["star_id"] == sid and q["image"] == "sub" and not q.get("in_master", False)
                     and lo * r_old <= q["r_px"] < hi * r_old)
            ring["fp_count"], ring["fp_px"] = rn, rpx
            if rpx and not ((rn / rpx <= max_fp_ratio * ref_density) or (rn < ref_density * rpx + 3)):
                ok = False
            ring["passes"] = None if any(t[0] == f for t in thin) or ring["flux_bias"] is None else bool(
                all(ring[f"completeness_{sp}"] >= min_completeness_ratio * cb for sp in ("on", "between"))
                and abs(ring["flux_bias"]) <= max_flux_bias
                and (not rpx or (rn / rpx <= max_fp_ratio * ref_density) or (rn < ref_density * rpx + 3)))
            rings[str(f)] = ring
        rec["rings"] = rings
        rec["thin_sectors"] = [f"{f}:{sp}" for f, sp in thin]
        for sp in ("on", "between"):
            found = [bool(x["found_sub"]) for x in rows if x["spike"] == sp]
            pooled[sp] += found
            rec[f"n_{sp}"] = len(found)
            rec[f"completeness_{sp}"] = float(np.mean(found)) if found else None
        fb = [x["flux_sub"] / x["true_flux"] - 1 for x in rows if x["found_sub"] and x.get("flux_sub") is not None
              and np.isfinite(x["flux_sub"])]
        bias += fb
        rec["flux_bias"] = S._med(fb)
        px = sum(g["fp_px"] for g in rings.values())
        n = sum(g["fp_count"] for g in rings.values())
        fp_n += n
        fp_px += px
        rec["fp_count"], rec["fp_px"] = n, px
        rec["released"] = bool(fracs)
        # A ring that already fails decides the star; otherwise any thin sector or ring without a recovered
        # source leaves it inconclusive.
        no_bias = any(g["flux_bias"] is None for g in rings.values())
        rec["inconclusive"] = bool(fracs) and ok and (bool(thin) or no_bias)
        rec["passes"] = (bool(ok) and not rec["inconclusive"]) if fracs else None
        per_star.append(rec)
    released = [p for p in per_star if p["released"]]
    out = {"n_stars": len(per_star), "n_released": len(released),
           "n_released_passing": sum(1 for p in released if p["passes"]),
           "n_released_inconclusive": sum(1 for p in released if p["inconclusive"]),
           "n_released_failing": sum(1 for p in released if not p["passes"] and not p["inconclusive"]),
           "min_sector_samples": min_sector_samples,
           "blank_completeness": cb, "test_mags": sorted(test), "reference_density_per_px": ref_density,
           "flux_bias_median": S._med(bias), "n_recovered_for_bias": len(bias),
           "fp_count": fp_n, "fp_px": fp_px,
           "fp_density_per_px": fp_n / fp_px if fp_px else None,
           "fp_ratio_to_reference": (fp_n / fp_px / ref_density) if fp_px and ref_density else None,
           "per_star": per_star}
    for sp in ("on", "between"):
        out[f"n_{sp}"] = len(pooled[sp])
        out[f"completeness_{sp}"] = float(np.mean(pooled[sp])) if pooled[sp] else None
        out[f"completeness_ratio_{sp}"] = (out[f"completeness_{sp}"] / cb) if pooled[sp] else None
    return out


def independent_test(data, salt="trust-split-v1"):
    """Derive on one hash half, evaluate on the other, and the reverse."""
    stars, blanks, fp = data["stars"], data["blanks"], data["fp"]
    ids = [r["star"]["star_id"] for r in stars]
    a, b = stable_split(ids, salt)
    out = {"salt": salt, "split": {"A": a, "B": b}}
    for name, d_ids, e_ids in (("derive_A_evaluate_B", a, b), ("derive_B_evaluate_A", b, a)):
        ds = [r for r in stars if r["star"]["star_id"] in set(d_ids)]
        es = [r for r in stars if r["star"]["star_id"] in set(e_ids)]
        rule, _, ref = derive(ds, blanks, fp)
        # The false-positive reference for scoring comes from the evaluation stars' own control ring.
        ref_e = max(_reference_density(es, fp)[0], _blank_density(blanks, fp))
        ev = evaluate_released(rule, es, blanks, fp, ref_e)
        out[name] = {"rule": {"mag": rule["mag"], "fraction": rule["fraction"]}, "evaluation": ev}
    full_rule, _, ref_all = derive(stars, blanks, fp)
    out["full_rule"] = {"mag": full_rule["mag"], "fraction": full_rule["fraction"]}
    # In-sample score of the full rule, for comparison with the out-of-sample scores.
    out["full_rule_in_sample"] = evaluate_released(full_rule, stars, blanks, fp, ref_all)
    return out


def field_exposures(raw_dir, prep, bands):
    """The L2 exposure catalogues of the prepared mosaics' program(s) in `bands`; raises if there are none."""
    from . import l2vet
    prefixes = sorted({i["name"].split("_")[0] for i in prep["infos"]})
    exps = [e for q in prefixes for e in l2vet.read_exposures(raw_dir, program_prefix=q) if e.filter_name in bands]
    if not exps:
        raise FileNotFoundError(f"no L2 exposure catalogues ({', '.join(q + '*_cat.parquet' for q in prefixes)}) for "
                                f"{', '.join(bands)} in {raw_dir}")
    return exps


# ---------------------------------------------------------------- mask geometry and usable area

def _geometry_worker(args):
    mosaic, fit_path, stars, centre, neighbours, step, very_bright, work = args
    fitted = json.loads(Path(fit_path).read_text())
    md = S.MosaicData(mosaic, planes=("data", "err", "weight"))
    shape = md.data.shape
    ys = np.arange(step // 2, shape[0], step)
    xs = np.arange(step // 2, shape[1], step)
    ny, nx = len(ys), len(xs)
    usable = md.usable[np.ix_(ys, xs)]
    owned_full = S.ownership_mask(lambda x, y: md.wcs.forward_transform(x, y), shape, centre,
                                  [{"centre": nb["centre"],
                                    "covers": S._coverage_test(nb["path"], nb["coverage"], nb["coarse"])}
                                   for nb in neighbours])
    owned = owned_full[np.ix_(ys, xs)]
    del owned_full
    distant = S.distant_spike_mask(shape, S.placed(md.wcs, very_bright), production_model(work),
                                   fitted["to_canonical"])[np.ix_(ys, xs)]
    fit_by_id = {f["star_id"]: f for f in fitted["fits"]}
    cells, sidx, dist = [], [], []
    table = []
    for k, s in enumerate(stars):
        f = fit_by_id.get(s["star_id"])
        ok = f is not None and f.get("fit") is not None
        x = f["x_fit"] if ok else s["x"]
        y = f["y_fit"] if ok else s["y"]
        r_old = float(S.old_mask_radius_arcsec(s["mag"]) / S.MOSAIC_SCALE_ARCSEC)
        table.append({"star_id": s["star_id"], "mag": float(s["mag"]), "r_old_px": r_old,
                      # r_in = inf keeps the old mask (area_for_rule), as star_trust_px does.
                      "r_in": float(f["r_in"]) if ok and not f.get("keep_old_mask") else np.inf, "fitted": bool(ok)})
        i0 = max(0, int(np.floor((y - r_old - step // 2) / step)))
        i1 = min(ny, int(np.ceil((y + r_old - step // 2) / step)) + 1)
        j0 = max(0, int(np.floor((x - r_old - step // 2) / step)))
        j1 = min(nx, int(np.ceil((x + r_old - step // 2) / step)) + 1)
        if i1 <= i0 or j1 <= j0:
            continue
        gi, gj = np.mgrid[i0:i1, j0:j1]
        d = np.hypot(xs[gj] - x, ys[gi] - y)
        inside = d <= r_old
        cells.append((gi * nx + gj)[inside])
        sidx.append(np.full(int(inside.sum()), k, np.int32))
        dist.append(d[inside].astype(np.float32))
    cells = np.concatenate(cells) if cells else np.zeros(0, np.int64)
    sidx = np.concatenate(sidx) if sidx else np.zeros(0, np.int32)
    dist = np.concatenate(dist) if dist else np.zeros(0, np.float32)
    order = np.lexsort((sidx, cells))  # by cell, then by star index (the products' zone_star rule)
    cells, sidx, dist = cells[order], sidx[order], dist[order]
    flat_usable = usable.ravel()
    flat_owned = owned.ravel()
    return {"mosaic": Path(mosaic).name, "step": step, "nx": nx, "ny": ny,
            "pair_cell": cells, "pair_star": sidx, "pair_dist": dist,
            "cell_usable": flat_usable[cells], "cell_owned": flat_owned[cells],
            "cell_distant_spike": distant.ravel()[cells], "stars": table}


def load_geometry(work):
    """All mosaics' geometry as flat arrays, with global star indices."""
    gdir = Path(work) / "geometry"
    star_ids, star_index = [], {}
    mags, r_old, r_in = [], [], []
    cell_off = 0
    pc, ps, pd, cu, co, cd = [], [], [], [], [], []
    for p in sorted(gdir.glob("*.npz")):
        z = np.load(p, allow_pickle=False)
        stars = json.loads(str(z["stars"]))
        gidx = []
        for s in stars:
            # A star in two mosaics has one r_in per mosaic: keep them separate (same id for clustering).
            gidx.append(len(mags))
            star_ids.append(s["star_id"])
            mags.append(s["mag"])
            r_old.append(s["r_old_px"])
            r_in.append(s["r_in"] if s["r_in"] is not None else np.inf)
        gidx = np.asarray(gidx, np.int64)
        cells = z["pair_cell"].astype(np.int64)
        pc.append(cells + cell_off)
        cell_off += int(z["nx"]) * int(z["ny"])
        ps.append(gidx[z["pair_star"]] if len(gidx) else z["pair_star"].astype(np.int64))
        pd.append(z["pair_dist"])
        cu.append(z["cell_usable"])
        co.append(z["cell_owned"])
        # Geometry written before the long spikes were flagged has no such cells.
        cd.append(z["cell_distant_spike"] if "cell_distant_spike" in z else np.zeros(len(cells), bool))
        step = int(z["step"])
    pc, ps, pd = np.concatenate(pc), np.concatenate(ps), np.concatenate(pd)
    cu, co = np.concatenate(cu), np.concatenate(co)
    first = np.r_[True, pc[1:] != pc[:-1]]
    starts = np.flatnonzero(first)
    return {"star_ids": np.asarray(star_ids), "mag": np.asarray(mags), "r_old": np.asarray(r_old),
            "r_in": np.asarray(r_in, float), "pair_cell": pc, "pair_star": ps, "pair_dist": pd,
            "pair_usable": cu, "pair_owned": co, "pair_distant_spike": np.concatenate(cd), "starts": starts, "step": step}


def area_for_rule(geo, rule):
    """Old-mask and newly usable area (arcmin^2, union over mosaics) and per-star attribution."""
    trust = np.where(np.isfinite(geo["r_in"]), S.trust_radius_px(geo["mag"], rule, np.where(
        np.isfinite(geo["r_in"]), geo["r_in"], 0.0)), geo["r_old"])
    rel_pair = geo["pair_dist"] >= trust[geo["pair_star"]]
    st = geo["starts"]
    released = np.logical_and.reduceat(rel_pair, st)
    if "pair_distant_spike" in geo:
        released = released & ~geo["pair_distant_spike"][st]
    good = geo["pair_usable"][st] & geo["pair_owned"][st]
    owner = geo["pair_star"][st]  # lowest star index of the mosaic covering the cell
    px_per_cell = geo["step"] ** 2
    to_arcmin2 = px_per_cell * (S.MOSAIC_SCALE_ARCSEC / 60.0) ** 2
    return {"old_masked_arcmin2": float(good.sum() * to_arcmin2),
            "new_arcmin2": float((good & released).sum() * to_arcmin2),
            "new_cells_owner": owner[good & released], "to_arcmin2": to_arcmin2}


def step_geometry(args, work, report, log=S._log):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    prep = S.prepare(args.raw, args.master, args.external, work, log=log)
    centres, neighbours = S.mosaic_neighbours(prep)
    gdir = Path(work) / "geometry"
    gdir.mkdir(parents=True, exist_ok=True)
    very_bright = S.very_bright_stars(prep, production_model(work))
    jobs = []
    for info in prep["infos"]:
        fit_path = Path(work) / "fits" / info["name"].replace(".asdf", ".json")
        out = gdir / info["name"].replace(".asdf", ".npz")
        if not fit_path.exists() or out.exists():
            continue
        _, stars = S._mosaic_stars(prep, info["name"])
        jobs.append(((info["path"], str(fit_path), stars, centres[info["name"]], neighbours[info["name"]],
                      GEOMETRY_STEP_PX, very_bright, str(work)), out))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_geometry_worker, j): o for j, o in jobs}
        for k, fut in enumerate(as_completed(futures)):
            res = fut.result()
            np.savez_compressed(futures[fut], **{k2: v for k2, v in res.items() if k2 not in ("stars", "mosaic")},
                                stars=json.dumps(S._jsonable(res["stars"])), mosaic=res["mosaic"])
            log(f"  geometry {k + 1}/{len(jobs)} {res['mosaic']}: {len(res['pair_cell'])} cell-star pairs")


# ---------------------------------------------------------------- bootstrap by star

def _relabel(results, fp, draw):
    """Copies of the drawn star results with unique ids (a star drawn twice counts twice)."""
    by_id = {r["star"]["star_id"]: r for r in results}
    fp_by = {}
    for f in fp:
        fp_by.setdefault(f["star_id"], []).append(f)
    out_r, out_fp = [], []
    for j, sid in enumerate(draw):
        new = f"{sid}#{j}"
        r = by_id[sid]
        out_r.append({**r, "star": {**r["star"], "star_id": new},
                      "rows": [{**x, "star_id": new} for x in r["rows"]]})
        out_fp += [{**f, "star_id": new} for f in fp_by.get(sid, [])]
    return out_r, out_fp


def completeness_table(stars, blanks):
    """Pooled completeness (subtracted) at the test magnitudes per radius fraction and sector."""
    test, cb = _test_mags_and_blank_completeness(blanks)
    out = {}
    for f in sorted(S.FRACTION_RINGS):
        for sp in ("on", "between"):
            v = [bool(x["found_sub"]) for r in stars for x in r["rows"]
                 if x["r_frac"] == f and x["spike"] == sp and float(x["mag"]) in test]
            out[f"{f}_{sp}"] = float(np.mean(v)) if v else None
    out["blank"] = cb
    return out


def product_detections(work, master_path):
    """New-zone, owned residual detections from the products, with master_l3 membership."""
    det = S._table_read(Path(work) / "residual_detections.parquet")
    sel = (det["zone"] == "new") & np.asarray(det["owned"], bool)
    new = S._subset(det, sel)
    master = S.load_master(master_path)
    im, _ = S._match_sky(new["ra"], new["dec"], master["ra"], master["dec"], S.SPIKES["match_radius_arcsec"])
    new["in_master"] = im >= 0
    return new


EDGE_PX = 10.0  # sources cut by a mask edge have their centres within about this distance of it (Fornax A)


def product_zones(shape, usable, owned, stars, fits, rule, model_radius, distant=None, min_edge_px=0.0):
    """Star index of every owned, valid product pixel in the new zones and in the control ring (else -1).

    The same masks as spikes._products_worker: no data, trust discs, fit cores and pixels beyond the
    model or on a very bright star's distant spike (`distant`) are invalid. The control ring is 1.0-1.2 x r_old around a star, outside every old mask. Pixels
    in several stars' zones go to the first star, as the products attribute detections.
    """
    valid = np.array(usable, bool) if distant is None else np.asarray(usable, bool) & ~distant
    old = np.full(shape, -1, np.int32)
    ring = np.full(shape, -1, np.int32)
    lo, hi = S.FRACTION_RINGS[1.0]
    for f in fits:
        if not f.get("fit"):
            continue
        x, y, r = f["x_fit"], f["y_fit"], f["r_sub"]
        y0, y1, x0, x1 = S._cut(shape, x, y, r)
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        rr = np.hypot(xx - x, yy - y)
        bad = rr < f["r_in"]
        if f.get("beyond_model"):
            bad |= rr > model_radius - 5
        valid[y0:y1, x0:x1] &= ~bad
    fit_by_id = {f["star_id"]: f for f in fits}
    for k, s in enumerate(stars):
        f = fit_by_id.get(s["star_id"])
        ok = f is not None and f.get("fit") is not None
        x, y = (f["x_fit"], f["y_fit"]) if ok else (s["x"], s["y"])
        r_old = float(S.old_mask_radius_arcsec(s["mag"]) / S.MOSAIC_SCALE_ARCSEC)
        r_t = S.star_trust_px(s, f, rule)
        y0, y1, x0, x1 = S._cut(shape, x, y, hi * r_old + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        sl = (slice(y0, y1), slice(x0, x1))
        old[sl][(d2 <= r_old ** 2) & (old[sl] < 0)] = k
        valid[sl] &= ~(d2 <= r_t ** 2)
        ring[sl][(d2 >= (lo * r_old) ** 2) & (d2 < (hi * r_old) ** 2) & (ring[sl] < 0)] = k
    good = valid & owned
    if min_edge_px > 0:
        from scipy.ndimage import distance_transform_edt
        good &= distance_transform_edt(valid) >= min_edge_px
    return np.where(good, old, -1), np.where(good & (old < 0), ring, -1)


AREA_COUNTS = ("new_px", "ring_px", "ring_non_master", "new_px_inner", "ring_px_inner", "ring_non_master_inner")


def edge_effect(det, in_master, areas, near_px=EDGE_PX, n_boot=1000, seed=20261212):
    """Uncatalogued detections near and away from mask edges in the new zones, and the density against the
    control ring with and without the sky within `near_px` of an edge (the same cut for both areas). The 95%
    ranges resample stars."""
    zone = (np.asarray(det["zone"]) == "new") & np.asarray(det["owned"], bool)
    new, edge, touch = zone & ~np.asarray(in_master, bool), np.asarray(det["edge_px"], float), np.asarray(det["touches_edge"], bool)
    groups = {f"within_{near_px:g}_px": edge < near_px, f"beyond_{near_px:g}_px": edge >= near_px,
              "touching_an_edge": touch, "not_touching": ~touch}
    out = {"groups": {g: {"detections": int((zone & m).sum()), "uncatalogued": int((new & m).sum()),
                          "share": float((new & m).sum() / max((zone & m).sum(), 1))} for g, m in groups.items()}}
    ids = sorted(areas["stars"])
    to_a = (S.MOSAIC_SCALE_ARCSEC / 60.0) ** 2
    star = np.asarray(det["star_id"]).astype(str)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    for name, keep, tail in (("all", new, ""), ("away_from_edges", new & (edge >= near_px), "_inner")):
        found, count = np.unique(star[keep], return_counts=True)
        per_star = dict(zip(found.tolist(), count.tolist()))
        n = np.array([per_star.get(s, 0) for s in ids], float)
        a, ring, m = (np.array([areas["stars"][s][q + tail] for s in ids], float) for q in ("new_px", "ring_px", "ring_non_master"))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = lambda k: (n[k].sum(-1) / a[k].sum(-1)) / (m[k].sum(-1) / ring[k].sum(-1))
            boot = ratio(draws)
            out[name] = {"new_arcmin2": a.sum() * to_a, "control_arcmin2": ring.sum() * to_a, "uncatalogued": int(n.sum()),
                         "density_new": n.sum() / (a.sum() * to_a), "density_control": m.sum() / (ring.sum() * to_a),
                         "ratio": float(ratio(np.arange(len(ids)))),
                         "ratio_ci95": [float(v) for v in np.nanpercentile(boot[np.isfinite(boot)], [2.5, 97.5])]}
    return out


def _product_area_worker(args):
    mosaic, fit_path, stars, centre, neighbours, rule, work, very_bright, det_x, det_y = args
    md = S.MosaicData(mosaic, planes=("data", "err", "weight"))
    shape = md.data.shape
    owned = S.ownership_mask(lambda x, y: md.wcs.forward_transform(x, y), shape, centre,
                             [{"centre": nb["centre"], "covers": S._coverage_test(nb["path"], nb["coverage"], nb["coarse"])}
                              for nb in neighbours])
    fitted, psf = json.loads(Path(fit_path).read_text()), production_model(work)
    distant = S.distant_spike_mask(shape, S.placed(md.wcs, very_bright), psf, fitted["to_canonical"])
    new, ring = product_zones(shape, md.usable, owned, stars, fitted["fits"], rule, psf.radius, distant)
    inner_new, inner_ring = product_zones(shape, md.usable, owned, stars, fitted["fits"], rule, psf.radius, distant,
                                          min_edge_px=EDGE_PX)
    n = len(stars)
    xi = np.clip(np.round(det_x).astype(int), 0, shape[1] - 1)
    yi = np.clip(np.round(det_y).astype(int), 0, shape[0] - 1)
    at, inner_at = ring[yi, xi], inner_ring[yi, xi]
    return {"mosaic": Path(mosaic).name, "star_id": [s["star_id"] for s in stars],
            "new_px": np.bincount(new[new >= 0], minlength=n).tolist(),
            "ring_px": np.bincount(ring[ring >= 0], minlength=n).tolist(),
            "ring_non_master": np.bincount(at[at >= 0], minlength=n).tolist(),
            "new_px_inner": np.bincount(inner_new[inner_new >= 0], minlength=n).tolist(),
            "ring_px_inner": np.bincount(inner_ring[inner_ring >= 0], minlength=n).tolist(),
            "ring_non_master_inner": np.bincount(inner_at[inner_at >= 0], minlength=n).tolist()}


def product_areas(args, work, log=S._log):
    """Per star: the products' owned valid pixels in the new zones and the control ring, and the ring's
    non-master product detections. Cached; checked against the areas recorded in products.json."""
    from concurrent.futures import ProcessPoolExecutor
    work = Path(work)
    digest = S.sha256(work / "products.json")
    cache = work / "product_areas.json"
    if cache.exists():
        old = json.loads(cache.read_text())
        if old["products_sha256"] == digest:
            return old
    prep = S.prepare(args.raw, args.master, args.external, work, log=log)
    centres, neighbours = S.mosaic_neighbours(prep)
    rule = json.loads((work / "validation.json").read_text())["rule"]
    very_bright = S.very_bright_stars(prep, production_model(work))
    det = S._table_read(work / "residual_detections.parquet")
    master = S.load_master(args.master)
    im, _ = S._match_sky(det["ra"], det["dec"], master["ra"], master["dec"], S.SPIKES["match_radius_arcsec"])
    nm = (im < 0) & np.asarray(det["owned"], bool)
    recorded = {m["mosaic"]: m["area"]["new_px_owned"] for m in json.loads((work / "products.json").read_text())["mosaics"]}
    jobs = []
    for info in prep["infos"]:
        if info["name"] not in recorded:
            continue
        sel = nm & (det["mosaic"] == info["name"])
        _, stars = S._mosaic_stars(prep, info["name"])
        jobs.append((info["path"], str(work / "fits" / info["name"].replace(".asdf", ".json")), stars,
                     centres[info["name"]], neighbours[info["name"]], rule, str(work), very_bright, det["x"][sel], det["y"][sel]))
    stars = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_product_area_worker, jobs):
            if sum(res["new_px"]) != recorded[res["mosaic"]]:
                raise RuntimeError(f"{res['mosaic']}: rebuilt new-zone area {sum(res['new_px'])} px differs from the "
                                   f"products' {recorded[res['mosaic']]} px")
            for k, sid in enumerate(res["star_id"]):
                t = stars.setdefault(sid, {q: 0 for q in AREA_COUNTS})
                for q in t:
                    t[q] += res[q][k]
    log(f"product areas: {len(jobs)} mosaics match products.json")
    out = {"products_sha256": digest, "stars": stars}
    cache.write_text(json.dumps(out))
    return out


def product_density_counts(new_det, areas):
    """Per-star arrays for the product densities: non-master detections (all, off spike) in the new
    zones, their valid area, and the same for the control ring (areas in arcmin^2)."""
    ids = sorted(areas["stars"])
    pos = {s: k for k, s in enumerate(ids)}
    to_a = (S.MOSAIC_SCALE_ARCSEC / 60.0) ** 2
    n_all, n_off = np.zeros(len(ids)), np.zeros(len(ids))
    nm = ~np.asarray(new_det["in_master"], bool)
    off = np.abs(np.asarray(new_det["dtheta_spike"], float)) >= 2.0
    for s, o in zip(np.asarray(new_det["star_id"]).astype(str)[nm], off[nm]):
        n_all[pos[s]] += 1
        n_off[pos[s]] += o
    col = {q: np.array([areas["stars"][s][q] for s in ids], float) for q in ("new_px", "ring_px", "ring_non_master")}
    return {"n_all": n_all, "n_off": n_off, "new_area": col["new_px"] * to_a, "ring_area": col["ring_px"] * to_a,
            "n_ring": col["ring_non_master"]}


def product_densities(c, draw=slice(None)):
    """Non-master product detections per arcmin^2 of valid product area, for a (re)sample of stars."""
    new, ring = c["new_area"][draw].sum(), c["ring_area"][draw].sum()
    d = {"density_new": c["n_all"][draw].sum() / new if new else np.nan,
         "density_new_off_spike": c["n_off"][draw].sum() / (new * OFF_SPIKE_FRACTION) if new else np.nan,
         "density_control_products": c["n_ring"][draw].sum() / ring if ring else np.nan}
    ctrl = d["density_control_products"]
    d["density_ratio_new_to_control"] = d["density_new"] / ctrl if ctrl and np.isfinite(ctrl) else np.nan
    return d


def bootstrap(data, geo, counts, *, n_boot=500, seed=20261211, log=S._log):
    """Resample stars (and blank fields) with replacement; recompute the statistics each time.

    counts: product_density_counts, or None when the products were not made with this validation's
    rule (their new zones then differ from the rule's, so no product densities are given). Product
    densities divide product detections by the products' own valid area; the geometry areas are used
    only for the rule's released area.
    """
    rng = np.random.default_rng(seed)
    stars, blanks, fp = data["stars"], data["blanks"], data["fp"]
    ids = [r["star"]["star_id"] for r in stars]
    bids = [r["star"]["star_id"] for r in blanks]
    blank_by = {r["star"]["star_id"]: r for r in blanks}
    full_rule, _, _ = derive(stars, blanks, fp)
    area_full = area_for_rule(geo, full_rule)
    n_prod = len(counts["new_area"]) if counts is not None else 0
    dens_keys = ("density_new", "density_new_off_spike", "density_control_products", "density_ratio_new_to_control")
    rec = {"trust_fraction": [], "area_new": [], "area_old": [], "density_control": [], "completeness": [],
           **{k: [] for k in dens_keys}}
    for b in range(n_boot):
        draw = list(rng.choice(ids, len(ids), replace=True))
        bdraw = list(rng.choice(bids, len(bids), replace=True))
        rs, fps = _relabel(stars, fp, draw)
        bl, bfp = _relabel(blanks, fp, bdraw)
        rule, _, _ = derive(rs, bl, fps + bfp)
        # A resample can have a different number of magnitude bins: read its rule at the full rule's magnitudes.
        rec["trust_fraction"].append(np.interp(full_rule["mag"], rule["mag"], rule["fraction"]))
        a = area_for_rule(geo, rule)
        rec["area_new"].append(a["new_arcmin2"])
        rec["area_old"].append(a["old_masked_arcmin2"])
        rec["density_control"].append(_reference_density(rs, fps)[0] / (S.MOSAIC_SCALE_ARCSEC / 60.0) ** 2)
        rec["completeness"].append(completeness_table(rs, bl))
        if counts is not None:
            for k, v in product_densities(counts, rng.integers(0, n_prod, n_prod)).items():
                rec[k].append(v)
        if (b + 1) % 50 == 0:
            log(f"  bootstrap {b + 1}/{n_boot}")
    dens = product_densities(counts) if counts is not None else dict.fromkeys(dens_keys)
    point = {"trust_fraction": full_rule["fraction"], "rule_mag": full_rule["mag"],
             "area_new": area_full["new_arcmin2"], "area_old": area_full["old_masked_arcmin2"],
             **dens, "area_new_products": float(counts["new_area"].sum()) if counts is not None else None,
             "density_control": _reference_density(stars, fp)[0] / (S.MOSAIC_SCALE_ARCSEC / 60.0) ** 2,
             "completeness": completeness_table(stars, blanks)}

    def ci(v):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None

    tf = np.asarray(rec["trust_fraction"], float)
    comp_keys = list(rec["completeness"][0])
    out = {"n_boot": n_boot, "seed": seed, "n_stars": len(ids), "n_blank_fields": len(bids),
           "n_product_stars": n_prod, "point": point,
           "ci95": {"trust_fraction": [ci(tf[:, k]) for k in range(tf.shape[1])],
                    "area_new": ci(rec["area_new"]), "area_old": ci(rec["area_old"]),
                    **{k: ci(rec[k]) for k in dens_keys},
                    "density_control": ci(rec["density_control"]),
                    "completeness": {k: ci([c[k] for c in rec["completeness"] if c[k] is not None])
                                     for k in comp_keys}},
           "note": "Stars and blank fields are resampled with replacement (validation sample) for the rule, "
                   "completeness, control-ring density and area; the product-level densities resample the "
                   "product stars (detections and valid product area attributed to the star that owns the zone). "
                   "density_control is the validation crops' ring; density_control_products is the same ring "
                   "in the products, outside every old mask."}
    return out


def step_stats(args, work, report, log=S._log):
    """Independent trust-radius test and star bootstrap for the dense and (if present) sparse runs."""
    work = Path(work)
    out = {}
    geo = load_geometry(work)
    counts = product_density_counts(product_detections(work, args.master), product_areas(args, work, log=log))
    for tag in ("", "_sparse"):
        if not (work / f"validation{tag}.json").exists():
            continue
        data = load_validation(work, tag)
        name = tag.strip("_") or "dense"
        log(f"stats: {name}: {len(data['stars'])} stars, {len(data['blanks'])} blank fields")
        ind = independent_test(data)
        # The products were made with the dense validation's rule: product densities only for that one.
        boot = bootstrap(data, geo, counts if name == "dense" else None,
                         n_boot=getattr(args, "n_boot", 500), log=log)
        out[name] = {"independent": ind, "bootstrap": boot}
    out["area_check"] = _area_check(work, geo)
    det, master = S._table_read(work / "residual_detections.parquet"), S.load_master(args.master)
    im, _ = S._match_sky(det["ra"], det["dec"], master["ra"], master["dec"], S.SPIKES["match_radius_arcsec"])
    out["edge_effect"] = edge_effect(det, im >= 0, product_areas(args, work, log=log))
    (work / "stats.json").write_text(json.dumps(S._jsonable(out), indent=1))
    return out


def _area_check(work, geo):
    """The geometry area for the rule in validation.json against the products' owned areas."""
    rule = json.loads((Path(work) / "validation.json").read_text())["rule"]
    a = area_for_rule(geo, rule)
    prod = json.loads((Path(work) / "products.json").read_text())["mosaics"]
    scale = (S.MOSAIC_SCALE_ARCSEC / 60.0) ** 2
    new = sum(m["area"].get("new_px_owned", 0) for m in prod) * scale
    old = sum(m["area"].get("old_masked_px_owned", 0) for m in prod) * scale
    return {"geometry_new_arcmin2": a["new_arcmin2"], "products_new_arcmin2": new,
            "geometry_old_arcmin2": a["old_masked_arcmin2"], "products_old_arcmin2": old}


# ---------------------------------------------------------------- light of the residual detections in other bands

LIGHT = {"bands": ("F158", "F146", "F213"), "aperture_arcsec": 0.2, "annulus_arcsec": (0.6, 1.0),
          "margin_arcsec": 3.0, "confirm_snr": 3.0, "random_min_spike_deg": 3.0, "seed": 20261211,
          "note": "Forced aperture photometry in every covering L2 _cal exposure. F146 and F213 are separate "
                  "exposures, so their noise is independent of the F158 L3 detection; F158 L2 checks that "
                  "the detection is not a single-exposure artefact. A small annulus follows the stellar halo."}


def match_in_log_snr(test_snr, pool_snr):
    """For each test S/N, the nearest unused pool entry in log S/N (indices into the pool). An empty or
    exhausted pool gives no (more) matches; confirmed_light_estimate then reports the fraction as unavailable."""
    pool = np.log10(np.maximum(np.asarray(pool_snr, float), 1e-3))
    used = np.zeros(len(pool), bool)
    out = []
    for v in np.asarray(test_snr, float):
        if used.all():
            break
        d = np.abs(pool - np.log10(max(v, 1e-3)))
        d[used] = np.inf
        j = int(np.argmin(d))
        if np.isfinite(d[j]):
            used[j] = True
            out.append(j)
    return out


def production_model(work):
    """The model the products were made and classified with: STPSF plus correction.json (and its stack)."""
    work = Path(work)
    return S.load_model(work / "stpsf_f158_wfi07.npz", json.loads((work / "correction.json").read_text()))


def random_angle(directions, dtheta, rng):
    """A position angle (rad) within `dtheta` degrees (at least 0.2) of a randomly chosen spike direction."""
    return np.radians(rng.choice(directions) + rng.uniform(-1, 1) * max(dtheta, 0.2))


def _light_targets(work, master_path, prep, rng):
    """Test (non-master), real (master, matched in S/N), blank-sky and random-position target sets.

    Spike directions come from each star's production model, the one that gave the detections their
    `dtheta_spike`: random controls then sit at the same offsets from the true crest.
    """
    det = S._table_read(Path(work) / "residual_detections.parquet")
    master = S.load_master(master_path)
    im, _ = S._match_sky(det["ra"], det["dec"], master["ra"], master["dec"], S.SPIKES["match_radius_arcsec"])
    owned = np.asarray(det["owned"], bool)
    new = (det["zone"] == "new") & owned
    blank = (det["zone"] == "blank") & owned
    snr = np.asarray(det["peak_snr"], float)
    dth = np.asarray(det["dtheta_spike"], float)
    sid = np.asarray(det["star_id"]).astype(str)
    test = np.flatnonzero(new & (im < 0))
    real_pool = np.flatnonzero(new & (im >= 0))
    real = [real_pool[j] for j in match_in_log_snr(snr[test], snr[real_pool])]
    bl_pool = np.flatnonzero(blank & (im < 0))
    bl = rng.choice(bl_pool, min(len(test), len(bl_pool)), replace=False)

    def rows(idx, kind):
        return [{"key": f"{kind}:{k}", "set": kind, "ra": float(det["ra"][k]), "dec": float(det["dec"][k]),
                 "star_id": sid[k], "peak_snr": float(snr[k]), "dtheta_spike": float(dth[k]),
                 "r_px": float(det["r_px"][k]) if np.isfinite(det["r_px"][k]) else None} for k in idx]

    out = rows(test, "test") + rows(real, "real") + rows(bl, "blank")
    # Star geometry: canonical offsets from the star's catalogue position.
    targets = {t["star_id"]: t for t in prep["targets"]}
    infos = {i["name"]: i for i in prep["infos"]}
    psf = production_model(work)
    frames = {}

    def frame(name):
        if name not in frames:
            fit = json.loads((Path(work) / "fits" / name.replace(".asdf", ".json")).read_text())
            frames[name] = np.asarray(fit["to_canonical"])
        return frames[name]

    from scipy.spatial import cKDTree
    from .catalogs import unit_vectors
    tree = cKDTree(unit_vectors(np.r_[master["ra"], det["ra"]], np.r_[master["dec"], det["dec"]]))
    one_arcsec = np.radians(1 / 3600)

    def sky_at(k, cx, cy):
        info = infos[det["mosaic"][k]]
        t = targets[sid[k]]
        x0, y0 = S.star_pixels(info["wcs"], [t["ra"]], [t["dec"]])
        dx, dy = np.linalg.solve(frame(info["name"]), np.array([cx, cy]))
        ra, dec = info["wcs"].forward_transform(float(x0[0]) + dx, float(y0[0]) + dy)
        return float(ra), float(dec)

    def offset_of(k):
        info = infos[det["mosaic"][k]]
        t = targets[sid[k]]
        x0, y0 = S.star_pixels(info["wcs"], [t["ra"]], [t["dec"]])
        return frame(info["name"]) @ np.array([det["x"][k] - float(x0[0]), det["y"][k] - float(y0[0])])

    def mirror(entry, k, cx, cy):
        # The point mirror through the star (same radius, opposite side): for a symmetric PSF it has
        # the same halo and, on a spike, the same spike light, so (target - mirror) cancels both in
        # the unsubtracted L2 exposures.
        ra, dec = sky_at(k, -cx, -cy)
        return dict(entry, key=entry["key"] + "~m", set=entry["set"] + "_mirror", ra=ra, dec=dec, mirror_of=entry["key"])

    extra = []
    by_key = {t["key"]: t for t in out}
    for kind, idx in (("test", test), ("real", real)):
        for k in idx:
            if sid[k] not in targets or det["mosaic"][k] not in infos:
                continue
            cx, cy = offset_of(k)
            extra.append(mirror(by_key[f"{kind}:{k}"], k, cx, cy))
    # Random positions: for each test detection, the same star and radius at a random position angle
    # in the same class (on a spike: within the detection's angle of a spike axis; off: >= 3 deg),
    # with no master source or residual detection within 1", plus the mirror of that position.
    for k in sorted(test, key=lambda q: (str(det["mosaic"][q]), sid[q], q)):
        if sid[k] not in targets or not np.isfinite(det["r_px"][k]):
            continue
        cx0, cy0 = offset_of(k)
        r = float(np.hypot(cx0, cy0))
        on = dth[k] < 2.0
        if hasattr(psf, "bind") and psf.mosaic != det["mosaic"][k]:
            psf.bind(det["mosaic"][k])
        star = {"star_id": sid[k]}
        dirs = np.asarray(S.star_spike_directions(psf, star, r), float)
        for _ in range(300):
            if on:
                a = random_angle(dirs, dth[k], rng)
            else:
                a = rng.uniform(0, 2 * np.pi)
            cx, cy = r * np.cos(a), r * np.sin(a)
            dt = float(S.angle_to_spike(psf, np.array([cx]), np.array([cy]), star)[0])
            if (on and dt >= 2.0) or (not on and dt < LIGHT["random_min_spike_deg"]):
                continue
            ra, dec = sky_at(k, cx, cy)
            if tree.query_ball_point(unit_vectors([ra], [dec])[0], one_arcsec):
                continue
            e = {"key": f"random:{k}", "set": "random", "ra": ra, "dec": dec, "star_id": sid[k], "peak_snr": np.nan,
                 "dtheta_spike": dt, "r_px": r}
            extra += [e, mirror(e, k, cx, cy)]
            break
    return out + extra


def _light_worker(args):
    from . import l2vet
    cal_path, targets = args
    return [dict(r, exposure=Path(cal_path).name) for r in l2vet.forced_photometry_cal(
        cal_path, targets, radius_arcsec=LIGHT["aperture_arcsec"], annulus_arcsec=LIGHT["annulus_arcsec"])]


def combine_exposures(rows):
    """Inverse-variance mean flux per target and band over usable exposures, with S/N and chi2."""
    out = {}
    for r in rows:
        if r.get("status") != "ok" or r.get("dq_unusable", 0) or not np.isfinite(r.get("flux_err_njy", np.nan)) \
                or r["flux_err_njy"] <= 0:
            continue
        out.setdefault((r["lead"], r["band"]), []).append((r["flux_njy"], r["flux_err_njy"]))
    res = {}
    for key, v in out.items():
        f = np.array([a for a, _ in v])
        e = np.array([b for _, b in v])
        w = 1 / e ** 2
        mean = float(np.sum(w * f) / np.sum(w))
        err = float(1 / np.sqrt(np.sum(w)))
        chi2 = float(np.sum(w * (f - mean) ** 2) / max(len(f) - 1, 1))
        res[key] = {"flux": mean, "err": err, "snr": mean / err, "n": len(f), "chi2r": chi2,
                    "n_pos3": int(np.sum(f / e > 3))}
    return res


def confirmed_light_estimate(targets, combined, *, confirm_snr=3.0, n_boot=1000, seed=20261211, spike_split_deg=2.0,
                    differential=True):
    """Fraction of the test detections whose light is confirmed in another band (chance-corrected).

    This is NOT a purity. Diffraction spikes, star rays and galaxy haloes are seen in every band, and the
    random positions do not sample them, so they count as confirmed. In Fornax A it gave 0.94 where a look
    at each detection found 0.74 real (newzone.summarise measures that fraction).

    confirmed = Stouffer S/N of F146 and F213 (whichever are measured) >= confirm_snr. With c_X the
    rate at random positions (chance), c_R the rate for real master_l3 sources of matched F158 S/N,
    and c_T the rate for the test detections, the fraction is (c_T - c_X) / (c_R - c_X). 95% intervals come
    from resampling stars (clusters), separately for each set.
    """
    rng = np.random.default_rng(seed)
    keys = {t["key"] for t in targets}

    def stat(t, differential):
        s = []
        for b in ("F146", "F213"):
            c = combined.get((t["key"], b))
            if c is None:
                continue
            if differential:
                m = combined.get((t["key"] + "~m", b))
                if m is None:
                    continue
                s.append((c["flux"] - m["flux"]) / np.hypot(c["err"], m["err"]))
            else:
                s.append(c["snr"])
        return float(np.sum(s) / np.sqrt(len(s))) if s else None

    targets = [t for t in targets if "mirror_of" not in t]
    for t in targets:
        # Star-zone targets use the mirror difference when the mirror was measured; blank-sky targets
        # (no star) use the plain S/N.
        has_mirror = (t["key"] + "~m") in keys
        v = stat(t, has_mirror and differential)
        t["confirm_stat"] = v
        t["confirmed"] = None if v is None else bool(v >= confirm_snr)
    on = lambda t: t["dtheta_spike"] < spike_split_deg  # noqa: E731
    groups = {"test_off_spike": [t for t in targets if t["set"] == "test" and not on(t)],
              "test_on_spike": [t for t in targets if t["set"] == "test" and on(t)],
              "test_all": [t for t in targets if t["set"] == "test"],
              "real": [t for t in targets if t["set"] == "real"],
              "blank": [t for t in targets if t["set"] == "blank"],
              "random_off_spike": [t for t in targets if t["set"] == "random" and not on(t)],
              "random_on_spike": [t for t in targets if t["set"] == "random" and on(t)]}
    chance = {"test_off_spike": "random_off_spike", "test_on_spike": "random_on_spike", "blank": "random_off_spike"}

    def rate(ts):
        v = [t["confirmed"] for t in ts if t["confirmed"] is not None]
        return (float(np.mean(v)) if v else np.nan), len(v)

    def by_star(ts):
        # Clusters: the star (blank-sky detections, which have none, are their own clusters).
        d = {}
        for t in ts:
            if t["confirmed"] is not None:
                sid = t["star_id"] if isinstance(t["star_id"], str) and t["star_id"] not in ("", "nan", "None") \
                    else t["key"]
                d.setdefault(sid, []).append(t["confirmed"])
        return list(d.values())

    point = {g: dict(zip(("rate", "n"), rate(ts))) for g, ts in groups.items()}
    clusters = {g: by_star(ts) for g, ts in groups.items()}

    def draw(g):
        c = clusters[g]
        if not c:
            return np.nan
        pick = rng.integers(0, len(c), len(c))
        v = [x for i in pick for x in c[i]]
        return float(np.mean(v))

    def calibrated(ct, cr, cx):
        return (ct - cx) / (cr - cx) if np.isfinite(cr - cx) and cr - cx > 0 else np.nan

    n_on = len(groups["test_on_spike"])
    n_off = len(groups["test_off_spike"])

    def fractions(r):
        p = {g: calibrated(r[g], r["real"], r[chance[g]]) for g in chance}
        # All test detections: the on/off fractions weighted by their numbers.
        # A populated class without a calibrated fraction leaves the overall one undefined (not the
        # other class's value).
        parts = [(p[g], n) for g, n in (("test_on_spike", n_on), ("test_off_spike", n_off)) if n]
        p["test_all"] = (sum(v * n for v, n in parts) / sum(n for _, n in parts)
                         if parts and all(np.isfinite(v) for v, _ in parts) else np.nan)
        return p

    boot = {g: [] for g in ("test_off_spike", "test_on_spike", "test_all", "blank")}
    rates_b = {g: [] for g in groups}
    for _ in range(n_boot):
        r = {g: draw(g) for g in groups}
        for g in groups:
            rates_b[g].append(r[g])
        p = fractions(r)
        for g in boot:
            boot[g].append(p[g])

    def ci(v, max_undefined=0.025):
        # Percentiles of the defined draws; no interval when more than 2.5% of the draws are undefined,
        # since dropping them would bias the bounds.
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        if not ok.any() or (1 - ok.mean()) > max_undefined:
            return None
        return [float(np.percentile(v[ok], 2.5)), float(np.percentile(v[ok], 97.5))]

    p0 = fractions({g: point[g]["rate"] for g in groups})
    out = {"confirm_snr": confirm_snr, "rates": point,
           "rates_ci95": {g: ci(v) for g, v in rates_b.items()},
           "confirmed_light": {g: (float(v) if np.isfinite(v) else None) for g, v in p0.items()},
           "confirmed_light_ci95": {g: ci(v) for g, v in boot.items()},
           "confirmed_light_undefined_draws": {g: int(np.sum(~np.isfinite(np.asarray(v, float)))) for g, v in boot.items()},
           "n_boot": n_boot, "differential": differential, "chance_reference": chance}
    return out


def step_confirmed_light(args, work, report, log=S._log):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from . import l2vet
    work = Path(work)
    prep = S.prepare(args.raw, args.master, args.external, work, log=log)
    rng = np.random.default_rng(LIGHT["seed"])
    targets = _light_targets(work, args.master, prep, rng)
    log(f"targets: " + ", ".join(f"{k} {sum(1 for t in targets if t['set'] == k)}"
                                        for k in ("test", "real", "blank", "random")))
    exps = field_exposures(args.raw, prep, LIGHT["bands"])
    jobs = []
    for e in exps:
        cal = Path(args.raw) / f"{e.name}_cal.asdf"
        if not cal.exists():
            continue
        inside = [t for t in targets if l2vet.inside_polygon(e.polygon, t["ra"], t["dec"], LIGHT["margin_arcsec"])]
        if inside:
            jobs.append((str(cal), inside, e.filter_name))
    if not any(band in ("F146", "F213") for _, _, band in jobs):
        raise FileNotFoundError(f"this step needs F146 or F213 _cal exposures covering the detections; none of the "
                                f"{len(exps)} catalogued exposures has one in {args.raw}")
    log(f"forced photometry: {len(jobs)} exposures")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_light_worker, (c, ts)): band for c, ts, band in jobs}
        for k, fut in enumerate(as_completed(futures)):
            rows += [dict(r, band=futures[fut]) for r in fut.result()]
            if (k + 1) % 25 == 0:
                log(f"  {k + 1}/{len(jobs)} exposures")
    combined = combine_exposures(rows)
    est = confirmed_light_estimate(targets, combined)
    S._table_write(rows, work / "confirmed_light_photometry.parquet")
    S._table_write([t | {f"{b}_{q}": combined.get((t["key"], b), {}).get(q) for b in LIGHT["bands"]
                         for q in ("flux", "err", "snr", "n", "chi2r")} for t in targets], work / "confirmed_light_targets.parquet")
    out = {"settings": LIGHT, "estimate": est, "n_exposures": len(jobs)}
    (work / "confirmed_light.json").write_text(json.dumps(S._jsonable(out), indent=1))
    log(f"light confirmed in another band: {json.dumps(S._jsonable(est['confirmed_light']))}")
    return out


# ---------------------------------------------------------------- detector-dependent STPSF baseline

BASELINE = {"grid_xy": (682, 2044, 3406), "part": "inner", "inner_core_taper_px": (25, 40),
            "note": "Per hold-out star: the STPSF inner ePSF of every covering F158 exposure, computed for that "
                    "exposure's detector at the nearest of 3x3 detector positions, rotated into the canonical "
                    "frame with that exposure's own GWCS Jacobian and pixfrac=1 drizzle footprint "
                    "(optical_to_canonical), averaged with exposure-time weights. Beyond the inner/outer blend "
                    "(200-240 px) the WFI07 outer STPSF is kept: the spikes there come from the common pupil."}


def _stpsf_job(args):
    import copy
    det, gx, gy, reference, out = args
    cfg = copy.deepcopy(S.SPIKES["stpsf"])
    cfg["detector"], cfg["detector_xy"] = det, [gx, gy]
    over, prov = S.stpsf_optical(cfg, BASELINE["part"], reference)
    np.savez_compressed(out, overdist=over, provenance=json.dumps(S._jsonable(prov)))
    return out


def detector_models(base, inner_sky, roll, corr=None, provenance=None):
    """The detector-dependent model, for evaluation in `base`'s reference-roll frame.

    `inner_sky` is the exposure-weighted inner grid with every member stamp placed by its own exposure
    Jacobian: it is at the true sky orientation and already averages the exposure rolls. The mosaic's
    canonical offsets (md.to_canonical(reference_pa_v3=...)) are the sky offsets turned by -roll, roll =
    mosaic mean PA_V3 - reference PA_V3. So the model is built in the sky frame (the WFI07 outer grid
    and the correction turned by +roll, from the reference frame they were made in) and wrapped so that
    the common frame turn cancels; it ignores set_rolls. Returns (plain, corrected-or-None).
    """
    import dataclasses
    sky = dataclasses.replace(base, inner=inner_sky, outer=S.turned_grid(base, "outer", roll), _coeffs={},
                              provenance=dict(base.provenance, **(provenance or {}), sky_roll_deg=roll))
    plain = S.RotatedPSF(sky, -roll, fixed_rolls=True)
    corrected = (S.RotatedPSF(sky.with_correction(S.rotate_correction(corr, roll)), -roll, fixed_rolls=True)
                 if corr else None)
    return plain, corrected


def _baseline_worker(args):
    import dataclasses
    mosaic, stars, others, psf_path, corr_a, stack_a, master_path, ref_pa, members, want = args
    base = S.SkyPSF.load(psf_path)
    combined = base.with_correction(corr_a)
    with np.load(stack_a) as z:
        hybrid = S.EmpiricalPSF(z["mean"], combined, tuple(S.SPIKES["hybrid_taper_px"]))
    md = S.MosaicData(mosaic)
    master = S.load_master(master_path)
    sources = S.catalogue_sources(master, md)
    to_can = md.to_canonical(reference_pa_v3=ref_pa)
    offsets = md.roll_offsets()
    roll = S.roll_summary(md.meta_exposures)["pa_v3_mean"] - ref_pa
    cfg = S.SPIKES["stpsf"]["inner"]
    cache = {}
    out = []
    for star in stars:
        mem = members.get(star["star_id"], [])
        if not mem:
            continue
        acc, wsum = 0.0, 0.0
        for m in mem:
            if m["stpsf"] not in cache:
                with np.load(m["stpsf"]) as z:
                    cache[m["stpsf"]] = np.array(z["overdist"])
            g = S.optical_to_canonical(cache[m["stpsf"]], cfg["oversample"], np.asarray(m["det_to_can"]),
                                       cfg["out_oversample"], cfg["radius_mosaic_px"])
            acc = acc + m["weight"] * g
            wsum += m["weight"]
        det_model, det_corr = detector_models(base, acc / wsum, roll, corr_a, {"baseline_members": mem})
        # Combined models: the half-A empirical stack in the core (reference frame, as in the hybrid),
        # tapered (120-180 px) into the detector-dependent STPSF, without and with the half-A smooth correction.
        taper = tuple(S.SPIKES["hybrid_taper_px"])
        with np.load(stack_a) as z:
            stack = np.array(z["mean"])
        models = {"stpsf": base, "stpsf_det": det_model, "hybrid": hybrid,
                  "det_core": S.EmpiricalPSF(stack, det_model, taper),
                  "det_core_corr": S.EmpiricalPSF(stack, det_corr, taper),
                  # The stack only in the inner core (taper 25-40 px), the detector STPSF beyond.
                  "det_core30": S.EmpiricalPSF(stack, det_model, BASELINE["inner_core_taper_px"]),
                  "det_core30_corr": S.EmpiricalPSF(stack, det_corr, BASELINE["inner_core_taper_px"])}
        if want:
            models = {k: v for k, v in models.items() if k in want}
        for mdl in models.values():
            if hasattr(mdl, "set_rolls"):
                mdl.set_rolls(offsets)
        rec = S.holdout_star(md, star, others, models, sources, to_can, base, 500)
        rec["members"] = [{k: m[k] for k in ("exposure", "detector", "x", "y", "weight")} for m in mem]
        rec["roll_minus_reference_deg"] = float(roll)
        rec["exposure_roll_spread_deg"] = float(np.ptp(offsets)) if len(offsets) else 0.0
        rec["model_frame"] = "detector model in sky frame (v2)"
        out.append(rec)
    return out


def paired_ratios(out, ref="hybrid", models=None):
    """Per-star RMS ratio model / ref in each bin: median and number of stars where the model is better."""
    keys = [f"{c}_{lo}_{hi}" for lo, hi in S.HOLDOUT_BINS for c in ("spike", "between")]
    res = {}
    if models is None:
        models = sorted({m for o in out for m in o if isinstance(o[m], dict) and "stats" in o[m]} - {ref})
    for m in models:
        res[m] = {}
        for k in keys:
            r = [o[m]["stats"][k][0] / o[ref]["stats"][k][0] for o in out if m in o and ref in o
                 and np.isfinite(o[m]["stats"][k][0]) and np.isfinite(o[ref]["stats"][k][0]) and o[ref]["stats"][k][0] > 0]
            res[m][k] = {"n": len(r), "median_ratio": float(np.median(r)) if r else None,
                         "n_better": int(np.sum(np.asarray(r) < 1))}
    return res


def l2_coverage(work, prep, raw, exps):
    """How many fitted star-mosaic pairs have every covering F158 L2 exposure on disk, and what is missing.

    Footprints come from the L2 catalogues (all on disk); the _cal images are what the detector-
    dependent model needs (their GWCS at the star).
    """
    from . import l2vet
    manifest = Path(raw).parent.parent / "processed" / "fornax-a" / "mast-1060-f158.json"
    sizes = {}
    if manifest.exists():
        for p in json.loads(manifest.read_text())["products"]:
            if p["kind"] == "cal":
                sizes[p["filename"]] = p.get("size_bytes") or 0
    pairs, full, partial, none_, missing = 0, 0, 0, 0, set()
    for f in sorted((Path(work) / "fits").glob("*.json")):
        fitted = json.loads(f.read_text())
        for s in fitted["fits"]:
            if not s.get("fit"):
                continue
            pairs += 1
            ra, dec = s.get("ra"), s.get("dec")
            if ra is None:
                continue
            cov = [e for e in exps if l2vet.inside_polygon(e.polygon, ra, dec, 0.0)]
            have = [e for e in cov if (Path(raw) / f"{e.name}_cal.asdf").exists()]
            if cov and len(have) == len(cov):
                full += 1
            elif have:
                partial += 1
            else:
                none_ += 1
            missing |= {f"{e.name}_cal.asdf" for e in cov if e not in have}
    return {"fitted_pairs": pairs, "all_covering_cal_on_disk": full, "some_on_disk": partial, "none_on_disk": none_,
            "missing_cal_files": len(missing), "missing_cal_gb": sum(sizes.get(m, 0) for m in missing) / 1e9}


def step_baseline(args, work, report, log=S._log):
    """Hold-out comparison of a detector-dependent, drizzled STPSF baseline with the current models."""
    import asdf
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from . import l2vet
    work = Path(work)
    prep = S.prepare(args.raw, args.master, args.external, work, log=log)
    hold = json.loads((work / "holdout.json").read_text())
    psf_path = work / "stpsf_f158_wfi07.npz"
    base = S.SkyPSF.load(psf_path)
    # The hybrid of the hold-out test: correction and stack from half A (as step_model builds them).
    with np.load(work / "stack_A.npz") as z:
        corr_a = S.measure_correction(base, z["mean"], z["cnt"], z["sem"])
    ref_pa = base.provenance["reference_pa_v3"]
    reference = args.reference or __import__("os").environ.get("STPSF_PATH")
    exps = field_exposures(args.raw, prep, ("F158",))
    bdir = work / "baseline"
    bdir.mkdir(parents=True, exist_ok=True)
    grid = np.asarray(BASELINE["grid_xy"], float)
    wcs_cache = {}
    members, need, coverage = {}, set(), {}
    stars = [p["star"] | {"mosaic": p["mosaic"]} for p in hold["per_star"]]
    for s in stars:
        mem, missing = [], []
        for e in exps:
            if not l2vet.inside_polygon(e.polygon, s["ra"], s["dec"], 0.0):
                continue
            cal = Path(args.raw) / f"{e.name}_cal.asdf"
            if not cal.exists():
                missing.append(e.name)
                continue
            if e.name not in wcs_cache:
                with asdf.open(cal, lazy_load=True, memmap=False) as af:
                    meta = af["roman"]["meta"]
                    wcs_cache[e.name] = (meta["wcs"], float(meta["exposure"]["effective_exposure_time"]))
            wcs, texp = wcs_cache[e.name]
            x, y = (float(v) for v in wcs.invert(s["ra"], s["dec"]))
            if not (0 <= x < 4088 and 0 <= y < 4088):
                continue
            gx = int(grid[np.argmin(np.abs(grid - x))])
            gy = int(grid[np.argmin(np.abs(grid - y))])
            det_to_can = S.canonical_from_sky() @ S.sky_jacobian(wcs, x, y)
            path = bdir / f"stpsf_{e.detector}_{gx}_{gy}.npz"
            mem.append({"exposure": e.name, "detector": e.detector, "x": x, "y": y, "weight": texp,
                        "det_to_can": det_to_can.tolist(), "stpsf": str(path), "_need": (e.detector, gx, gy, str(path))})
        # Only stars whose covering F158 exposures are all on disk: a model averaged over a subset of the
        # exposures is not the drizzled PSF at that star.
        coverage[s["star_id"]] = "full" if mem and not missing else ("partial" if mem else "none")
        if coverage[s["star_id"]] != "full":
            mem = []
        for m in mem:
            need.add(m.pop("_need"))
        members[s["star_id"]] = mem
    todo = [(d, gx, gy, reference, p) for d, gx, gy, p in sorted(need) if not Path(p).exists()]
    n_cov = {k: sum(1 for v in coverage.values() if v == k) for k in ("full", "partial", "none")}
    log(f"baseline: {len(stars)} hold-out stars; covering cal all on disk {n_cov['full']}, partly "
        f"{n_cov['partial']} (excluded), none {n_cov['none']}")
    if not n_cov["full"]:
        raise FileNotFoundError(f"baseline: no hold-out star has all its covering F158 _cal exposures in {args.raw}")
    log(f"baseline: {sum(len(m) for m in members.values())} star-exposure pairs, "
        f"{len(need)} STPSF stamps ({len(todo)} to compute)")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, fut in enumerate(as_completed([pool.submit(_stpsf_job, j) for j in todo])):
            log(f"  STPSF {k + 1}/{len(todo)} {Path(fut.result()).name}")
    groups = {}
    for s in stars:
        groups.setdefault(s["mosaic"], []).append(s)
    jobs = []
    for name, ss in groups.items():
        info, others = S._mosaic_stars(prep, name)
        xs, ys = S.star_pixels(info["wcs"], [s["ra"] for s in ss], [s["dec"] for s in ss])
        st = [dict(s, x=float(x), y=float(y)) for s, x, y in zip(ss, xs, ys)]
        jobs.append((info["path"], st, others, str(psf_path), corr_a, str(work / "stack_A.npz"), str(args.master),
                     ref_pa, {s["star_id"]: members[s["star_id"]] for s in ss}, None))
    # Per-mosaic results are cached (work/baseline/holdout_<mosaic>.json) so an interrupted run resumes.
    # A cached record is reused only for a star in the current set whose member exposures are the same
    # and which has every model; any other star of the mosaic is refitted.
    all_models = ("stpsf", "stpsf_det", "hybrid", "det_core", "det_core_corr", "det_core30", "det_core30_corr")

    def member_key(mem):
        return sorted(m["exposure"] for m in mem)

    # The hybrid and *_corr models depend on the correction, so records made with another one are refitted.
    import hashlib
    corr_digest = hashlib.sha256(json.dumps(S._jsonable(corr_a), sort_keys=True).encode()).hexdigest()
    out, todo_jobs = [], {}
    for j in jobs:
        cache = bdir / f"holdout_{Path(j[0]).name.replace('.asdf', '.json')}"
        have = {r["star"]["star_id"]: r for r in (json.loads(cache.read_text()) if cache.exists() else [])}
        mem_of = j[8]
        valid, redo = [], []
        for st in j[1]:
            sid = st["star_id"]
            if not mem_of[sid]:
                continue
            r = have.get(sid)
            if (r and member_key(r.get("members", [])) == member_key(mem_of[sid]) and all(m in r for m in all_models)
                    and r.get("model_frame") == "detector model in sky frame (v2)"
                    and r.get("correction_sha256") == corr_digest):
                valid.append(r)
            else:
                redo.append(st)
        out += valid
        if redo:
            todo_jobs[cache] = (j[0], redo) + j[2:8] + ({st["star_id"]: mem_of[st["star_id"]] for st in redo}, None)
        cache.write_text(json.dumps(valid))  # drop stale records now; refitted ones are added below
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_baseline_worker, j): c for c, j in todo_jobs.items()}
        for k, fut in enumerate(as_completed(futures)):
            res = S._jsonable([dict(r, correction_sha256=corr_digest) for r in fut.result()])
            futures[fut].write_text(json.dumps(json.loads(futures[fut].read_text()) + res))
            out += res
            log(f"  baseline mosaics {k + 1}/{len(todo_jobs)} (cached {len(jobs) - len(todo_jobs)})")
    # Every model on the same stars: those where all of them converged.
    n_fitted = len(out)
    out = [r for r in out if all(m in r for m in all_models)]
    summary = S._holdout_summary(out, models=all_models)
    res = {"settings": BASELINE, "n_stars": len(out), "n_stars_fitted": n_fitted, "n_stamps": len(need),
           "holdout_star_coverage": n_cov, "star_coverage": coverage, "summary": summary,
           "paired_vs_hybrid": paired_ratios(out), "coverage": l2_coverage(work, prep, args.raw, exps),
           "per_star": S._jsonable(out)}
    (work / "baseline.json").write_text(json.dumps(S._jsonable(res), indent=1))
    for m, v in summary.items():
        log(f"  {m}: " + ", ".join(f"{k}={v[k]['median_rms']:.2f}" for k in v))
    return res


# ---------------------------------------------------------------- transfer of a model to another field

def _transfer_worker(args):
    mosaic, stars, others, psf_path, corr_a, stack_a, src_psf_path, other_corr, other_stack, master_path, \
        ref_pa, delta_deg = args
    base = S.SkyPSF.load(psf_path)
    src = S.SkyPSF.load(src_psf_path)
    taper = tuple(S.SPIKES["hybrid_taper_px"])
    with np.load(stack_a) as z:
        own_stack = np.array(z["mean"])
    with np.load(other_stack) as z:
        oth_stack = np.array(z["mean"])
    # The canonical frame is north-up sky, and every field's models sit at that field's own reference
    # roll. The source field's model (its STPSF with its correction, and its stack) is therefore built
    # whole in the source frame and turned by the roll difference.
    models = {"stpsf": base,
              "hybrid": S.EmpiricalPSF(own_stack, base.with_correction(corr_a), taper),
              "stpsf_transfer": S.RotatedPSF(src, delta_deg),
              "combined_transfer": S.RotatedPSF(src.with_correction(other_corr), delta_deg),
              "hybrid_transfer": S.RotatedPSF(S.EmpiricalPSF(oth_stack, src.with_correction(other_corr), taper),
                                              delta_deg)}
    md = S.MosaicData(mosaic)
    sources = S.catalogue_sources(S.load_master(master_path), md)
    to_can = md.to_canonical(reference_pa_v3=ref_pa)
    offsets = md.roll_offsets()
    for m in models.values():
        if hasattr(m, "set_rolls"):
            m.set_rolls(offsets)
    return [S.holdout_star(md, star, others, models, sources, to_can, base, 500) for star in stars]


TRANSFER_MODELS = ("stpsf", "hybrid", "stpsf_transfer", "combined_transfer", "hybrid_transfer")


def transfer_rotation(src_psf, dst_psf):
    """Roll difference (deg) that carries the source field's models to the destination's, and a check:
    the turned source STPSF spike directions against the destination STPSF's own."""
    delta = float(dst_psf.provenance["reference_pa_v3"]) - float(src_psf.provenance["reference_pa_v3"])
    dst = dst_psf.spike_angles()
    check = {"delta_deg": delta,
             "mismatch_turned_deg": S.angle_mismatch(S.RotatedPSF(src_psf, delta).spike_angles(), dst),
             "mismatch_opposite_deg": S.angle_mismatch(S.RotatedPSF(src_psf, -delta).spike_angles(), dst),
             "mismatch_unturned_deg": S.angle_mismatch(src_psf.spike_angles(), dst)}
    return delta, check


def step_transfer(args, work, report, log=S._log):
    """The same hold-out stars as the model step (half B), fitted with this field's own half-A hybrid and
    with another field's full correction and stack (--transfer-from)."""
    import pickle
    from concurrent.futures import ProcessPoolExecutor
    work, other = Path(work), Path(args.transfer_from)
    prep = S.prepare(args.raw, args.master, args.external, work, log=log)
    wings, _ = S.stack_selection(prep, S.load_master(args.master))
    st = pickle.loads((work / "stack_stars.pkl").read_bytes())
    ws = sorted(st["wings"], key=lambda r: r["star"]["mag"])
    b_ids = {r["star"]["star_id"] for r in ws[1::2]}
    b_stars = [w for w in wings if w["star_id"] in b_ids]
    psf_path = work / "stpsf_f158_wfi07.npz"
    psf = S.SkyPSF.load(psf_path)
    with np.load(work / "stack_A.npz") as z:
        corr_a = S.measure_correction(psf, z["mean"], z["cnt"], z["sem"])
    src_psf_path = other / "stpsf_f158_wfi07.npz"
    delta, check = transfer_rotation(S.SkyPSF.load(src_psf_path), psf)
    log(f"  roll difference {delta:+.2f} deg; spike mismatch turned {check['mismatch_turned_deg']:.2f}, "
        f"opposite {check['mismatch_opposite_deg']:.2f}, unturned {check['mismatch_unturned_deg']:.2f} deg")
    if not check["mismatch_turned_deg"] < 1.0:
        raise RuntimeError(f"turned source spikes do not line up with this field's STPSF: {check}")
    oc = json.loads((other / "correction.json").read_text())
    other_corr = {k: oc[k] for k in ("r_min", "theta", "warp", "spike", "between") if k in oc}
    groups = {}
    for r in b_stars:
        groups.setdefault(r["mosaic"], []).append(r)
    jobs = []
    for mosaic, ss in groups.items():
        _, others = S._mosaic_stars(prep, Path(mosaic).name)
        jobs.append((mosaic, [{k: r[k] for k in ("star_id", "mag", "ra", "dec", "x", "y")} for r in ss], others,
                     str(psf_path), corr_a, str(work / "stack_A.npz"), str(src_psf_path), other_corr,
                     str(other / "stack_all.npz"), str(args.master), psf.provenance["reference_pa_v3"], delta))
    out = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, res in enumerate(pool.map(_transfer_worker, jobs)):
            out.extend(res)
            log(f"  transfer mosaics {k + 1}/{len(jobs)}")
    summary = S._holdout_summary(out, models=TRANSFER_MODELS)
    res = {"transfer_from": str(other), "reference_pa_v3": psf.provenance["reference_pa_v3"],
           "from_reference_pa_v3": S.SkyPSF.load(src_psf_path).provenance["reference_pa_v3"],
           "rotation": check,
           "n_stars": len(out), "summary": summary,
           "paired_vs_own_hybrid": paired_ratios(out, ref="hybrid", models=[m for m in TRANSFER_MODELS if m != "hybrid"]),
           "per_star": S._jsonable(out)}
    (work / "transfer.json").write_text(json.dumps(S._jsonable(res), indent=1))
    for m, row in summary.items():
        log(f"  {m}: " + ", ".join(f"{k}={v['median_rms']:.2f}" for k, v in row.items() if v["median_rms"] is not None))
    return res


def step_confirmed_light_estimate(args, work, report, log=S._log):
    """Recompute the confirmed-light fractions from the stored forced photometry (no new measurements)."""
    work = Path(work)
    fp = S._table_read(work / "confirmed_light_photometry.parquet")
    rows = [dict(zip(fp, vals)) for vals in zip(*(np.asarray(v).tolist() for v in fp.values()))]
    tt = S._table_read(work / "confirmed_light_targets.parquet")
    keep = [k for k in tt if not any(k.startswith(f"{b}_") for b in LIGHT["bands"])]
    targets = [{k: v for k, v in zip(keep, vals) if not (k == "mirror_of" and v in (None, "", "nan"))}
               for vals in zip(*(np.asarray(tt[k]).tolist() for k in keep))]
    est = confirmed_light_estimate(targets, combine_exposures(rows))
    old = json.loads((work / "confirmed_light.json").read_text())
    out = {"settings": LIGHT, "estimate": est, "n_exposures": old.get("n_exposures"),
           "note": "estimate recomputed from confirmed_light_photometry.parquet (step confirmed-light-estimate)"}
    (work / "confirmed_light.json").write_text(json.dumps(S._jsonable(out), indent=1))
    log(f"light confirmed in another band: {json.dumps(S._jsonable(est['confirmed_light']))}")
    log(f"undefined draws: {json.dumps(est['confirmed_light_undefined_draws'])}")
    return out

