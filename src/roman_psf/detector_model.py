"""Bright-star model built on the per-exposure, detector-dependent, drizzled STPSF.

The hybrid model in `spikes` stacks stars against one STPSF (WFI07 centre), so real differences between
detectors end up in the stack's scatter and blur the spikes. Here every star gets its own STPSF: the
stamp of each covering exposure, for that exposure's detector and the nearest of 3x3 positions, placed
with the exposure's own GWCS Jacobian and averaged with exposure-time weights. What is learned from the
stack stars is only what that model misses:

1. a smooth correction (spike warp, per-spike and between-spike factors), measured on the stack against
   the identically weighted mean of the stack stars' own models;
2. in the core, the mean residual star - corrected model, tapered out between 120 and 180 px.

Everything is in the reference-roll canonical frame of the field (as the hybrid's stack), so the models
hold their exposure rolls and need no `set_rolls`.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import spikes as S

DETECTOR = {"grid_xy": (682, 2044, 3406), "stack_radius_px": 1024, "core_radius_px": 40, "residual_radius_px": 190,
            "taper_px": (120, 180), "holdout_outer_radius_px": 1100, "clip_sigma": 3.0, "clip_tolerance": 0.3,
            "seed": 20261212, "n_boot": 2000,
            "gap_tolerance_arcsec": 5.0, "footprint_tolerance_px": 1.0, "grid_radius_margin": 1.4, "min_grid_radius_px": 300, "cache_bytes": 1.0e9,
            # The decision rule, fixed before the first hold-out run (per-star RMS ratio new / current hybrid).
            "rule": {"not_worse": ["spike_8_30", "between_8_30"], "not_worse_max_median": 1.02,
                     "better": ["spike_30_100", "spike_100_300"],
                     "text": "adopt only if at 8-30 px the median per-star ratio is <= 1.02 and its 95% interval "
                             "reaches 1 or less, on and between spikes, and on spikes at 30-100 and 100-300 px "
                             "the whole 95% interval is below 1"}}


# ---------------------------------------------------------------- caches

def _sidecar(path):
    return Path(path).with_suffix(".inputs.json")


def digest(inputs):
    return hashlib.sha256(json.dumps(S._jsonable(inputs), sort_keys=True).encode()).hexdigest()


def is_cached(path, inputs):
    """Whether the cache file exists and was made from `inputs`. A file without a record of its inputs is not."""
    side = _sidecar(path)
    return Path(path).exists() and side.exists() and json.loads(side.read_text())["digest"] == digest(inputs)


def forget(path):
    """Drop the record of a cache file before remaking it, so an interrupted remake is not trusted."""
    _sidecar(path).unlink(missing_ok=True)


def mark(path, inputs):
    """Record what a cache file was made from; call it once the file is complete."""
    side = _sidecar(path)
    tmp = side.with_suffix(".part")
    tmp.write_text(json.dumps({"digest": digest(inputs), "inputs": S._jsonable(inputs)}))
    tmp.replace(side)


def stpsf_versions(reference):
    from importlib import metadata
    return {"stpsf": metadata.version("stpsf"), "reference": (Path(reference) / "version.txt").read_text().strip()}


def stamp_inputs(part, det, gx, gy, versions):
    cfg = S.SPIKES["stpsf"]
    return {"part": part, "detector": det, "detector_xy": [gx, gy], "versions": versions,
            "settings": {k: cfg[k] for k in ("filter", "nlambda", "temperature_k", "jitter_sigma_arcsec")}
            | {k: cfg[part][k] for k in ("fov_detector_px", "oversample")}}


def grid_inputs(members, roll_deg, versions):
    """What a star's grids depend on, apart from the outer radius, which the file's own size tells."""
    cfg = S.SPIKES["stpsf"]
    return {"members": [{k: m[k] for k in ("exposure", "weight", "det_to_can")}
                        | {p: digest(stamp_inputs(p, m["detector"], m["gx"], m["gy"], versions)) for p in ("inner", "outer")}
                        for m in members],
            "roll_deg": roll_deg,
            "settings": {p: {k: cfg[p][k] for k in ("out_oversample", "radius_mosaic_px")} for p in ("inner", "outer")}}


def image_inputs(jobs, star_grids_inputs, master_sha256):
    """What the stack images of `jobs` (arguments of `_image_worker`) depend on. Paths are left out."""
    out = []
    for mosaic, stars, others, grids, radius, r_out, _, ref_pa, _ in jobs:
        out.append({"mosaic": Path(mosaic).name, "bytes": Path(mosaic).stat().st_size, "radius": radius, "r_out": r_out,
                    "reference_pa_v3": ref_pa, "others": digest(others),
                    "stars": sorted(({k: s[k] for k in ("star_id", "mag", "x", "y")}
                                     | {"grids": digest(star_grids_inputs[s["star_id"]])} for s in stars),
                                    key=lambda s: s["star_id"])})
    return {"jobs": sorted(out, key=lambda j: (j["mosaic"], j["radius"])), "master_sha256": master_sha256,
            "settings": {k: S.SPIKES[k] for k in ("stpsf", "fit", "empirical")}}


def stale_stamps(members, reference, versions):
    """Stamp jobs whose file is missing or was made from other inputs."""
    need = {(part, m["detector"], m["gx"], m["gy"], reference, m[part])
            for v in members.values() for m in v for part in ("inner", "outer")}
    return sorted((j for j in need if not is_cached(j[-1], stamp_inputs(*j[:4], versions))), key=str), len(need)


# ---------------------------------------------------------------- per-star STPSF

def edge_distance_arcsec(polygon, ra, dec):
    """Distance from (ra, dec) to the nearest edge of a footprint."""
    from .l2vet import _tangent
    p = np.column_stack(_tangent(polygon[:, 0], polygon[:, 1], ra, dec))
    seg = np.roll(p, -1, axis=0) - p
    t = np.clip(-(p * seg).sum(axis=1) / np.maximum((seg ** 2).sum(axis=1), 1e-12), 0, 1)
    return float(np.hypot(*(p + t[:, None] * seg).T).min())


def star_members(stars, exposures, raw_dir, stamp_dir, nearest_for_gaps=False):
    """Covering exposures of each star: detector, nearest stamp position, GWCS Jacobian and weight.

    Returns {star_id: members}, {star_id: missing _cal names} and {star_id: exposures that are not members
    although their footprint holds the star, because the GWCS puts it off the detector}. A star with a missing
    exposure must not be used: a model averaged over a subset of its exposures is not the drizzled PSF at that
    star. `check_members` also refuses the third kind, unless the star is off by no more than the rounding of
    the footprint's corners (`footprint_tolerance_px`): then no pixel of that exposure covers it.

    A star in a detector gap has no covering exposure, yet its wings fall on the detectors beside it. With
    `nearest_for_gaps` it gets the exposures whose edges are nearest (within `gap_tolerance_arcsec` of the
    nearest one), evaluated at the closest pixel of each detector; those members carry `edge_arcsec`, and the
    products keep the old mask around such a star (`keep_old_mask`).
    """
    import asdf
    from . import l2vet
    grid = np.asarray(DETECTOR["grid_xy"], float)
    wcs_cache, members, missing, off_detector = {}, {}, {}, {}
    for s in stars:
        mem, miss, off = [], [], []
        cover = [(e, None) for e in exposures if l2vet.inside_polygon(e.polygon, s["ra"], s["dec"], 0.0)]
        if not cover and nearest_for_gaps:
            gap = [edge_distance_arcsec(e.polygon, s["ra"], s["dec"]) for e in exposures]
            cover = [(e, d) for e, d in zip(exposures, gap) if d <= min(gap) + DETECTOR["gap_tolerance_arcsec"]]
        for e, edge in cover:
            cal = Path(raw_dir) / f"{e.name}_cal.asdf"
            if not cal.exists():
                miss.append(e.name)
                continue
            if e.name not in wcs_cache:
                with asdf.open(cal, lazy_load=True, memmap=False) as af:
                    meta = af["roman"]["meta"]
                    wcs_cache[e.name] = (meta["wcs"], float(meta["exposure"]["effective_exposure_time"]))
            wcs, texp = wcs_cache[e.name]
            x, y = (float(v) for v in wcs.invert(s["ra"], s["dec"], with_bounding_box=False))
            if edge is not None:
                x, y = (float(np.clip(v, 0, 4086)) for v in (x, y))
            if not (-0.5 <= x < 4087.5 and -0.5 <= y < 4087.5):
                known = np.isfinite(x) and np.isfinite(y)
                off.append({"exposure": e.name, "x": x if known else None, "y": y if known else None,
                            "off_px": max(-0.5 - x, x - 4087.5, -0.5 - y, y - 4087.5) if known else None})
                continue
            gx, gy = (int(grid[np.argmin(np.abs(grid - v))]) for v in (x, y))
            mem.append({"exposure": e.name, "detector": e.detector, "x": x, "y": y, "gx": gx, "gy": gy, "weight": texp,
                        "det_to_can": (S.canonical_from_sky() @ S.sky_jacobian(wcs, x, y)).tolist(),
                        "inner": str(Path(stamp_dir) / f"inner_{e.detector}_{gx}_{gy}.npy"),
                        "outer": str(Path(stamp_dir) / f"outer_{e.detector}_{gx}_{gy}.npy")}
                       | ({} if edge is None else {"edge_arcsec": edge}))
        members[s["star_id"]], missing[s["star_id"]] = mem, miss
        if off:
            off_detector[s["star_id"]] = off
    return members, missing, off_detector


def check_members(members, missing, off_detector, raw_dir):
    """Refuse stars whose model would average only some of their exposures."""
    gone = sorted({m for v in missing.values() for m in v})
    if gone:
        raise FileNotFoundError(f"{len(gone)} covering F158 _cal exposures are not in {raw_dir}: {', '.join(gone[:5])}")
    bad = [f"{k} in {o['exposure']}" for k, v in off_detector.items() for o in v
           if o["off_px"] is None or o["off_px"] > DETECTOR["footprint_tolerance_px"]]
    if bad:
        raise ValueError(f"{len(bad)} star-exposure pairs are inside the footprint but off the detector: {', '.join(bad[:5])}")
    empty = [k for k, v in members.items() if not v]
    if empty:
        raise ValueError(f"no covering exposure for {empty[:5]}")


def save_members(out_dir, members, off_detector, log):
    (out_dir / "members.json").write_text(json.dumps(members, indent=1))
    (out_dir / "members_off_detector.json").write_text(json.dumps(off_detector, indent=1))
    n = sum(map(len, off_detector.values()))
    if n:
        log(f"{n} star-exposure pairs left out: the star is within {DETECTOR['footprint_tolerance_px']:g} px outside "
            f"the detector ({', '.join(off_detector)})")


def _stamp_job(args):
    import copy
    part, det, gx, gy, reference, out = args
    cfg = copy.deepcopy(S.SPIKES["stpsf"])
    cfg["detector"], cfg["detector_xy"] = det, [gx, gy]
    over, prov = S.stpsf_optical(cfg, part, reference)
    forget(out)
    _save(out, over.astype(np.float32))
    Path(out).with_suffix(".json").write_text(json.dumps(S._jsonable(prov | {"detector": det, "detector_xy": [gx, gy]})))
    mark(out, stamp_inputs(part, det, gx, gy, stpsf_versions(reference)))
    return out


def _save(path, array):
    """Write through a temporary name, so an interrupted run leaves no truncated cache file."""
    tmp = Path(path).with_suffix(".part")
    with open(tmp, "wb") as f:
        np.save(f, array)
    tmp.replace(path)


def star_grids(members, roll_deg, outer_radius_px=None):
    """Exposure-weighted inner and outer ePSF grids of one star in the reference-roll frame.

    `roll_deg` is the star's mosaic mean PA_V3 minus the reference: the frame's offsets are the sky offsets
    turned by -roll (`MosaicData.to_canonical`), so each exposure's Jacobian is turned the same way.
    """
    cfg = S.SPIKES["stpsf"]
    frame = S.rotation(-roll_deg)
    total = sum(m["weight"] for m in members)
    grids = {}
    for part in ("inner", "outer"):
        radius = cfg[part]["radius_mosaic_px"]
        if part == "outer" and outer_radius_px:
            radius = min(radius, outer_radius_px)
        acc = 0.0
        for m in members:
            acc = acc + m["weight"] / total * S.optical_to_canonical(
                np.load(m[part]).astype(float), cfg[part]["oversample"], frame @ np.asarray(m["det_to_can"]),
                cfg[part]["out_oversample"], radius)
        grids[part] = acc.astype(np.float32)
    return grids["inner"], grids["outer"]


def _grid_job(args):
    members, roll, outer_radius, out, inputs = args
    inner, outer = star_grids(members, roll, outer_radius)
    forget(out["inner"])
    _save(out["inner"], inner)
    _save(out["outer"], outer)
    mark(out["inner"], inputs)  # one record for the pair
    return out


def star_psf(inner, outer, correction=None, provenance=None):
    """SkyPSF of one star from its grids (no exposure rolls to set: they are already averaged in)."""
    cfg = S.SPIKES["stpsf"]
    psf = S.SkyPSF(np.asarray(inner, float), cfg["inner"]["out_oversample"], np.asarray(outer, float),
                   cfg["outer"]["out_oversample"], tuple(cfg["blend_mosaic_px"]), dict(provenance or {}))
    psf.provenance["azimuthal_median"] = S._azimuthal_median(psf)
    return psf.with_correction(correction) if correction else psf


def load_star_psf(paths, correction=None):
    return star_psf(np.load(paths["inner"]), np.load(paths["outer"]), correction)


@dataclass
class DetectorPSF:
    """One star's (corrected) STPSF plus the stacked core residual, which fades out over `taper`."""

    sky: S.SkyPSF
    residual: np.ndarray | None = None
    taper: tuple = DETECTOR["taper_px"]
    truncated: bool = False  # the grid was cut to the star's expected subtraction radius
    keep_old_mask: bool = False  # a star in a detector gap: no hold-out test covers its model

    def __post_init__(self):
        if self.residual is not None:
            from scipy.ndimage import spline_filter
            if (self.residual.shape[0] - 1) / 2 < self.taper[1]:
                raise ValueError("the residual grid ends inside its taper")
            self._c = spline_filter(np.nan_to_num(np.asarray(self.residual, float)), order=3)

    @property
    def radius(self):
        return self.sky.radius

    @property
    def nbytes(self):
        return sum(c.nbytes for c in self.sky._coeffs.values())

    @property
    def correction(self):
        return self.sky.correction

    def set_rolls(self, offsets, weights=None, resolution=0.04):
        """The star's exposure rolls are already in its grids."""
        return self

    def __call__(self, dx, dy):
        from scipy.ndimage import map_coordinates
        dx, dy = np.broadcast_arrays(np.asarray(dx, float), np.asarray(dy, float))
        out = np.array(self.sky._single(dx, dy))
        if self.residual is not None:
            r = np.hypot(dx, dy)
            lo, hi = self.taper
            near = r < hi
            if near.any():
                c = (self._c.shape[0] - 1) / 2
                add = map_coordinates(self._c, [c + dy[near], c + dx[near]], order=3, prefilter=False)
                out[near] += np.clip((hi - r[near]) / (hi - lo), 0.0, 1.0) * add
        return np.maximum(out, 0.0)

    _single = __call__

    def spike_weight(self, dx, dy, value=None):
        return self.sky.spike_weight(dx, dy)

    def max_profile(self, radii, n_angles=720):
        t = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
        rr, tt = np.meshgrid(np.asarray(radii, float), t, indexing="ij")
        return self(rr * np.cos(tt), rr * np.sin(tt)).max(axis=1)


class StarModels:
    """The production model: one DetectorPSF per star and mosaic, read from the grids that `index` lists.

    `fit_mosaic`, `render_fits` and the injections ask for each star's model with `for_star`. What is common
    to all stars (spike directions, systematic fractions) comes from `correction`. A star without grids is an
    error, not a silent fallback; only blank fields use `reference` (the WFI07 STPSF with the same correction).
    """

    def __init__(self, base, correction, residual, index, mosaic=None):
        from collections import OrderedDict
        self.correction, self.residual, self.index, self.mosaic = correction, residual, index, mosaic
        self.reference = DetectorPSF(base.with_correction(correction), residual)
        self._cache = OrderedDict()

    @classmethod
    def load(cls, psf_path, correction):
        d = correction["detector"]
        for key in ("model", "index"):
            if S.sha256(d[key]) != d[f"{key}_sha256"]:
                raise ValueError(f"{d[key]} is not the file correction.json was made with")
        with np.load(d["model"]) as z:
            residual = np.array(z["residual"])
        return cls(S.SkyPSF.load(psf_path), correction, residual, json.loads(Path(d["index"]).read_text()))

    def bind(self, mosaic):
        self.mosaic = mosaic
        self._cache.clear()
        return self

    def set_rolls(self, offsets, weights=None, resolution=0.04):
        """Nothing to set: each star's grids already average its own exposures."""
        return self

    @property
    def radius(self):
        return self.reference.radius

    def for_star(self, star):
        if star.get("blank"):
            return self.reference
        entry = self.index.get(f"{self.mosaic}|{star['star_id']}")
        if entry is None:
            raise KeyError(f"no detector model for {star['star_id']} in {self.mosaic}")
        key = star["star_id"]
        if key not in self._cache:
            psf = fast_star_psf(entry)
            self._cache[key] = DetectorPSF(psf.with_correction(self.correction), self.residual,
                                           truncated=psf.radius < self.radius - 1,
                                           keep_old_mask=entry.get("edge_arcsec") is not None)
            while len(self._cache) > 1 and sum(m.nbytes for m in self._cache.values()) > DETECTOR["cache_bytes"]:
                self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        return self._cache[key]


def fast_star_psf(paths):
    """`load_star_psf` in single precision with the grids left on disk: only the spline coefficients are held."""
    from scipy.ndimage import spline_filter
    cfg = S.SPIKES["stpsf"]
    grids = {p: np.load(paths[p], mmap_mode="r") for p in ("inner", "outer")}
    psf = S.SkyPSF(grids["inner"], cfg["inner"]["out_oversample"], grids["outer"], cfg["outer"]["out_oversample"],
                   tuple(cfg["blend_mosaic_px"]), {},
                   _coeffs={p: spline_filter(np.asarray(g, float), order=3).astype(np.float32) for p, g in grids.items()})
    psf.provenance["azimuthal_median"] = S._azimuthal_median(psf)
    return psf


# ---------------------------------------------------------------- stacking against each star's own model

def residual_stack(images, models, amplitudes, sky_sigmas, clip=None, tolerance=None, chunk=64):
    """Inverse-variance mean of star - model and, with the same pixels and weights, of the models.

    Clipping works on the residuals: a detector whose spikes differ from the median star's is not an
    outlier when its own model predicts the difference. Values further than `clip` x the star's normalised
    noise plus `tolerance` x the mean model from the median residual are rejected. Returns
    (mean residual, mean model, count, standard error).
    """
    import warnings
    clip = DETECTOR["clip_sigma"] if clip is None else clip
    tolerance = DETECTOR["clip_tolerance"] if tolerance is None else tolerance
    n, h, w = len(images), *np.shape(images[0])
    sig = (np.asarray(sky_sigmas, float) / np.asarray(amplitudes, float))[:, None, None]
    wt = 1.0 / sig ** 2
    mean, model, sem = (np.full((h, w), np.nan) for _ in range(3))
    cnt = np.zeros((h, w), int)
    for i in range(0, h, chunk):
        im = np.stack([a[i:i + chunk] for a in images]).astype(float)
        mo = np.stack([a[i:i + chunk] for a in models]).astype(float)
        res = im - mo
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(res, axis=0)
        level = np.median(mo, axis=0)
        with np.errstate(invalid="ignore"):
            keep = np.isfinite(res) & (np.abs(res - med) <= clip * sig + tolerance * np.abs(level))
        ww = np.where(keep, wt, 0.0)
        sw = ww.sum(axis=0)
        has = sw > 0
        safe = np.where(has, sw, 1.0)
        mean[i:i + chunk] = np.where(has, (ww * np.nan_to_num(res)).sum(axis=0) / safe, np.nan)
        # Where no star has data the model mean falls back to the plain weighted mean.
        model[i:i + chunk] = np.where(has, (ww * mo).sum(axis=0) / safe, (wt * mo).sum(axis=0) / wt.sum())
        cnt[i:i + chunk] = keep.sum(axis=0)
        sem[i:i + chunk] = np.where(has, 1 / np.sqrt(safe), np.nan)
    return mean, model, cnt, sem


def merge_core(wing, core):
    """`spikes.merge_core` for (residual, model, count, sem): both means get the same pixel weights."""
    (res, cnt, sem), info = S.merge_core((wing[0], wing[2], wing[3]), (core[0], core[2], core[3]))
    # The model mean is merged only where the residual is, with the same standard errors.
    cm = np.where(np.isfinite(core[0]), core[1], np.nan)
    wm = np.where(np.isfinite(wing[0]), wing[1], np.nan)
    (mod, _, _), _ = S.merge_core((wm, wing[2], wing[3]), (cm, core[2], core[3]))
    return (res, np.where(np.isfinite(mod), mod, wing[1]), cnt, sem), info


def mean_model_psf(mean_model):
    """The stack stars' mean model as a SkyPSF (1 px sampling), for `spikes.measure_correction`."""
    r = (mean_model.shape[0] - 1) // 2
    blend = tuple(S.SPIKES["stpsf"]["blend_mosaic_px"])
    k = min(r, blend[1] + 10)
    sl = slice(r - k, r + k + 1)
    psf = S.SkyPSF(mean_model[sl, sl], 1, mean_model, 1, blend)
    psf.provenance["azimuthal_median"] = S._azimuthal_median(psf)
    return psf


def build_model(wings, cores):
    """Smooth correction and core residual from stack records (dicts of image, grids, amplitude, sky_sigma).

    `image` and `model` are arrays or paths to .npy files; `grids` gives the star's own STPSF.
    """
    def arr(a):
        return np.load(a, mmap_mode="r") if isinstance(a, (str, Path)) else a

    def stack(recs, models, part=slice(None)):
        return residual_stack([arr(r["image"])[part, part] for r in recs], models, [r["amplitude"] for r in recs],
                              [r["sky_sigma"] for r in recs])

    wing = stack(wings, [arr(r["model"]) for r in wings])
    merged, info = merge_core(wing, stack(cores, [arr(r["model"]) for r in cores])) if cores else (wing, {})
    res, mod, cnt, sem = merged
    correction = S.measure_correction(mean_model_psf(mod), mod + res, cnt, sem)
    # Second pass, core only: what the corrected models still miss.
    R = (wing[0].shape[0] - 1) // 2
    k = DETECTOR["residual_radius_px"]
    part = slice(R - k, R + k + 1)

    def corrected(rec, radius):
        u = np.arange(2 * radius + 1) - radius
        ux, uy = np.meshgrid(u, u)
        return load_star_psf(rec["grids"], correction)._single(ux, uy)

    wing2 = stack(wings, [corrected(r, k) for r in wings], part)
    if cores:
        kc = (arr(cores[0]["image"]).shape[0] - 1) // 2
        wing2, _ = merge_core(wing2, stack(cores, [corrected(r, kc) for r in cores]))
    correction["core_merge"] = info
    return {"correction": correction, "residual": np.where(wing2[2] >= 3, wing2[0], 0.0), "residual_count": wing2[2],
            "residual_sem": wing2[3], "mean_model": mod, "mean_residual": res, "count": cnt, "sem": sem}


def _image_worker(args):
    """Fit each stack star with its own STPSF; save the normalised image and the model on the same grid."""
    mosaic, stars, others, grids, radius, r_out_max, master_path, ref_pa, out_dir = args
    md = S.MosaicData(mosaic)
    sources = S.catalogue_sources(S.load_master(master_path), md)
    to_can = md.to_canonical(reference_pa_v3=ref_pa)
    out = []
    for star in stars:
        psf = DetectorPSF(load_star_psf(grids[star["star_id"]]))
        try:
            fit, (x0, y0), rc, r_in = S.fit_single(md, star, others, psf, sources, to_can,
                                                   r_out=min(r_out_max, radius) if star["mag"] < 15.5 else 40)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if fit is None or not fit.converged:
            continue
        fx, fy = fit.x + x0, fit.y + y0
        y0c, y1c, x0c, x1c = S._cut(md.data.shape, fx, fy, radius * 1.05 + 3)
        mask = np.zeros(md.data.shape, dtype=bool)
        sub = md.usable[y0c:y1c, x0c:x1c].copy()
        sub &= ~S.off_spike_source_mask(sub.shape, x0c, y0c, star, sources, psf, to_can, r_in)
        sub &= ~S.neighbour_mask(sub.shape, x0c, y0c, star, others, scale=0.5)
        mask[y0c:y1c, x0c:x1c] = sub
        image = S.normalised_star(md, {"x_ref": star["x"], "y_ref": star["y"]}, fx, fy, fit.amplitude,
                                  fit.background, None, to_can, radius, mask)
        u = np.arange(2 * radius + 1) - radius
        ux, uy = np.meshgrid(u, u)
        stem = Path(out_dir) / star["star_id"].replace(":", "_")
        files = {"image": f"{stem}_image.npy", "model": f"{stem}_model.npy"}
        _save(files["image"], image)
        _save(files["model"], psf(ux, uy).astype(np.float32))
        out.append({"star": {k: star[k] for k in ("star_id", "mag", "ra", "dec")}, "mosaic": Path(mosaic).name,
                    "x": fx, "y": fy, "amplitude": fit.amplitude, "core_radius": rc, "chi2r": fit.chi2_reduced,
                    "sky_sigma": float(md.sky_sigma()), **files, "grids": grids[star["star_id"]]})
    return out


# ---------------------------------------------------------------- hold-out comparison

MODELS = ("stpsf", "stpsf_det", "hybrid", "det_corr", "det_hybrid")


def _holdout_worker(args):
    mosaic, stars, others, psf_path, corr_hybrid, stack_hybrid, model_path, grids, master_path, ref_pa = args
    base = S.SkyPSF.load(psf_path)
    with np.load(stack_hybrid) as z:
        hybrid = S.EmpiricalPSF(z["mean"], base.with_correction(corr_hybrid), tuple(S.SPIKES["hybrid_taper_px"]))
    with np.load(model_path, allow_pickle=False) as z:
        residual, correction = np.array(z["residual"]), json.loads(str(z["correction"]))
    md = S.MosaicData(mosaic)
    sources = S.catalogue_sources(S.load_master(master_path), md)
    to_can = md.to_canonical(reference_pa_v3=ref_pa)
    out = []
    for star in stars:
        sky = load_star_psf(grids[star["star_id"]])
        corrected = sky.with_correction(correction)
        models = {"stpsf": base, "stpsf_det": DetectorPSF(sky), "hybrid": hybrid, "det_corr": DetectorPSF(corrected),
                  "det_hybrid": DetectorPSF(corrected, residual)}
        for m in models.values():
            m.set_rolls(md.roll_offsets())
        out.append(S.holdout_star(md, star, others, models, sources, to_can, base, 500))
    return out


def compare(per_star, new="det_hybrid", ref="hybrid", n_boot=None, seed=None):
    """Per-star RMS ratio new / ref in each hold-out bin, its bootstrap interval, and the fixed rule's verdict."""
    n_boot = DETECTOR["n_boot"] if n_boot is None else n_boot
    rng = np.random.default_rng(DETECTOR["seed"] if seed is None else seed)
    table = {}
    for lo, hi in S.HOLDOUT_BINS:
        for c in ("spike", "between"):
            k = f"{c}_{lo}_{hi}"
            pairs = np.array([(o[new]["stats"][k][0], o[ref]["stats"][k][0]) for o in per_star
                              if new in o and ref in o], float).reshape(-1, 2)
            pairs = pairs[np.isfinite(pairs).all(axis=1) & (pairs[:, 1] > 0)]
            if len(pairs) < 3:
                table[k] = {"n": len(pairs), "median_ratio": None, "ci95": None, "n_better": 0}
                continue
            r = pairs[:, 0] / pairs[:, 1]
            boot = np.median(r[rng.integers(0, len(r), (n_boot, len(r)))], axis=1)
            table[k] = {"n": len(r), "median_ratio": float(np.median(r)),
                        "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])], "n_better": int((r < 1).sum())}
    rule = DETECTOR["rule"]
    checks = {k: bool(table[k]["ci95"] and table[k]["median_ratio"] <= rule["not_worse_max_median"]
                      and table[k]["ci95"][0] <= 1.0) for k in rule["not_worse"]}
    checks |= {k: bool(table[k]["ci95"] and table[k]["ci95"][1] < 1.0) for k in rule["better"]}
    return {"new": new, "reference": ref, "ratios": table, "checks": checks, "adopt": all(checks.values()),
            "rule": rule["text"]}


def save_model(path, model):
    np.savez_compressed(path, correction=json.dumps(S._jsonable(model["correction"])),
                        **{k: np.asarray(v, np.float32) for k, v in model.items() if k != "correction"})


def _run(pool, fn, jobs, log, text):
    out = []
    for k, fut in enumerate(as_completed([pool.submit(fn, j) for j in jobs])):
        out.append(fut.result())
        if k % 10 == 9 or k + 1 == len(jobs):
            log(f"  {text} {k + 1}/{len(jobs)}")
    return out


def stack_stars(work, prep, master):
    """The hybrid's stack stars with their kind ("wings" or "core"), its half A and its hold-out stars."""
    import pickle
    st = pickle.loads((Path(work) / "stack_stars.pkl").read_bytes())
    order = {k: [r["star"]["star_id"] for r in sorted(st[k], key=lambda s: s["star"]["mag"])] for k in ("wings", "core")}
    del st
    wings, core = S.stack_selection(prep, master)
    kind = {**{s["star_id"]: "wings" for s in wings if s["star_id"] in order["wings"]},
            **{s["star_id"]: "core" for s in core if s["star_id"] in order["core"]}}
    stars = [s for s in wings + core if s["star_id"] in kind]
    half_a = {"wings": set(order["wings"][0::2]), "core": set(order["core"][0::2])}
    return stars, kind, half_a, set(order["wings"][1::2])


def stack_grid_paths(grid_dir, stars):
    return {s["star_id"]: {p: str(Path(grid_dir) / f"{s['star_id'].replace(':', '_')}_{p}.npy") for p in ("inner", "outer")}
            for s in stars}


def by_mosaic(stars, kind):
    groups = {}
    for s in stars:
        groups.setdefault((kind[s["star_id"]], s["mosaic"]), []).append(s)
    return groups


def image_jobs(prep, stars, kind, grids, master_path, ref_pa, image_dir):
    """`_image_worker` arguments for stack stars, one job per kind and mosaic."""
    jobs = []
    for (k, mosaic), ss in by_mosaic(stars, kind).items():
        _, others = S._mosaic_stars(prep, Path(mosaic).name)
        jobs.append((mosaic, [{q: s[q] for q in ("star_id", "mag", "ra", "dec", "x", "y")} for s in ss], others,
                     {s["star_id"]: grids[s["star_id"]] for s in ss},
                     DETECTOR["stack_radius_px" if k == "wings" else "core_radius_px"], 700, str(master_path), ref_pa,
                     str(image_dir)))
    return jobs


def step_detector_holdout(args, work, report, log=S._log):
    """Build the detector-STPSF model from half A of the stack stars and test it on the same half-B stars as
    the hybrid model. Writes work/detector/ only: correction.json and the products stay as they are."""
    from .spike_stats import field_exposures
    work = Path(work)
    out_dir = work / "detector"
    dirs = {k: out_dir / k for k in ("stamps", "grids", "images")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    reference = S._reference_path(args)
    prep = S.prepare(args.raw, args.master, args.external, work, log=log)
    psf_path = work / "stpsf_f158_wfi07.npz"
    base = S.SkyPSF.load(psf_path)
    ref_pa = float(base.provenance["reference_pa_v3"])
    # The stars and halves of the hybrid's own hold-out test (step_model): alternate stars in G order.
    stars, kind, half_a, test_ids = stack_stars(work, prep, S.load_master(args.master))
    hold = json.loads((work / "holdout.json").read_text())
    if test_ids != {p["star"]["star_id"] for p in hold["per_star"]}:
        raise ValueError("stack_stars.pkl and holdout.json do not hold the same hold-out stars; rerun the model step")
    members, missing, off = star_members(stars, field_exposures(args.raw, prep, ("F158",)), args.raw, dirs["stamps"])
    check_members(members, missing, off, args.raw)
    save_members(out_dir, members, off, log)
    versions = stpsf_versions(reference)
    todo, n_stamps = stale_stamps(members, reference, versions)
    log(f"detector model: {len(stars)} stars, {sum(map(len, members.values()))} star-exposure pairs, "
        f"{n_stamps} stamps ({len(todo)} to compute)")
    rolls = {i["name"]: i["rolls"]["pa_v3_mean"] - ref_pa for i in prep["infos"]}
    grids = stack_grid_paths(dirs["grids"], stars)
    inputs = {s["star_id"]: grid_inputs(members[s["star_id"]], rolls[Path(s["mosaic"]).name], versions) for s in stars}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        _run(pool, _stamp_job, todo, log, "STPSF stamps")
        jobs = [(members[i], rolls[Path(s["mosaic"]).name], DETECTOR["holdout_outer_radius_px"], grids[i], inputs[i])
                for s in stars for i in [s["star_id"]]
                if not grid_is_current(grids[i], DETECTOR["holdout_outer_radius_px"], inputs[i])]
        _run(pool, _grid_job, jobs, log, "star models")

    # Only half A is stacked here; the test stars' images are not used before the test.
    records = out_dir / "images_A.json"
    jobs = image_jobs(prep, [s for s in stars if s["star_id"] in half_a[kind[s["star_id"]]]], kind, grids, args.master, ref_pa,
                      dirs["images"])
    made_from = image_inputs(jobs, inputs, S.sha256(args.master))
    if is_cached(records, made_from):
        recs = json.loads(records.read_text())
    else:
        forget(records)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            recs = [r for res in _run(pool, _image_worker, jobs, log, "stack mosaics") for r in res]
        records.write_text(json.dumps(S._jsonable(recs), indent=1))
        mark(records, made_from)
    recs = sorted(recs, key=lambda r: r["star"]["star_id"])
    a = {k: [r for r in recs if r["star"]["star_id"] in half_a[k]] for k in half_a}
    log(f"half A: {len(a['wings'])} of {len(half_a['wings'])} wing and {len(a['core'])} of {len(half_a['core'])} core stars")
    model = build_model(a["wings"], a["core"])
    save_model(out_dir / "model_A.npz", model)
    with np.load(work / "stack_A.npz") as z:
        corr_hybrid = S.measure_correction(base, z["mean"], z["cnt"], z["sem"])
    jobs = []
    for (_, mosaic), ss in by_mosaic([s for s in stars if s["star_id"] in test_ids], kind).items():
        _, others = S._mosaic_stars(prep, Path(mosaic).name)
        jobs.append((mosaic, [{k: s[k] for k in ("star_id", "mag", "ra", "dec", "x", "y")} for s in ss], others,
                     str(psf_path), corr_hybrid, str(work / "stack_A.npz"), str(out_dir / "model_A.npz"),
                     {s["star_id"]: grids[s["star_id"]] for s in ss}, str(args.master), ref_pa))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        out = [r for res in _run(pool, _holdout_worker, jobs, log, "hold-out mosaics") for r in res]
    fitted = len(out)
    out = sorted((r for r in out if all(m in r for m in MODELS)), key=lambda r: r["star"]["star_id"])
    res = {"settings": DETECTOR, "n_test": len(test_ids), "n_fitted": fitted, "n_all_models": len(out),
           "n_train": {k: len(v) for k, v in a.items()}, "summary": S._holdout_summary(out, models=MODELS),
           "verdict": compare(out), "paired_vs_hybrid": {m: compare(out, new=m)["ratios"] for m in MODELS if m != "hybrid"},
           "paired_vs_stpsf_det": compare(out, ref="stpsf_det")["ratios"],
           "systematic": S._systematic_table(out, model="det_hybrid"), "per_star": out}
    (out_dir / "holdout.json").write_text(json.dumps(S._jsonable(res), indent=1))
    for m, v in res["summary"].items():
        log(f"  {m}: " + ", ".join(f"{k}={v[k]['median_rms']:.2f}" for k in v))
    log(f"verdict: {json.dumps(res['verdict']['checks'])} adopt={res['verdict']['adopt']}")
    return res


# ---------------------------------------------------------------- production model

def grid_radius(mag, r_sub):
    """Outer-grid radius (px): past the old mask and `grid_radius_margin` x the star's largest subtraction
    radius in the earlier fits (the crest falls at least as r^-2 there, so that allows for twice the
    amplitude). A star that was never fitted (`r_sub` None) gets the full grid."""
    full = S.SPIKES["stpsf"]["outer"]["radius_mosaic_px"]
    if r_sub is None:
        return full
    r_old = float(S.old_mask_radius_arcsec(mag)) / S.MOSAIC_SCALE_ARCSEC
    want = max(DETECTOR["min_grid_radius_px"], 1.1 * r_old, DETECTOR["grid_radius_margin"] * r_sub)
    return int(min(full, np.ceil(want)))


def grid_is_large_enough(entry, radius):
    """Whether a star's grids exist and reach `radius` (a grid from an earlier run may be smaller)."""
    if not all(Path(entry[p]).exists() for p in ("inner", "outer")):
        return False
    with open(entry["outer"], "rb") as f:
        np.lib.format.read_magic(f)
        shape = np.lib.format.read_array_header_1_0(f)[0]
    return (shape[0] - 1) / 2 / S.SPIKES["stpsf"]["outer"]["out_oversample"] >= radius


def grid_is_current(entry, radius, inputs):
    return grid_is_large_enough(entry, radius) and is_cached(entry["inner"], inputs)


def link_source_files(src, work):
    """Bring the source run's inputs into a new work directory. `prepare.pkl` is copied, because `S.prepare`
    rewrites it in place when the mosaic list changes; the STPSF file is only ever read, so a link will do."""
    import os
    import shutil
    if not (work / "prepare.pkl").exists():
        shutil.copy2(src / "prepare.pkl", work / "prepare.pkl")
    name = "stpsf_f158_wfi07.npz"
    if not (work / name).exists():
        try:
            os.link(src / name, work / name)
        except OSError:
            shutil.copy2(src / name, work / name)


# The settings that make the model which the hold-out test judged.
JUDGED = ("grid_xy", "stack_radius_px", "core_radius_px", "residual_radius_px", "taper_px", "holdout_outer_radius_px",
          "clip_sigma", "clip_tolerance", "rule")


def check_verdict(hold):
    """Refuse a hold-out result that failed, or that was reached with other model settings."""
    if not hold["verdict"]["adopt"]:
        raise ValueError("the detector model did not pass its hold-out rule")
    changed = [k for k in JUDGED if digest(hold["settings"].get(k)) != digest(DETECTOR[k])]
    if changed:
        raise ValueError(f"the hold-out test was run with other settings ({', '.join(changed)}); rerun detector-holdout")


def step_detector_model(args, work, report, log=S._log):
    """Production model from all stack stars, and the grids of every star-mosaic pair, for a new work directory.

    Reads the hybrid run given by --transfer-from (stars, halves, hold-out verdict) and writes `work`, which
    the fit, validate, products and report steps then use like any other. Refuses if the hold-out rule failed.
    """
    import shutil
    from .spike_stats import field_exposures
    src, work = Path(args.transfer_from), Path(work)
    if src.resolve() == work.resolve():
        raise ValueError("--work must be a new directory: the source run's products are kept")
    hold = json.loads((src / "detector" / "holdout.json").read_text())
    check_verdict(hold)
    work.mkdir(parents=True, exist_ok=True)
    link_source_files(src, work)
    prep = S.prepare(args.raw, args.master, args.external, work, log=log)
    psf_path = work / "stpsf_f158_wfi07.npz"
    ref_pa = float(S.SkyPSF.load(psf_path).provenance["reference_pa_v3"])
    out_dir = work / "detector"
    for k in ("grids", "images"):
        (out_dir / k).mkdir(parents=True, exist_ok=True)

    reference = S._reference_path(args)
    versions = stpsf_versions(reference)
    exposures = field_exposures(args.raw, prep, ("F158",))
    stamp_dir = src / "detector" / "stamps"
    rolls = {i["name"]: i["rolls"]["pa_v3_mean"] - ref_pa for i in prep["infos"]}

    # 1. Stack stars: half A's images exist; fit half B's with their hold-out grids. The source run is only
    # read, so anything there that no longer matches its inputs is refused, not remade.
    stars, kind, half_a, _ = stack_stars(src, prep, S.load_master(args.master))
    members, missing, off = star_members(stars, exposures, args.raw, stamp_dir)
    check_members(members, missing, off, args.raw)
    inputs = {s["star_id"]: grid_inputs(members[s["star_id"]], rolls[Path(s["mosaic"]).name], versions) for s in stars}
    grids = stack_grid_paths(src / "detector" / "grids", stars)
    old = [i for i in inputs if not grid_is_current(grids[i], DETECTOR["holdout_outer_radius_px"], inputs[i])]
    master_sha = S.sha256(args.master)

    def jobs_for(ss):
        return image_jobs(prep, ss, kind, grids, args.master, ref_pa, out_dir / "images")

    records_a = src / "detector" / "images_A.json"
    if old or not is_cached(records_a, image_inputs(jobs_for([s for s in stars if s["star_id"] in half_a[kind[s["star_id"]]]]),
                                                    inputs, master_sha)):
        raise ValueError(f"{src / 'detector'} was not made from the present inputs ({len(old)} star grids differ); "
                         "rerun detector-holdout")
    records = out_dir / "images_all.json"
    made_from = image_inputs(jobs_for(stars), inputs, master_sha)
    if is_cached(records, made_from):
        recs = json.loads(records.read_text())
    else:
        forget(records)
        recs = json.loads(records_a.read_text())
        done = {r["star"]["star_id"] for r in recs}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            new = [r for res in _run(pool, _image_worker, jobs_for([s for s in stars if s["star_id"] not in done]), log,
                                     "stack mosaics") for r in res]
        recs = [dict(r, kind=kind[r["star"]["star_id"]]) for r in recs + new]
        records.write_text(json.dumps(S._jsonable(recs), indent=1))
        mark(records, made_from)
    recs = sorted(recs, key=lambda r: r["star"]["star_id"])
    by_kind = {k: [r for r in recs if r["kind"] == k] for k in ("wings", "core")}
    log(f"stack: {len(by_kind['wings'])} wing and {len(by_kind['core'])} core stars")
    model_path = out_dir / "model.npz"
    model = build_model(by_kind["wings"], by_kind["core"])
    save_model(model_path, model)

    # 2. Grids for every star that touches a mosaic, sized from the earlier fits.
    r_sub = {}
    for f in (src / "fits").glob("*.json"):
        for s in json.loads(f.read_text())["fits"]:
            if s.get("fit"):
                r_sub[s["star_id"]] = max(s["r_sub"], r_sub.get(s["star_id"], 0.0))
    ids = sorted({i for v in prep["per_mosaic"].values() for i in v})
    targets = [prep["targets"][i] for i in ids]
    members, missing, off = star_members(targets, exposures, args.raw, stamp_dir, nearest_for_gaps=True)
    check_members(members, missing, off, args.raw)
    save_members(out_dir, members, off, log)
    todo, _ = stale_stamps(members, reference, versions)
    old = [j for j in todo if Path(j[-1]).exists()]
    if old:
        raise ValueError(f"{len(old)} STPSF stamps in {stamp_dir} were made from other inputs; rerun detector-holdout")
    index, jobs = {}, []
    for info in prep["infos"]:
        roll = rolls[info["name"]]
        for i in prep["per_mosaic"][info["name"]]:
            t = prep["targets"][i]
            key = f"{info['name']}|{t['star_id']}"
            stem = out_dir / "grids" / f"{Path(info['name']).stem}_{t['star_id'].replace(':', '_')}"
            entry = {p: f"{stem}_{p}.npy" for p in ("inner", "outer")}
            radius = grid_radius(t["mag"], r_sub.get(t["star_id"]))
            index[key] = entry | {"outer_radius_px": radius, "n_exposures": len(members[t["star_id"]]),
                                  "edge_arcsec": members[t["star_id"]][0].get("edge_arcsec")}
            made_from = grid_inputs(members[t["star_id"]], roll, versions)
            if not grid_is_current(entry, radius, made_from):
                jobs.append((members[t["star_id"]], roll, radius, entry, made_from))
    need = sum(8 * e["outer_radius_px"] ** 2 * 2 + 4.1e6 for e in index.values())
    free = shutil.disk_usage(work).free
    log(f"{len(index)} star-mosaic models ({len(jobs)} to build), {need / 1e9:.1f} GB in all; {free / 1e9:.0f} GB free; "
        f"{sum(e['edge_arcsec'] is not None for e in index.values())} of them in detector gaps")
    if jobs and free - need < args.min_free_gb * 1e9:
        raise OSError(f"the grids would leave less than {args.min_free_gb:g} GB free")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        _run(pool, _stamp_job, todo, log, "STPSF stamps")
        _run(pool, _grid_job, jobs, log, "star models")
    index_path = out_dir / "index.json"
    index_path.write_text(json.dumps(index, indent=1))

    # 3. correction.json and holdout.json in the form the later steps read.
    correction = model["correction"] | {
        "systematic": hold["systematic"],
        "detector": {"model": str(model_path.resolve()), "model_sha256": S.sha256(model_path),
                     "index": str(index_path.resolve()), "index_sha256": S.sha256(index_path)},
        "provenance": {"stack_stars": len(by_kind["wings"]), "core_stars": len(by_kind["core"]),
                       "hold_out": "model from half A (alternate stars in G order), tested on half B", "source": str(src)}}
    (work / "correction.json").write_text(json.dumps(S._jsonable(correction), indent=1))
    (work / "holdout.json").write_text(json.dumps({**hold, "bins_px": S.HOLDOUT_BINS}, indent=1))
    return correction
