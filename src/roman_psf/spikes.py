"""Bright-star PSF and diffraction-spike subtraction for the F158 L3 mosaics.

The model is physical first: an STPSF F158 optical PSF for one detector is integrated over the
detector pixel, spread over the drizzle footprint (pixfrac 1), rotated onto the sky with that
detector's GWCS Jacobian and integrated over the 0.055 arcsec mosaic pixel. A smooth empirical
correction, a function of radius only and separate for spike and between-spike pixels, is then
measured from the field's own stars. Nothing in the correction can vary on the scale of a point
source or a galaxy.

All models live in one "canonical" sky frame: 0.055 arcsec pixels, +x towards west and +y towards
north, which is the frame of the mosaic at its projection reference point. Each mosaic maps into it
with its local Jacobian (a rotation of at most a few degrees from meridian convergence plus the
exposure roll offset).

Raw mosaics are read only. Products (star-subtracted cut-outs with WCS, the original ERR/weight/
context planes, a model-uncertainty plane, an unreliable-pixel mask and fitted parameters) are
written outside Git.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

MOSAIC_SCALE_ARCSEC = 0.055
NJY_PER_DATA_PIXEL = (MOSAIC_SCALE_ARCSEC / 206264.80624709636) ** 2 * 1e15  # 1 MJy/sr over one mosaic pixel
AB_ZEROPOINT_NJY = 31.4

# Every setting used by the pipeline. The run manifest records this table.
SPIKES = {
    "stpsf": {"filter": "F158", "detector": "WFI07", "detector_xy": [2044, 2044], "nlambda": 10,
              "temperature_k": 5000.0, "jitter_sigma_arcsec": 0.008,
              "inner": {"fov_detector_px": 257, "oversample": 4, "out_oversample": 2, "radius_mosaic_px": 250},
              "outer": {"fov_detector_px": 1601, "oversample": 2, "out_oversample": 1, "radius_mosaic_px": 1560},
              "blend_mosaic_px": [200, 240]},
    "targets": {"gaia_or_f158_brighter_than": 17.0, "merge_radius_arcsec": 1.0},
    "fit": {"min_radius_px": 4.0, "core_nan_dilate_px": 4, "max_fit_radius_px": 700, "max_pixels": 120000, "centroid_pixels": 30000,
            "model_error_fraction": 0.10, "clip_sigma": 4.0, "clip_grow_px": 2, "iterations": 3,
            "source_mask_min_px": 4.0, "source_mask_r50_scale": 2.5, "source_mask_pad_px": 3.0,
            "source_mask_max_px": 60.0,
            "centroid_search_px": 3.0, "seed": 20261210},
    "subtract": {"stop_fraction_of_sky_sigma": 0.1, "grid_edge_fraction_of_sky_sigma": 0.2},
    "empirical": {"radius_px": 1024, "stack_g_range": [8.0, 15.5], "core_f158_range": [16.0, 19.0],
                  "core_radius_px": 40, "max_core_stars": 60, "isolation_arcsec": 8.0, "clip_sigma": 3.0,
                  "radial_bins_per_decade": 24, "min_radius_px": 3.0, "spike_threshold": 3.0},
    "detect": {"kernel_fwhm_px": 3.64, "kernel_size": 15, "snr_threshold": 5.0, "npixels": 9,
               "deblend_nlevels": 32, "deblend_contrast": 0.001, "background_box_px": 64,
               "background_filter": 3, "note": "romancal 1.2.0 source_catalog: kernel_fwhm 0.2\", "
                                               "snr_threshold 5, npixels 9, deblend True"},
    "match_radius_arcsec": 0.3,
    "hybrid_taper_px": [120, 180],
    "old_mask": {"base_arcsec": 6.0, "ref_mag": 16.0, "max_arcsec": 90.0,
                 "rule": "firstlook.bright_star_mask: radius x2.5 per 2 mag brighter than ref_mag"},
    # Spikes of the brightest stars beyond the model's radius: flagged and left out, never subtracted. Set
    # from the excess of detections missing in master_l3 along those spikes (Fornax A): it ends near 6,500 px
    # at G 7.1 and 4,500 px at G 7.3, within 100 px of the crest; near 3,000 px and 64 px at G 8.6; none at G > 9.
    "distant_spike": {"r_in_px": 1560, "tiers": [{"brighter_than": 8.0, "r_out_px": 7000, "half_width_px": 100},
                                                 {"brighter_than": 9.0, "r_out_px": 4000, "half_width_px": 64}]},
}


def old_mask_radius_arcsec(mag):
    cfg = SPIKES["old_mask"]
    return np.clip(cfg["base_arcsec"] * 2.5 ** ((cfg["ref_mag"] - np.asarray(mag, float)) / 2),
                   cfg["base_arcsec"], cfg["max_arcsec"])


def mag_to_data_flux(mag):
    """AB magnitude -> summed mosaic data units (MJy/sr x pixels)."""
    return 10 ** (-0.4 * (np.asarray(mag, float) - AB_ZEROPOINT_NJY)) / NJY_PER_DATA_PIXEL


def data_flux_to_mag(flux):
    flux = np.asarray(flux, float) * NJY_PER_DATA_PIXEL
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flux > 0, AB_ZEROPOINT_NJY - 2.5 * np.log10(flux), np.nan)


def sha256(path, chunk=1 << 22):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------- geometry

def sky_jacobian(wcs, x, y, step=1.0):
    """2x2 matrix of sky offsets (arcsec east, arcsec north) per pixel step in x (column 0) and y."""
    def world(px, py):
        try:
            return np.array(wcs.forward_transform(px, py), dtype=float)
        except AttributeError:
            return np.array(wcs(px, py), dtype=float)

    p0, px, py = world(x, y), world(x + step, y), world(x, y + step)
    c = np.cos(np.radians(p0[1]))

    def offset(p):
        dra = (p[0] - p0[0] + 180.0) % 360.0 - 180.0
        return np.array([dra * c * 3600.0, (p[1] - p0[1]) * 3600.0]) / step

    return np.column_stack([offset(px), offset(py)])


def canonical_from_sky():
    """Canonical pixels per arcsec (east, north): +x west, +y north, 0.055 arcsec pixels."""
    return np.diag([-1.0, 1.0]) / MOSAIC_SCALE_ARCSEC


def rotation(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def mosaic_to_canonical(wcs, x, y, roll_offset_deg=0.0):
    """Canonical pixels per mosaic pixel at (x, y), including an exposure-roll offset.

    A roll offset rotates the PSF on the sky; expressing mosaic offsets in the frame of a PSF built
    for the reference roll means rotating them the other way.
    """
    m = canonical_from_sky() @ sky_jacobian(wcs, x, y)
    if roll_offset_deg:
        # Position angles grow from north (+y) through east (-x): counter-clockwise in the canonical
        # frame. A PSF taken at a roll larger by d is the reference PSF turned by +d, so offsets are
        # turned by -d before the reference model is evaluated.
        m = rotation(-roll_offset_deg) @ m
    return m


def mosaic_exposures(meta):
    """Per-exposure detector, aperture PA and exposure time of a mosaic's resample members."""
    iw = meta["individual_image_meta"]
    det = [str(d) for d in iw["instrument"]["detector"]]
    pa = np.asarray(iw["pointing"]["pa_aperture"], float)
    pv3 = np.asarray(iw["pointing"]["pa_v3"], float)
    exptime = np.asarray(iw["exposure"]["effective_exposure_time"], float)
    return [{"detector": d, "pa_aperture": float(a), "pa_v3": float(v), "exptime": float(t)}
            for d, a, v, t in zip(det, pa, pv3, exptime)]


def roll_summary(exposures, bin_deg=0.5):
    """Distinct rolls (PA_V3 rounded to `bin_deg`) with exposure counts and the exposure-weighted mean."""
    pv3 = np.array([e["pa_v3"] for e in exposures])
    t = np.array([e["exptime"] for e in exposures])
    keys = np.round(pv3 / bin_deg) * bin_deg
    rolls = [{"pa_v3": float(k), "n_exposures": int(np.sum(keys == k)), "exptime": float(t[keys == k].sum())}
             for k in np.unique(keys)]
    return {"n_exposures": len(exposures), "distinct_rolls": rolls,
            "pa_v3_mean": float(np.average(pv3, weights=t)), "pa_v3_spread": float(np.ptp(pv3)),
            "detectors": sorted({e["detector"] for e in exposures})}


# ---------------------------------------------------------------- STPSF sky model

def _box_transfer(shape, width):
    """Fourier transfer function of a centred 2-D box `width` samples wide (exact for any width)."""
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    return np.sinc(fy * width) * np.sinc(fx * width)


def _fft_filter(image, transfer):
    return np.fft.irfft2(np.fft.rfft2(image) * transfer, s=image.shape)


def optical_to_canonical(overdist, oversample, det_to_canonical, out_oversample, radius_px):
    """Mosaic ePSF in the canonical frame from an STPSF OVERDIST stamp.

    `overdist` holds flux per (1/oversample)^2 detector-pixel cell. The detector pixel response and
    the pixfrac=1 drizzle footprint are both one detector pixel wide and aligned with the detector,
    so the detector-frame density is convolved with that box twice before resampling. After
    resampling to the canonical grid (`out_oversample` samples per mosaic pixel) the result is
    averaged over one mosaic pixel. Values are the fraction of the total flux that falls in one
    mosaic pixel centred at each offset (an ePSF), so summing integer-pixel samples gives the
    captured flux fraction.
    """
    from scipy.ndimage import map_coordinates

    density = overdist * oversample ** 2  # flux per detector pixel^2
    density = _fft_filter(density, _box_transfer(density.shape, oversample) ** 2)
    n = int(2 * radius_px * out_oversample + 1)
    c_out = (n - 1) / 2
    u = (np.arange(n) - c_out) / out_oversample
    ux, uy = np.meshgrid(u, u)
    inv = np.linalg.inv(det_to_canonical)  # detector px per canonical px
    vx = inv[0, 0] * ux + inv[0, 1] * uy
    vy = inv[1, 0] * ux + inv[1, 1] * uy
    c_in = (np.array(overdist.shape) - 1) / 2
    sampled = map_coordinates(density, [c_in[0] + vy * oversample, c_in[1] + vx * oversample],
                              order=3, mode="constant", cval=0.0)
    sampled = _fft_filter(sampled, _box_transfer(sampled.shape, out_oversample))
    mosaic_pixel_area = 1.0 / abs(np.linalg.det(det_to_canonical))  # detector px^2 per mosaic px
    epsf = sampled * mosaic_pixel_area
    outside = np.hypot(ux, uy) > radius_px
    epsf[outside] = 0.0
    return np.maximum(epsf, 0.0)


def stpsf_optical(cfg, part, reference_path):
    """STPSF OVERDIST for the configured detector and stamp ("inner" or "outer")."""
    import stpsf
    import synphot
    from astropy import units
    from synphot.models import BlackBodyNorm1D

    p = cfg[part]
    with stpsf.conf.set_temp("STPSF_PATH", str(reference_path)):
        _, reference_version = stpsf.utils.get_stpsf_data_path(data_version_min=stpsf.DATA_VERSION_MIN,
                                                                return_version=True)
        wfi = stpsf.roman.WFI()
        wfi.detector = cfg["detector"]
        wfi.filter = cfg["filter"]
        wfi.detector_position = tuple(cfg["detector_xy"])
        wfi.options["parity"] = "odd"
        wfi.options["jitter"] = "gaussian"
        wfi.options["jitter_sigma"] = cfg["jitter_sigma_arcsec"]
        spectrum = synphot.SourceSpectrum(BlackBodyNorm1D, temperature=cfg["temperature_k"] * units.K)
        with wfi.calc_psf(fov_pixels=p["fov_detector_px"], oversample=p["oversample"], nlambda=cfg["nlambda"],
                          source=spectrum, normalize="first") as psf:
            overdist = np.array(psf["OVERDIST"].data, dtype=float)
            provenance = {"stpsf_version": stpsf.__version__, "reference_version": reference_version,
                          "reference_path": str(reference_path), "pixelscale_arcsec": float(wfi.pixelscale),
                          "captured_fraction": float(overdist.sum()), "part": part, **p}
    return overdist, provenance


@dataclass
class SkyPSF:
    """Inner (finely sampled) and outer (mosaic-sampled) ePSF grids in the canonical frame.

    `correction` optionally holds the smooth empirical correction: radial bin edges and the
    multiplicative factors for spike and between-spike pixels.
    """

    inner: np.ndarray
    inner_oversample: int
    outer: np.ndarray
    outer_oversample: int
    blend: tuple
    provenance: dict = field(default_factory=dict)
    correction: dict | None = None
    _coeffs: dict = field(default_factory=dict, repr=False)

    def _coeff(self, name):
        if name not in self._coeffs:
            from scipy.ndimage import spline_filter
            self._coeffs[name] = spline_filter(getattr(self, name), order=3)
        return self._coeffs[name]

    @property
    def radius(self):
        return (self.outer.shape[0] - 1) / (2 * self.outer_oversample)

    def _grid(self, name, dx, dy):
        from scipy.ndimage import map_coordinates
        grid = getattr(self, name)
        os = getattr(self, f"{name}_oversample")
        c = (grid.shape[0] - 1) / 2
        return map_coordinates(self._coeff(name), [c + dy * os, c + dx * os], order=3, mode="constant",
                               cval=0.0, prefilter=False)

    def physical(self, dx, dy):
        """STPSF-only value at canonical offsets (ePSF, fraction of total flux per mosaic pixel)."""
        dx, dy = np.broadcast_arrays(np.asarray(dx, float), np.asarray(dy, float))
        r = np.hypot(dx, dy)
        out = np.zeros(dx.shape)
        lo, hi = self.blend
        inner = r < hi
        outer = (r >= lo) & (r <= self.radius)
        vi = self._grid("inner", dx[inner], dy[inner]) if inner.any() else 0.0
        vo = self._grid("outer", dx[outer], dy[outer]) if outer.any() else 0.0
        w_in = np.clip((hi - r) / (hi - lo), 0.0, 1.0)
        out[inner] += w_in[inner] * vi
        out[outer] += (1 - w_in[outer]) * vo
        return np.maximum(out, 0.0)

    def spike_weight(self, dx, dy, value=None):
        """1 on spikes, 0 between them: the STPSF value against the azimuthal median at that radius.

        Called without `value`, the offsets are sky offsets and the warp is applied first.
        """
        dx, dy = np.broadcast_arrays(np.asarray(dx, float), np.asarray(dy, float))
        if value is None:
            dx, dy = self.warp(dx, dy)
            value = self.physical(dx, dy)
        prof = self.provenance.get("azimuthal_median")
        if prof is None:
            return np.zeros(dx.shape)
        edges, med = np.asarray(prof["edges"]), np.asarray(prof["median"])
        r = np.hypot(dx, dy)
        base = np.interp(np.log10(np.maximum(r, edges[0])), np.log10(edges[:-1] * np.sqrt(edges[1:] / edges[:-1])),
                         med)
        thr = SPIKES["empirical"]["spike_threshold"]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(base > 0, value / base, 0.0)
        return np.clip((ratio - 1.0) / (thr - 1.0), 0.0, 1.0)

    def _per_spike(self, table, lr, th_phys):
        """Interpolate a (n_spike, n_radius) table at log-radius `lr` for each pixel's nearest spike."""
        c = self.correction
        theta = np.asarray(c["theta"], float)
        diff = np.abs((th_phys[..., None] - theta + 180.0) % 360.0 - 180.0)
        k = np.argmin(diff, axis=-1)
        cent = np.log10(np.asarray(table["r"], float))
        vals = np.asarray(table["values"], float)
        out = np.empty(lr.shape)
        for j in range(len(theta)):
            sel = k == j
            if sel.any():
                out[sel] = np.interp(lr[sel], cent, vals[j])
        return out

    def factor(self, dx, dy, value=None):
        """Smooth multiplicative correction at (already warped) offsets: per-spike crest factors on
        the spikes, one radial factor between them."""
        c = self.correction
        if not c or "between" not in c:
            return np.ones(np.broadcast(dx, dy).shape)
        dx, dy = np.broadcast_arrays(np.asarray(dx, float), np.asarray(dy, float))
        r = np.hypot(dx, dy)
        lr = np.log10(np.maximum(r, c["r_min"]))
        f_off = np.interp(lr, np.log10(np.asarray(c["between"]["r"], float)), c["between"]["values"])
        w = self.spike_weight(dx, dy, value)
        on = w > 0
        out = f_off.copy()
        if on.any():
            th = np.degrees(np.arctan2(dy[on], dx[on])) % 360.0
            f_on = self._per_spike(c["spike"], lr[on], th)
            out[on] = w[on] * f_on + (1 - w[on]) * f_off[on]
        return out

    def warp(self, dx, dy):
        """Offsets moved by the measured warp, so that the model's spikes follow the data's.

        The warp is a smooth function of radius and position angle: spike k (STPSF direction
        theta_k) is turned by delta_k(r), interpolated linearly in log radius and, between spikes,
        linearly in angle. Radii are unchanged.
        """
        w = (self.correction or {}).get("warp")
        dx, dy = np.broadcast_arrays(np.asarray(dx, float), np.asarray(dy, float))
        if not w:
            return dx, dy
        theta = np.asarray(w["theta"], float)
        rc = np.log10(np.asarray(w["r"], float))
        delta = np.asarray(w["delta"], float)  # (n_spike, n_r)
        r = np.hypot(dx, dy)
        lr = np.log10(np.maximum(r, 1.0))
        # delta_k at each pixel's radius, for every spike
        dk = np.stack([np.interp(lr, rc, delta[j]) for j in range(len(theta))], axis=-1)
        th = np.degrees(np.arctan2(dy, dx)) % 360.0
        order = np.argsort(theta)
        theta, dk = theta[order], dk[..., order]
        target = theta + dk  # where the data's spikes are, per pixel radius
        # piecewise-linear periodic interpolation of delta over angle, pixel by pixel
        n = len(theta)
        tt = np.concatenate([target[..., -1:] - 360.0, target, target[..., :1] + 360.0], axis=-1)
        dd = np.concatenate([dk[..., -1:], dk, dk[..., :1]], axis=-1)
        j = np.sum(tt <= th[..., None], axis=-1) - 1
        j = np.clip(j, 0, n)
        t0 = np.take_along_axis(tt, j[..., None], -1)[..., 0]
        t1 = np.take_along_axis(tt, (j + 1)[..., None], -1)[..., 0]
        d0 = np.take_along_axis(dd, j[..., None], -1)[..., 0]
        d1 = np.take_along_axis(dd, (j + 1)[..., None], -1)[..., 0]
        f = np.clip((th - t0) / np.maximum(t1 - t0, 1e-9), 0, 1)
        d = d0 + f * (d1 - d0)
        t = np.radians(th - d)
        return r * np.cos(t), r * np.sin(t)

    def _single(self, dx, dy):
        if not self.correction:
            return self.physical(dx, dy)
        dx, dy = self.warp(dx, dy)
        value = self.physical(dx, dy)
        return value * self.factor(dx, dy, value)

    def __call__(self, dx, dy):
        """Model at canonical offsets, averaged over the exposure rolls set by `set_rolls`."""
        rolls = getattr(self, "_rolls", None)
        if not rolls:
            return self._single(dx, dy)
        dx, dy = np.broadcast_arrays(np.asarray(dx, float), np.asarray(dy, float))
        out = np.zeros(dx.shape)
        for d, w in rolls:
            if d:
                rx, ry = rotation(-d) @ np.vstack([dx.ravel(), dy.ravel()])
                out += w * self._single(rx.reshape(dx.shape), ry.reshape(dx.shape))
            else:
                out += w * self._single(dx, dy)
        return out

    def set_rolls(self, offsets, weights=None, resolution=0.04):
        """Average the model over roll offsets (deg, relative to the mosaic's mean), weighted by
        exposure count (or `weights`); offsets are grouped at `resolution` degrees."""
        offsets = np.asarray(offsets, float)
        weights = np.ones(len(offsets)) if weights is None else np.asarray(weights, float)
        keys = np.round(offsets / resolution) * resolution
        groups = [(float(k), float(weights[keys == k].sum())) for k in np.unique(keys)]
        tot = sum(w for _, w in groups)
        self._rolls = [(k, w / tot) for k, w in groups]
        return self

    def max_profile(self, radii, n_angles=720):
        """Azimuthal maximum of the model at each radius (the spike crest), for subtraction radii."""
        t = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
        rr, tt = np.meshgrid(np.asarray(radii, float), t, indexing="ij")
        return self(rr * np.cos(tt), rr * np.sin(tt)).max(axis=1)

    def spike_angles(self, r_range=(60, 400), step=0.1):
        """Directions (degrees from canonical +x, counter-clockwise, 0-360) of the spike crests."""
        from scipy.ndimage import uniform_filter1d
        t = np.radians(np.arange(0, 360, step))
        radii = np.geomspace(r_range[0], min(r_range[1], self.radius - 1), 24)
        rr, tt = np.meshgrid(radii, t, indexing="ij")
        v = self.physical(rr * np.cos(tt), rr * np.sin(tt))
        v = v / np.median(v, axis=1, keepdims=True)
        prof = uniform_filter1d(np.median(v, axis=0), 3, mode="wrap")
        n = len(prof)
        w = int(round(3 / step))
        peaks = [i for i in range(n) if prof[i] == max(prof[(i + k) % n] for k in range(-w, w + 1)) and prof[i] > 2]
        return np.degrees(t[peaks])

    def save(self, path):
        np.savez_compressed(path, inner=self.inner, outer=self.outer,
                            meta=json.dumps({"inner_oversample": self.inner_oversample,
                                             "outer_oversample": self.outer_oversample, "blend": list(self.blend),
                                             "provenance": self.provenance, "correction": self.correction}))

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            return cls(z["inner"], meta["inner_oversample"], z["outer"], meta["outer_oversample"],
                       tuple(meta["blend"]), meta["provenance"], meta["correction"])

    def with_correction(self, correction):
        return SkyPSF(self.inner, self.inner_oversample, self.outer, self.outer_oversample, self.blend,
                      self.provenance, correction, self._coeffs)


def _azimuthal_median(psf, bins_per_decade=24, r_max=None):
    r_max = r_max or psf.radius
    edges = np.geomspace(1.0, r_max, int(np.log10(r_max) * bins_per_decade) + 1)
    centres = np.sqrt(edges[1:] * edges[:-1])
    t = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    rr, tt = np.meshgrid(centres, t, indexing="ij")
    v = psf.physical(rr * np.cos(tt), rr * np.sin(tt))
    return {"edges": edges.tolist(), "median": np.median(v, axis=1).tolist()}


def build_stpsf(cal_path, reference_path, cache_path=None, cfg=None, log=print):
    """The STPSF sky ePSF in the canonical frame, using `cal_path`'s GWCS for the detector orientation."""
    import asdf

    cfg = cfg or SPIKES["stpsf"]
    if cache_path is not None and Path(cache_path).exists():
        return SkyPSF.load(cache_path)
    with asdf.open(cal_path, lazy_load=True, memmap=False) as af:
        meta = af["roman"]["meta"]
        if str(meta["instrument"]["detector"]).upper() != cfg["detector"] or \
                str(meta["instrument"]["optical_element"]).upper() != cfg["filter"]:
            raise ValueError(f"{cal_path} is not a {cfg['detector']} {cfg['filter']} exposure")
        x, y = cfg["detector_xy"]
        j_det = sky_jacobian(meta["wcs"], float(x), float(y))
        pa_ref = float(meta["pointing"]["pa_aperture"])
        pv3_ref = float(meta["pointing"]["pa_v3"])
    det_to_can = canonical_from_sky() @ j_det
    grids, prov = {}, {"reference_exposure": Path(cal_path).name, "reference_pa_aperture": pa_ref,
                       "reference_pa_v3": pv3_ref, "detector_to_canonical": det_to_can.tolist(),
                       "config": cfg}
    for part in ("inner", "outer"):
        log(f"STPSF {part} stamp: {cfg[part]['fov_detector_px']} detector px, oversample {cfg[part]['oversample']}")
        over, p = stpsf_optical(cfg, part, reference_path)
        grids[part] = optical_to_canonical(over, cfg[part]["oversample"], det_to_can, cfg[part]["out_oversample"],
                                           cfg[part]["radius_mosaic_px"])
        prov[part] = p
    psf = SkyPSF(grids["inner"], cfg["inner"]["out_oversample"], grids["outer"], cfg["outer"]["out_oversample"],
                 tuple(cfg["blend_mosaic_px"]), prov)
    psf.provenance["azimuthal_median"] = _azimuthal_median(psf)
    yy, xx = np.mgrid[-60:61, -60:61]
    psf.provenance["captured_fraction_r60"] = float(psf.physical(xx, yy).sum())
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        psf.save(cache_path)
    return psf


# ---------------------------------------------------------------- per-star fit

@dataclass
class Star:
    """One target star in one mosaic (pixel coordinates are mosaic pixels)."""

    star_id: str
    ra: float
    dec: float
    mag: float
    mag_source: str
    x: float
    y: float
    gaia_source_id: int | None = None


def source_mask(shape, x0, y0, src_x, src_y, src_r):
    """Boolean mask of circles around catalogued sources (cut-out pixel coordinates)."""
    mask = np.zeros(shape, dtype=bool)
    src_x, src_y = np.asarray(src_x, float), np.asarray(src_y, float)
    for sx, sy, r in zip(src_x - x0, src_y - y0, np.broadcast_to(src_r, src_x.shape)):
        ix0, ix1 = int(max(0, np.floor(sx - r))), int(min(shape[1], np.ceil(sx + r) + 1))
        iy0, iy1 = int(max(0, np.floor(sy - r))), int(min(shape[0], np.ceil(sy + r) + 1))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        yy, xx = np.ogrid[iy0:iy1, ix0:ix1]
        mask[iy0:iy1, ix0:ix1] |= (xx - sx) ** 2 + (yy - sy) ** 2 <= r * r
    return mask


def core_radius(data, x, y, r_max=200):
    """Radius (px) of the unusable (non-finite) region around (x, y): 0 for an unsaturated star."""
    from scipy.ndimage import label
    xi, yi = int(round(x)), int(round(y))
    h = r_max
    y0, x0 = max(0, yi - h), max(0, xi - h)
    patch = ~np.isfinite(data[y0:yi + h + 1, x0:xi + h + 1])
    cy, cx = yi - y0, xi - x0
    if not (0 <= cy < patch.shape[0] and 0 <= cx < patch.shape[1]):
        return 0.0
    if not patch[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3].any():
        return 0.0
    lab, _ = label(patch)
    ids = np.unique(lab[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3])
    ids = ids[ids > 0]
    yy, xx = np.nonzero(np.isin(lab, ids))
    return float(np.max(np.hypot(xx - (x - x0), yy - (y - y0)))) if len(xx) else 0.0


@dataclass
class FitResult:
    amplitude: float
    x: float
    y: float
    background: tuple
    covariance: np.ndarray | None
    chi2_reduced: float
    n_pixels: int
    r_in: float
    r_out: float
    n_clipped: int
    converged: bool
    message: str = ""

    def as_dict(self):
        out = {k: getattr(self, k) for k in ("amplitude", "x", "y", "chi2_reduced", "n_pixels", "r_in", "r_out",
                                             "n_clipped", "converged", "message")}
        out["background"] = list(map(float, self.background))
        out["parameter_std"] = (None if self.covariance is None else
                                dict(zip(("amplitude", "b0", "bx", "by"),
                                         np.sqrt(np.maximum(np.diag(self.covariance), 0)).tolist())))
        return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in out.items()}


def _linear_solve(design, data, sigma):
    a = design / sigma[:, None]
    b = data / sigma
    coef, *_ = np.linalg.lstsq(a, b, rcond=None)
    resid = b - a @ coef
    try:
        cov = np.linalg.inv(a.T @ a)
    except np.linalg.LinAlgError:
        cov = None
    return coef, float(resid @ resid), cov


def fit_star(data, err, usable, psf, to_canonical, x0, y0, *, r_in, r_out, cfg=None, others_model=None, rng=None):
    """Fit amplitude, sub-pixel centre and a plane background to the unsaturated wing and spike pixels.

    `data`, `err` and `usable` are a cut-out; (x0, y0) is the first guess in cut-out pixels.
    `to_canonical` maps cut-out pixel offsets into the PSF frame. Pixels inside `r_in` (the saturated
    core plus a margin), outside `r_out`, or not `usable` (non-finite, flagged, or other catalogued
    sources) are excluded. Pixel weights include a fractional model error so that the bright inner
    wings do not dominate. The centre is searched with the linear parameters solved exactly at each
    trial position; pixels deviating by more than `clip_sigma` are clipped (grown by `clip_grow_px`)
    and the fit repeated. `others_model` (same shape) holds already-fitted neighbours to subtract.
    """
    from scipy.ndimage import binary_dilation
    from scipy.optimize import minimize

    cfg = cfg or SPIKES["fit"]
    rng = rng or np.random.default_rng(cfg["seed"])
    yy, xx = np.indices(data.shape)
    r0 = np.hypot(xx - x0, yy - y0)
    base = usable & np.isfinite(data) & np.isfinite(err) & (err > 0) & (r0 >= r_in) & (r0 <= r_out)
    target = data - (others_model if others_model is not None else 0.0)
    clipped = np.zeros(data.shape, dtype=bool)
    state = {"x": x0, "y": y0}
    coef = None
    cov = None
    chi2 = np.nan
    message = ""
    for it in range(cfg["iterations"]):
        sel = base & ~clipped
        idx = np.flatnonzero(sel)
        if len(idx) < 30:
            return None
        if len(idx) > cfg["max_pixels"]:
            # Keep every pixel near the star and on spikes; subsample the rest uniformly.
            idx = rng.choice(idx, cfg["max_pixels"], replace=False)
        py, px = np.unravel_index(idx, data.shape)
        d = target.flat[idx]
        e = err.flat[idx]
        xc, yc = (px - x0), (py - y0)

        def design(cx, cy):
            ox, oy = px - cx, py - cy
            cxy = to_canonical @ np.vstack([ox, oy])
            p = psf(cxy[0], cxy[1])
            return p, np.column_stack([p, np.ones_like(p), xc / 100.0, yc / 100.0])

        def objective(c):
            p, a = design(*c)
            amp_guess = coef[0] if coef is not None else max(np.dot(p, d) / max(np.dot(p, p), 1e-30), 0)
            sigma = np.sqrt(e ** 2 + (cfg["model_error_fraction"] * amp_guess * p) ** 2)
            return _linear_solve(a, d, sigma)[1]

        lim = cfg["centroid_search_px"]
        # The centre search uses a random subset of the pixels; the linear parameters and the
        # clipping below use every selected pixel.
        full_sel = (px, py, d, e, xc, yc)
        if len(idx) > cfg["centroid_pixels"]:
            sub = rng.choice(len(idx), cfg["centroid_pixels"], replace=False)
            px, py, d, e, xc, yc = (a[sub] for a in full_sel)
        res = minimize(objective, [state["x"], state["y"]], method="Nelder-Mead",
                       options={"xatol": 0.01, "fatol": 1e-3, "maxiter": 300})
        px, py, d, e, xc, yc = full_sel
        cx, cy = res.x
        if abs(cx - x0) > lim or abs(cy - y0) > lim:
            message = "centre left the search box; first guess kept"
            cx, cy = x0, y0
        state = {"x": float(cx), "y": float(cy)}
        p, a = design(cx, cy)
        amp_guess = coef[0] if coef is not None else max(np.dot(p, d) / max(np.dot(p, p), 1e-30), 0)
        sigma = np.sqrt(e ** 2 + (cfg["model_error_fraction"] * amp_guess * p) ** 2)
        coef, chi2, cov = _linear_solve(a, d, sigma)
        # Clip on the full selection.
        full = np.flatnonzero(base)
        fy, fx = np.unravel_index(full, data.shape)
        cxy = to_canonical @ np.vstack([fx - cx, fy - cy])
        pf = psf(cxy[0], cxy[1])
        model = coef[0] * pf + coef[1] + coef[2] * (fx - x0) / 100.0 + coef[3] * (fy - y0) / 100.0
        sig = np.sqrt(err.flat[full] ** 2 + (cfg["model_error_fraction"] * coef[0] * pf) ** 2)
        bad = np.zeros(data.shape, dtype=bool)
        bad.flat[full] = np.abs(target.flat[full] - model) > cfg["clip_sigma"] * sig
        new = binary_dilation(bad, iterations=cfg["clip_grow_px"]) & base
        if it > 0 and np.array_equal(new, clipped):
            break
        clipped = new
    n = int(np.count_nonzero(base & ~clipped))
    return FitResult(float(coef[0]), state["x"], state["y"], tuple(map(float, coef[1:])), cov,
                     float(chi2 / max(len(d) - 6, 1)), n, float(r_in), float(r_out),
                     int(np.count_nonzero(clipped)), coef[0] > 0, message)


def render(psf, shape, x, y, amplitude, to_canonical, r_max, *, x0=0, y0=0):
    """amplitude x PSF on a cut-out grid, zero beyond `r_max`; returns (image, (y0, y1, x0, x1)) bounds."""
    xi0 = max(0, int(np.floor(x - r_max)) - x0)
    yi0 = max(0, int(np.floor(y - r_max)) - y0)
    xi1 = min(shape[1], int(np.ceil(x + r_max)) + 1 - x0)
    yi1 = min(shape[0], int(np.ceil(y + r_max)) + 1 - y0)
    if xi1 <= xi0 or yi1 <= yi0:
        return None, None
    yy, xx = np.mgrid[yi0:yi1, xi0:xi1]
    ox, oy = xx + x0 - x, yy + y0 - y
    inside = ox ** 2 + oy ** 2 <= r_max ** 2
    img = np.zeros(ox.shape)
    cxy = to_canonical @ np.vstack([ox[inside], oy[inside]])
    img[inside] = amplitude * psf(cxy[0], cxy[1])
    return img, (yi0, yi1, xi0, xi1)


def subtraction_radius(psf, amplitude, sky_sigma, cfg=None):
    """Radius where the model's spike crest drops below a fraction of the per-pixel sky noise.

    Returns (radius, beyond): `beyond` is True when the crest is still above it at the model's edge. A
    per-star grid (`truncated`) was cut a margin past the star's radius in an earlier fit; a crest that has
    dropped below `grid_edge_fraction_of_sky_sigma` by its edge is simply subtracted up to there.
    """
    cfg = cfg or SPIKES["subtract"]
    radii = np.geomspace(2, psf.radius, 200)
    crest = amplitude * psf.max_profile(radii, n_angles=1440)
    above = np.flatnonzero(crest > cfg["stop_fraction_of_sky_sigma"] * sky_sigma)
    if not len(above):
        return 2.0, False
    r = float(radii[above[-1]])
    beyond = bool(above[-1] == len(radii) - 1)
    if beyond and getattr(psf, "truncated", False) and crest[-1] <= cfg["grid_edge_fraction_of_sky_sigma"] * sky_sigma:
        beyond = False
    return min(r, psf.radius), beyond


# ---------------------------------------------------------------- detection

def detect(image, valid, cfg=None, rms=None):
    """Segmentation-based detection close to romancal 1.2.0 (Gaussian kernel FWHM 0.2", 5 sigma, 9 px,
    deblended). Returns a dict of arrays (x, y, flux, area, peak_snr) in image pixels, with `edge_px`, the
    distance from the centre to the nearest unusable pixel, and `touches_edge`, whether the segment borders
    one: the centre of a source cut by a mask is shifted, so it can miss its catalogue entry.
    """
    from scipy.ndimage import binary_dilation, distance_transform_edt
    from astropy.stats import SigmaClip
    from photutils.background import Background2D, MedianBackground
    from photutils.segmentation import SourceCatalog, deblend_sources, detect_sources, make_2dgaussian_kernel
    from astropy.convolution import convolve

    cfg = cfg or SPIKES["detect"]
    empty = {k: np.array([]) for k in ("x", "y", "flux", "area", "peak_snr", "edge_px", "touches_edge")}
    mask = ~(valid & np.isfinite(image))
    if mask.all():
        return empty
    box = min(cfg["background_box_px"], *image.shape)
    filled = np.where(mask, 0.0, image)
    try:
        bkg = Background2D(filled, box, mask=mask, filter_size=cfg["background_filter"],
                           sigma_clip=SigmaClip(3.0), bkg_estimator=MedianBackground(), exclude_percentile=50.0)
        back, brms = bkg.background, bkg.background_rms
    except ValueError:
        return empty
    if rms is not None:
        brms = rms
    sub = np.where(mask, 0.0, filled - back)
    kernel = make_2dgaussian_kernel(cfg["kernel_fwhm_px"], size=cfg["kernel_size"])
    conv = convolve(sub, kernel, mask=mask, normalize_kernel=True, nan_treatment="fill", fill_value=0.0)
    conv[mask] = 0.0
    threshold = cfg["snr_threshold"] * brms
    import warnings
    from photutils.utils.exceptions import NoDetectionsWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoDetectionsWarning)
        segm = detect_sources(conv, threshold, n_pixels=cfg["npixels"], mask=mask)
    if segm is None:
        return empty
    try:
        segm = deblend_sources(conv, segm, n_pixels=cfg["npixels"], n_levels=cfg["deblend_nlevels"],
                               contrast=cfg["deblend_contrast"])
    except ValueError:
        pass
    cat = SourceCatalog(sub, segm, convolved_data=conv, mask=mask)
    x = np.asarray(cat.x_centroid, float)
    y = np.asarray(cat.y_centroid, float)
    flux = np.asarray(cat.segment_flux, float)
    area = np.asarray(cat.area.value, float)
    peak = np.asarray(cat.max_value, float)
    yi = np.clip(np.round(y).astype(int), 0, image.shape[0] - 1)
    xi = np.clip(np.round(x).astype(int), 0, image.shape[1] - 1)
    return {"x": x, "y": y, "flux": flux, "area": area, "peak_snr": peak / np.maximum(brms[yi, xi], 1e-30),
            "edge_px": (distance_transform_edt(~mask) if mask.any() else np.full(mask.shape, np.inf))[yi, xi],
            "touches_edge": np.isin(cat.labels, np.unique(segm.data[binary_dilation(mask, np.ones((3, 3), bool)) & ~mask])),
            "segm": segm}


def aperture_flux(image, x, y, r, valid=None):
    """Plain circular-aperture sum (no background subtraction) and the unusable-pixel fraction."""
    out = np.full(len(x), np.nan)
    bad = np.zeros(len(x))
    for k, (cx, cy) in enumerate(zip(x, y)):
        x0, x1 = int(np.floor(cx - r)), int(np.ceil(cx + r)) + 1
        y0, y1 = int(np.floor(cy - r)), int(np.ceil(cy + r)) + 1
        if x0 < 0 or y0 < 0 or x1 > image.shape[1] or y1 > image.shape[0]:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        patch = image[y0:y1, x0:x1][inside]
        ok = np.isfinite(patch) & (valid[y0:y1, x0:x1][inside] if valid is not None else True)
        bad[k] = 1 - ok.mean()
        out[k] = np.nansum(np.where(ok, patch, 0.0)) / max(ok.mean(), 1e-9)
    return out, bad


def match(xa, ya, xb, yb, radius):
    """For each a, index of the nearest b within `radius` (or -1) and the separation."""
    from scipy.spatial import cKDTree
    if len(xb) == 0 or len(xa) == 0:
        return np.full(len(xa), -1), np.full(len(xa), np.nan)
    d, i = cKDTree(np.column_stack([xb, yb])).query(np.column_stack([xa, ya]), distance_upper_bound=radius)
    ok = np.isfinite(d)
    return np.where(ok, i, -1), np.where(ok, d, np.nan)


# ---------------------------------------------------------------- injection

def sersic_stamp(flux, r_e_px, n, ellipticity, theta, psf_kernel, size=41, oversample=5):
    """Sersic profile (total `flux`) integrated over pixels and convolved with a PSF kernel."""
    from astropy.modeling.models import Sersic2D
    from scipy.signal import fftconvolve

    m = size * oversample
    c = (m - 1) / 2
    yy, xx = np.mgrid[:m, :m]
    model = Sersic2D(amplitude=1.0, r_eff=r_e_px * oversample, n=n, x_0=c, y_0=c, ellip=ellipticity, theta=theta)
    img = model(xx, yy).reshape(size, oversample, size, oversample).sum(axis=(1, 3))
    img = fftconvolve(img, psf_kernel, mode="same")
    img = np.maximum(img, 0)
    return flux * img / img.sum()


def add_stamp(image, stamp, x, y):
    """Add `stamp` centred at fractional (x, y) with a sub-pixel Fourier shift; returns the bounds."""
    from scipy.ndimage import fourier_shift
    size = stamp.shape[0]
    h = size // 2
    xi, yi = int(np.floor(x)), int(np.floor(y))
    shifted = np.fft.ifft2(fourier_shift(np.fft.fft2(stamp), (y - yi, x - xi))).real
    y0, x0 = yi - h, xi - h
    sy0, sx0 = max(0, -y0), max(0, -x0)
    sy1 = size - max(0, y0 + size - image.shape[0])
    sx1 = size - max(0, x0 + size - image.shape[1])
    if sy1 <= sy0 or sx1 <= sx0:
        return
    image[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1] += shifted[sy0:sy1, sx0:sx1]


def point_stamp(psf, flux, to_canonical, size=41):
    h = size // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    cxy = to_canonical @ np.vstack([xx.ravel(), yy.ravel()])
    img = psf(cxy[0], cxy[1]).reshape(size, size)
    return flux * img / img.sum()


def manifest_header():
    from .firstlook import software_versions
    versions = software_versions()
    from importlib import metadata
    for name in ("photutils", "stpsf", "roman-datamodels"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "software": versions,
            "settings": SPIKES}


# ---------------------------------------------------------------- targets and mosaics

def load_master(path, columns=None):
    import pyarrow.parquet as pq
    cols = columns or ["source_id", "ra", "dec", "detected_F158", "F158_kron_abmag", "F158_is_extended",
                       "F158_fluxfrac_radius_50", "F158_snr_kron", "F158_psf_flux"]
    names = pq.read_schema(path).names
    t = pq.read_table(path, columns=[c for c in cols if c in names])
    return {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}


def build_targets(master, external_dir):
    """Gaia stars (moved to the Roman epoch) plus bright Roman point sources, as firstlook._context
    selects them; Roman entries within `merge_radius_arcsec` of a Gaia star are merged into it."""
    import pyarrow.parquet as pq
    from .external import propagate_gaia
    from .catalogs import unit_vectors, chord
    from scipy.spatial import cKDTree

    lim = SPIKES["targets"]["gaia_or_f158_brighter_than"]
    g = pq.read_table(Path(external_dir) / "gaia_dr3.parquet")
    g = {c: g[c].to_numpy(zero_copy_only=False) for c in g.column_names}
    gra, gdec = propagate_gaia(g)
    gmag = np.asarray(g["phot_g_mean_mag"], float)
    keep = np.isfinite(gmag) & (gmag < lim)
    rows = [{"star_id": f"gaia:{int(s)}", "ra": float(r), "dec": float(d), "mag": float(m), "mag_source": "Gaia G",
             "gaia_source_id": int(s), "gaia_g": float(m), "f158_kron": np.nan}
            for s, r, d, m in zip(g["source_id"][keep], gra[keep], gdec[keep], gmag[keep])]
    f158 = np.asarray(master["F158_kron_abmag"], float)
    bright = master["detected_F158"] & (f158 < lim) & ~master["F158_is_extended"].astype(bool)
    rra, rdec, rmag, rid = master["ra"][bright], master["dec"][bright], f158[bright], master["source_id"][bright]
    tree = cKDTree(unit_vectors([r["ra"] for r in rows], [r["dec"] for r in rows]))
    d, i = tree.query(unit_vectors(rra, rdec), distance_upper_bound=chord(SPIKES["targets"]["merge_radius_arcsec"]))
    n_merged = 0
    for k in range(len(rra)):
        if np.isfinite(d[k]):
            rows[i[k]]["f158_kron"] = float(rmag[k])
            n_merged += 1
        else:
            rows.append({"star_id": f"roman:{int(rid[k])}", "ra": float(rra[k]), "dec": float(rdec[k]),
                         "mag": float(rmag[k]), "mag_source": "F158 Kron", "gaia_source_id": None,
                         "gaia_g": np.nan, "f158_kron": float(rmag[k])})
    return rows, {"gaia_brighter_than": int(keep.sum()), "roman_bright_point_sources": int(bright.sum()),
                  "roman_merged_into_gaia": n_merged, "targets": len(rows)}


def mosaic_paths(raw_dir, band="f158"):
    return sorted(Path(raw_dir).glob(f"r[0-9][0-9][0-9][0-9][0-9]_p_*_{band}_coadd.asdf"))


def mosaic_info(path, coarse=25):
    """WCS, exposures, roll summary and a coarse coverage map (any weight > 0 per coarse cell)."""
    import asdf
    with asdf.open(path, lazy_load=True, memmap=True) as af:
        r = af["roman"]
        meta = r["meta"]
        exps = mosaic_exposures(meta)
        w = np.asarray(r["weight"])
        shape = w.shape
        h, wd = shape[0] // coarse * coarse, shape[1] // coarse * coarse
        cover = (w[:h, :wd] > 0).reshape(h // coarse, coarse, wd // coarse, coarse).any(axis=(1, 3))
        return {"path": str(path), "name": Path(path).name, "skycell": str(meta["wcsinfo"]["skycell_name"]),
                "shape": list(shape), "exposures": exps, "rolls": roll_summary(exps), "coverage": cover,
                "coarse": coarse}


def star_pixels(wcs, ra, dec):
    """Mosaic pixel positions without the bounding box (stars may lie off the mosaic)."""
    x, y = wcs.backward_transform(np.asarray(ra, float), np.asarray(dec, float))
    return np.asarray(x, float), np.asarray(y, float)


def touches(info, x, y, r_px):
    """True where a circle of radius r_px around (x, y) overlaps covered coarse cells."""
    cov = info["coverage"]
    c = info["coarse"]
    cy, cx = np.nonzero(cov)
    centres = np.column_stack([(cx + 0.5) * c, (cy + 0.5) * c])
    from scipy.spatial import cKDTree
    tree = cKDTree(centres)
    out = np.zeros(len(x), dtype=bool)
    for k, (px, py, r) in enumerate(zip(x, y, r_px)):
        if -r - c < px < info["shape"][1] + r + c and -r - c < py < info["shape"][0] + r + c:
            out[k] = len(tree.query_ball_point((px, py), r + c * 0.71)) > 0
    return out


class MosaicData:
    """Read-only view of one mosaic: data, err, weight and context arrays plus the GWCS."""

    def __init__(self, path, planes=("data", "err", "weight")):
        import asdf
        self.path = Path(path)
        with asdf.open(path, lazy_load=True, memmap=False) as af:
            r = af["roman"]
            self.wcs = r["meta"]["wcs"]
            self.meta_exposures = mosaic_exposures(r["meta"])
            self.skycell = str(r["meta"]["wcsinfo"]["skycell_name"])
            for name in planes:
                setattr(self, name, np.array(r[name]))
        self.usable = np.isfinite(self.data) & (self.weight > 0) & np.isfinite(self.err) & (self.err > 0)

    def to_canonical(self, x=None, y=None, reference_pa_v3=None):
        x = self.data.shape[1] / 2 if x is None else x
        y = self.data.shape[0] / 2 if y is None else y
        roll = 0.0
        if reference_pa_v3 is not None:
            roll = roll_summary(self.meta_exposures)["pa_v3_mean"] - reference_pa_v3
        return mosaic_to_canonical(self.wcs, x, y, roll)

    def crop(self, y0, y1, x0, x1):
        """A view of a rectangle of this mosaic, with the GWCS shifted to the crop origin."""
        from .firstlook import sliced_wcs
        c = object.__new__(MosaicData)
        c.path = self.path
        c.meta_exposures = self.meta_exposures
        c.skycell = self.skycell
        for name in ("data", "err", "weight", "usable", "context"):
            if hasattr(self, name):
                arr = getattr(self, name)
                setattr(c, name, arr[..., y0:y1, x0:x1])
        c.wcs = sliced_wcs(self.wcs, x0, y0, c.data.shape)
        c.origin = (x0, y0)
        c._sky = self.sky_sigma()
        return c

    def roll_offsets(self):
        """PA_V3 of each member exposure minus the exposure-weighted mean (deg)."""
        pv3 = np.array([e["pa_v3"] for e in self.meta_exposures])
        return pv3 - roll_summary(self.meta_exposures)["pa_v3_mean"]

    def sky_sigma(self):
        if getattr(self, "_sky", None) is not None:
            return self._sky
        e = self.err[self.usable]
        return float(np.median(e)) if e.size else np.nan


# ---------------------------------------------------------------- fitting stars in one mosaic

FLAG_NO_DATA = 1
FLAG_INSIDE_TRUST = 2
FLAG_MODEL_DOMINATED = 4
FLAG_BEYOND_MODEL = 8
FLAG_CORE_MARGIN = 16
FLAG_DISTANT_SPIKE = 32
FLAG_NAMES = {FLAG_NO_DATA: "no usable data (non-finite, zero weight, saturated core)",
              FLAG_INSIDE_TRUST: "inside the star's trust radius (subtraction not validated there)",
              FLAG_MODEL_DOMINATED: "model uncertainty exceeds the pixel error",
              FLAG_BEYOND_MODEL: "star still above the stop level at the model's outer radius",
              FLAG_CORE_MARGIN: "inside the fit's inner radius (saturated core plus margin)",
              FLAG_DISTANT_SPIKE: "on a spike of a very bright star beyond its model (not subtracted)"}


def catalogue_sources(master, md, exclude_ids=()):
    """Master-catalogue F158 sources on this mosaic: pixel x, y and a masking radius."""
    det = master["detected_F158"]
    x, y = star_pixels(md.wcs, master["ra"][det], master["dec"][det])
    inside = (x > -60) & (y > -60) & (x < md.data.shape[1] + 60) & (y < md.data.shape[0] + 60)
    cfg = SPIKES["fit"]
    r50 = np.nan_to_num(np.asarray(master["F158_fluxfrac_radius_50"], float)[det][inside], nan=0.1)
    r = np.clip(cfg["source_mask_r50_scale"] * r50 / MOSAIC_SCALE_ARCSEC + cfg["source_mask_pad_px"],
                cfg["source_mask_min_px"], cfg["source_mask_max_px"])
    ids = master["source_id"][det][inside]
    keep = ~np.isin(ids, np.asarray(list(exclude_ids), dtype=ids.dtype)) if len(exclude_ids) else np.ones(len(ids), bool)
    return {"x": x[inside][keep], "y": y[inside][keep], "r": r[keep], "source_id": ids[keep],
            "ra": master["ra"][det][inside][keep], "dec": master["dec"][det][inside][keep]}


def _cut(shape, x, y, r):
    x0, x1 = max(0, int(np.floor(x - r))), min(shape[1], int(np.ceil(x + r)) + 1)
    y0, y1 = max(0, int(np.floor(y - r))), min(shape[0], int(np.ceil(y + r)) + 1)
    return y0, y1, x0, x1


def fit_mosaic(md, stars, psf, sources, *, inject=None, sky_sigma=None, reference_pa_v3=None, log=None,
               fit_radius=None):
    """Fit every target star touching the mosaic, brightest first, and build the summed star model.

    `stars` is a list of dicts with star_id, mag, x, y (mosaic pixels). `sources` comes from
    `catalogue_sources`. `inject` (optional) is an image added to the data before anything is fitted.
    Returns (fits, model image, model-uncertainty image, flags image).
    """
    cfg = SPIKES["fit"]
    data = md.data.astype(float) if inject is None else md.data.astype(float) + inject
    err = md.err.astype(float)
    usable = md.usable
    sky_sigma = md.sky_sigma() if sky_sigma is None else sky_sigma
    to_can = md.to_canonical(reference_pa_v3=reference_pa_v3)
    model = np.zeros(data.shape)
    var = np.zeros(data.shape)
    flags = np.where(usable, 0, FLAG_NO_DATA).astype(np.uint16)
    models = psf
    order = np.argsort([s["mag"] for s in stars])
    fits = []
    rng = np.random.default_rng(cfg["seed"])
    for k in order:
        s = stars[k]
        psf = model_for(models, s)
        amp_guess = mag_to_data_flux(s["mag"])
        r_sub_guess, _ = subtraction_radius(psf, amp_guess, sky_sigma)
        r_out = min(fit_radius or cfg["max_fit_radius_px"], max(r_sub_guess, 30.0))
        y0, y1, x0, x1 = _cut(data.shape, s["x"], s["y"], r_out + 4)
        if y1 - y0 < 10 or x1 - x0 < 10:
            continue
        d = data[y0:y1, x0:x1]
        e = err[y0:y1, x0:x1]
        u = usable[y0:y1, x0:x1].copy()
        rc = core_radius(data, s["x"], s["y"]) if (0 <= s["x"] < data.shape[1] and 0 <= s["y"] < data.shape[0]) else 0.0
        r_in = max(cfg["min_radius_px"], rc + cfg["core_nan_dilate_px"]) if rc > 0 else 0.0
        # Mask catalogued sources away from the spikes (on-spike entries are mostly spike fragments
        # and are left to sigma clipping), and keep the star's own entry.
        sx, sy = sources["x"], sources["y"]
        near = (sx > x0 - 60) & (sx < x1 + 60) & (sy > y0 - 60) & (sy < y1 + 60)
        dist = np.hypot(sx - s["x"], sy - s["y"])
        cand = near & (dist > max(r_in, 3.0))
        if cand.any():
            off = to_can @ np.vstack([sx[cand] - s["x"], sy[cand] - s["y"]])
            on_spike = psf.spike_weight(off[0], off[1]) > 0.5
            idx = np.flatnonzero(cand)[~on_spike]
            u &= ~source_mask(u.shape, x0, y0, sx[idx], sy[idx], sources["r"][idx])
        # Fainter target stars inside the cut-out are masked; brighter ones are already in `model`.
        for j in order:
            o = stars[j]
            if o is s or o["mag"] < s["mag"]:
                continue
            if x0 - 50 < o["x"] < x1 + 50 and y0 - 50 < o["y"] < y1 + 50:
                u &= ~source_mask(u.shape, x0, y0, [o["x"]], [o["y"]],
                                  [min(40.0, max(10.0, 1.5 * old_mask_radius_arcsec(o["mag"]) / MOSAIC_SCALE_ARCSEC / 4))])
        others = model[y0:y1, x0:x1]
        try:
            fit = fit_star(d, e, u, psf, to_can, s["x"] - x0, s["y"] - y0, r_in=r_in, r_out=r_out, cfg=cfg,
                           others_model=others, rng=rng)
        except (ValueError, np.linalg.LinAlgError) as exc:
            fit = None
            if log:
                log(f"  {s['star_id']}: fit failed ({exc})")
        rec = {**{k2: s[k2] for k2 in s}, "core_radius_px": rc, "saturated": rc > 0, "r_in": r_in,
               "mosaic": md.path.name, "skycell": md.skycell}
        if getattr(psf, "keep_old_mask", False):
            rec["keep_old_mask"] = True
        if fit is None or not fit.converged:
            rec["fit"] = None
            fits.append(rec)
            continue
        fx, fy = fit.x + x0, fit.y + y0
        r_sub, beyond = subtraction_radius(psf, fit.amplitude, sky_sigma)
        if beyond and getattr(psf, "truncated", False):
            raise ValueError(f"{s['star_id']}: the star reaches the edge of its {psf.radius:.0f} px model grid; "
                             "rebuild it larger")
        img, b = render(psf, data.shape, fx, fy, fit.amplitude, to_can, r_sub)
        if img is not None:
            sl = (slice(b[0], b[1]), slice(b[2], b[3]))
            model[sl] += img
            sd_a = (fit.as_dict()["parameter_std"] or {}).get("amplitude") or 0.0
            frac = psf_systematic_fraction(psf, img.shape, fx - b[2], fy - b[0], to_can)
            var[sl] += (img / max(fit.amplitude, 1e-30) * sd_a) ** 2 + (frac * img) ** 2
            yy, xx = np.mgrid[b[0]:b[1], b[2]:b[3]]
            rr = np.hypot(xx - fx, yy - fy)
            flags[sl] |= np.where(rr < r_in, FLAG_CORE_MARGIN, 0).astype(np.uint16)
            if beyond:
                flags[sl] |= np.where(rr > psf.radius - 5, FLAG_BEYOND_MODEL, 0).astype(np.uint16)
        rec.update({"fit": fit.as_dict(), "x_fit": fx, "y_fit": fy, "r_sub": r_sub, "beyond_model": beyond,
                    "mag_fit_f158": float(data_flux_to_mag(fit.amplitude))})
        fits.append(rec)
        if log:
            log(f"  {s['star_id']} {s['mag']:.2f}: A={fit.amplitude:.4g} F158={rec['mag_fit_f158']:.2f} "
                f"r_in={r_in:.0f} r_sub={r_sub:.0f} chi2r={fit.chi2_reduced:.2f} n={fit.n_pixels}")
    unc = np.sqrt(var)
    flags |= np.where(unc > err, FLAG_MODEL_DOMINATED, 0).astype(np.uint16)
    return fits, model, unc, flags


def psf_systematic_fraction(psf, shape, x, y, to_can):
    """Fractional model uncertainty per pixel: the hold-out residual scatter when measured, else 10%."""
    sysf = (psf.correction or {}).get("systematic")
    if not sysf:
        return np.full(shape, SPIKES["fit"]["model_error_fraction"])
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    ox, oy = xx - x, yy - y
    cxy = to_can @ np.vstack([ox.ravel(), oy.ravel()])
    r = np.hypot(cxy[0], cxy[1])
    w = psf.spike_weight(cxy[0], cxy[1])
    lr = np.log10(np.maximum(r, 1.0))
    c = np.log10(np.asarray(sysf["centres"]))
    f = w * np.interp(lr, c, sysf["spike"]) + (1 - w) * np.interp(lr, c, sysf["between"])
    return f.reshape(shape)


# ---------------------------------------------------------------- empirical PSF

def best_mosaic_for(infos, ra, dec, box=100):
    """The mosaic whose coverage map is fullest around (ra, dec), with the star's pixel position."""
    best = None
    for info in infos:
        x, y = star_pixels(info["wcs"], [ra], [dec])
        x, y = float(x[0]), float(y[0])
        c = info["coarse"]
        cov = info["coverage"]
        if not (0 <= x < info["shape"][1] and 0 <= y < info["shape"][0]):
            continue
        i0, i1 = int(max(0, (y - box * 10) // c)), int(min(cov.shape[0], (y + box * 10) // c + 1))
        j0, j1 = int(max(0, (x - box * 10) // c)), int(min(cov.shape[1], (x + box * 10) // c + 1))
        frac = cov[i0:i1, j0:j1].mean() if (i1 > i0 and j1 > j0) else 0
        if not cov[min(int(y // c), cov.shape[0] - 1), min(int(x // c), cov.shape[1] - 1)]:
            continue
        if best is None or frac > best[0]:
            best = (frac, info, x, y)
    return None if best is None else best[1:]


def normalised_star(md, star, fit_x, fit_y, amplitude, background, psf_frame, to_can, radius, mask):
    """(data - plane) / amplitude resampled onto a canonical grid centred on the star (NaN where masked)."""
    from scipy.ndimage import map_coordinates
    n = 2 * radius + 1
    u = np.arange(n) - radius
    ux, uy = np.meshgrid(u, u)
    inv = np.linalg.inv(to_can)
    mx = fit_x + inv[0, 0] * ux + inv[0, 1] * uy
    my = fit_y + inv[1, 0] * ux + inv[1, 1] * uy
    y0, y1, x0, x1 = _cut(md.data.shape, fit_x, fit_y, radius * 1.05 + 3)
    d = md.data[y0:y1, x0:x1].astype(float)
    ok = mask[y0:y1, x0:x1] & np.isfinite(d)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    b0, bx, by = background
    plane = b0 + bx * (xx - star["x_ref"]) / 100.0 + by * (yy - star["y_ref"]) / 100.0
    d = np.where(ok, (d - plane) / amplitude, 0.0)
    coords = [my - y0, mx - x0]
    val = map_coordinates(d, coords, order=3, mode="constant", cval=0.0)
    bad = map_coordinates((~ok).astype(float), coords, order=1, mode="constant", cval=1.0)
    val[bad > 0.01] = np.nan
    return val.astype(np.float32)


def clipped_median_stack(cube, clip=3.0, chunk=128):
    """Per-pixel sigma-clipped (MAD) median and count over the first axis, computed in row chunks."""
    n, h, w = cube.shape
    med = np.full((h, w), np.nan, np.float32)
    cnt = np.zeros((h, w), np.int16)
    for i in range(0, h, chunk):
        c = cube[:, i:i + chunk]
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m = np.nanmedian(c, axis=0)
                s = 1.4826 * np.nanmedian(np.abs(c - m), axis=0)
                keep = np.abs(c - m) <= clip * np.maximum(s, 1e-12)
                c2 = np.where(keep, c, np.nan)
                med[i:i + chunk] = np.nanmedian(c2, axis=0)
                cnt[i:i + chunk] = np.sum(np.isfinite(c2), axis=0)
    return med, cnt


def weighted_stack(cube, amplitudes, sky_sigmas, clip=3.0, tolerance=0.3, chunk=96):
    """Inverse-variance weighted mean of normalised star images with robust clipping.

    Star i's normalised noise is sky_sigma_i / A_i, so bright stars dominate where they have data.
    Values further than `clip` x that noise plus `tolerance` x |median| from the per-pixel median
    are rejected. Returns (mean, count, standard error of the mean).
    """
    import warnings
    n, h, w = cube.shape
    sig = (np.asarray(sky_sigmas, float) / np.asarray(amplitudes, float))[:, None, None]
    wt = 1.0 / sig ** 2
    mean = np.full((h, w), np.nan, np.float32)
    cnt = np.zeros((h, w), np.int16)
    sem = np.full((h, w), np.nan, np.float32)
    for i in range(0, h, chunk):
        c = cube[:, i:i + chunk].astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(c, axis=0)
            keep = np.isfinite(c) & (np.abs(c - med) <= clip * sig + tolerance * np.abs(med))
            ww = np.where(keep, wt, 0.0)
            sw = ww.sum(axis=0)
            mean[i:i + chunk] = np.where(sw > 0, (ww * np.nan_to_num(c)).sum(axis=0) / np.maximum(sw, 1e-300), np.nan)
            cnt[i:i + chunk] = keep.sum(axis=0)
            sem[i:i + chunk] = np.where(sw > 0, 1 / np.sqrt(np.maximum(sw, 1e-300)), np.nan)
    return mean, cnt, sem


def stack_records(records):
    """Weighted stack (mean, count, standard error) of normalised star records from `_stack_worker`."""
    cube = np.stack([r["image"] for r in records])
    return weighted_stack(cube, [r["amplitude"] for r in records], [r["sky_sigma"] for r in records])


def merge_core(wing, core, min_count=3):
    """Put the unsaturated core-star stack into the centre of the wing/spike stack.

    Both stacks are normalised by the same STPSF fit amplitude. Inside the core stack's footprint,
    pixels where both have at least `min_count` stars get the inverse-variance mean; pixels the
    wing stack lacks (its stars are saturated there) take the core value. Returns
    (mean, count, sem) on the wing grid plus the number of pixels each source supplied.
    """
    mean, cnt, sem = (np.array(a, dtype=float) for a in wing)
    cm, cc, cs = (np.asarray(a, dtype=float) for a in core)
    n, k = mean.shape[0], cm.shape[0]
    o = (n - k) // 2
    sl = (slice(o, o + k), slice(o, o + k))
    wm, wc, ws = mean[sl], cnt[sl], sem[sl]
    core_ok = np.isfinite(cm) & (cc >= min_count) & np.isfinite(cs) & (cs > 0)
    wing_ok = np.isfinite(wm) & (wc >= min_count) & np.isfinite(ws) & (ws > 0)
    both = core_ok & wing_ok
    only_core = core_ok & ~wing_ok
    w1 = np.where(both, 1 / np.where(both, ws, 1) ** 2, 0)
    w2 = np.where(both, 1 / np.where(both, cs, 1) ** 2, 0)
    m = wm.copy()
    e = ws.copy()
    m[both] = (w1[both] * wm[both] + w2[both] * cm[both]) / (w1[both] + w2[both])
    e[both] = 1 / np.sqrt(w1[both] + w2[both])
    m[only_core] = cm[only_core]
    e[only_core] = cs[only_core]
    mean[sl], sem[sl] = m, e
    cnt[sl] = np.where(core_ok, wc * wing_ok + cc, wc)
    return (mean, cnt, sem), {"core_only_px": int(only_core.sum()), "combined_px": int(both.sum())}


def _profile_match(fs, fm, th0, r_lo, r_hi, *, search=2.0, half=2.5, step=0.02, min_radii=10, min_finite=0.8):
    """Similarity of a stack's spike to the model's, turned by each shift in +-`search` degrees.

    The whole (angle, radius) profile within `half` degrees of the spike is compared, not its highest
    point: a spike can split into two ridges further out, and the stack and the model need not agree on
    which one is higher. Returns (shifts, normalised correlation), or None when fewer than `min_radii`
    radii have stack data.
    """
    n = int(round(search / step))
    tt = np.arange(-n - int(round(half / step)), n + int(round(half / step)) + 1) * step
    rs = np.arange(r_lo, r_hi, 1.0)
    T, R = np.meshgrid(np.radians(th0 + tt), rs, indexing="ij")
    x, y = R * np.cos(T), R * np.sin(T)
    a, b = np.asarray(fs(x, y), float), np.asarray(fm(x, y), float)
    ok = np.isfinite(a).mean(axis=0) > min_finite
    if ok.sum() < min_radii:
        return None
    a, b = a[:, ok], b[:, ok]
    a = np.nan_to_num(a - np.nanmedian(a, axis=0))
    b = (b - np.median(b, axis=0))[n:len(tt) - n]
    shifts = np.arange(-n, n + 1)
    score = np.empty(len(shifts))
    for q, k in enumerate(shifts):
        w = a[n + k:len(tt) - n + k]
        den = np.sqrt((w ** 2).sum() * (b ** 2).sum())
        score[q] = (w * b).sum() / den if den > 0 else 0.0
    return shifts * step, score


def track_spike(fs, fm, th0, edges, *, max_jump=0.7, min_score_ratio=0.75):
    """Angle (deg) of one spike in the stack minus that in the model, per radial bin, inner bin first.

    Each bin takes the best profile match within `max_jump` degrees of the previous bin's angle.
    `max_jump` lies between the largest change seen along one ridge (about 0.65 deg) and the separation
    of the two ridges of a split spike (about 1.15 deg). If the best match over the full search range is
    clearly better than any inside the tolerance (score below `min_score_ratio` of it), the spike really
    jumps or the match is wrong: that raises ValueError instead of returning a misplaced spike. A bin
    without stack data keeps the previous angle. Returns (angles, scores).
    """
    delta, scores, prev = [], [], None
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = _profile_match(fs, fm, th0, lo, hi)
        if m is None:
            delta.append(prev)
            scores.append(0.0)
            continue
        shift, score = m
        near = np.ones(len(shift), bool) if prev is None else np.abs(shift - prev) <= max_jump + 1e-9
        i = np.flatnonzero(near)[int(np.argmax(score[near]))]
        best = int(np.argmax(score))
        if score[i] < min_score_ratio * score[best]:
            raise ValueError(f"spike at {th0:.1f} deg jumps from {prev:+.2f} to {shift[best]:+.2f} deg between radial "
                             f"bins at {lo:g} px (tolerance {max_jump} deg; match {score[best]:.2f} there, "
                             f"{score[i]:.2f} within tolerance)")
        prev = float(shift[i])
        delta.append(prev)
        scores.append(float(score[i]))
    first = next((d for d in delta if d is not None), 0.0)
    return np.array([first if d is None else d for d in delta]), np.array(scores)


def _crest_flux(fn, th, r_lo, r_hi, half=6.0, outer=(8.0, 12.0)):
    """Spike flux across the crest (lateral integral, local baseline removed), averaged over radius."""
    rs = np.arange(r_lo, r_hi, 1.0)
    offs = np.arange(-outer[1], outer[1] + 0.01, 0.5)
    R, O = np.meshgrid(rs, offs, indexing="ij")
    t = np.radians(th)
    v = fn(R * np.cos(t) - O * np.sin(t), R * np.sin(t) + O * np.cos(t))
    base = np.nanmedian(np.where(np.abs(O) >= outer[0], v, np.nan), axis=1, keepdims=True)
    inner = np.abs(O) <= half
    return float(np.nanmean(np.nansum(np.where(inner, v - base, 0.0), axis=1)) * 0.5)


def measure_correction(psf, stack, count, sem=None, *, warp_edges=(100, 180, 320, 560, 1000),
                       flux_edges=None, r_min=3.0, min_count=3, between_snr=5.0, between_r_max=450.0,
                       spike_r_range=(60, 400), max_jump=0.7):
    """Smooth empirical correction to the STPSF sky model, measured on a stack.

    1. Warp: for each STPSF spike, the angle that best matches the model's spike profile to the
       stack's, in a few radial bins (`warp_edges`), followed outwards (`track_spike`; raises if a
       spike jumps by more than `max_jump` degrees); held constant inside the first and beyond the
       last bin.
    2. Spike factors: per spike and log-radius bin, lateral crest flux of the stack over that of
       the warped model; median-filtered over 3 bins and clipped to [0.1, 5].
    3. Between-spike factor: per log-radius bin, summed stack over summed warped model on pixels
       with zero spike weight. Bins whose difference from 1 is below `between_snr` standard errors
       (from `sem`) keep a factor of 1. Beyond `between_r_max` the stack's level is degenerate
       with each star's fitted background plane, so the factor is held at its last value there.
    """
    from scipy.ndimage import median_filter
    radius = (stack.shape[0] - 1) // 2
    good_stack = np.where(count >= min_count, stack, np.nan)
    fs = grid_function(good_stack)
    theta = psf.spike_angles(r_range=spike_r_range)
    model_fn = psf.physical
    centres_w = np.sqrt(np.asarray(warp_edges[1:], float) * np.asarray(warp_edges[:-1], float))
    delta, score = (np.array(v) for v in zip(*(track_spike(fs, model_fn, th, warp_edges, max_jump=max_jump)
                                               for th in theta)))
    corr = {"r_min": r_min, "theta": theta.tolist(),
            "warp": {"theta": theta.tolist(), "r": centres_w.tolist(), "delta": delta.tolist(),
                     "match_score": score.tolist(), "max_jump_deg": max_jump, "method": "whole-profile match (v2)"}}
    warped = psf.with_correction({"warp": corr["warp"], "theta": theta.tolist()})
    flux_edges = np.asarray(flux_edges if flux_edges is not None else np.geomspace(20, radius, 13))
    cf = np.sqrt(flux_edges[1:] * flux_edges[:-1])
    fac = np.ones((len(theta), len(cf)))
    for j, th in enumerate(theta):
        for k in range(len(cf)):
            # Crest direction in the stack at this radius: STPSF angle plus the warp.
            d = np.interp(np.log10(cf[k]), np.log10(centres_w), delta[j])
            num = _crest_flux(fs, th + d, flux_edges[k], flux_edges[k + 1])
            den = _crest_flux(lambda x, y: warped._single(x, y), th + d, flux_edges[k], flux_edges[k + 1])
            fac[j, k] = num / den if den > 0 and np.isfinite(num) else np.nan
        ok = np.isfinite(fac[j])
        fac[j] = np.interp(np.arange(len(cf)), np.flatnonzero(ok), fac[j][ok]) if ok.any() else 1.0
        fac[j] = np.clip(median_filter(fac[j], 3, mode="nearest"), 0.1, 5.0)
    corr["spike"] = {"r": cf.tolist(), "values": fac.tolist()}
    # Between spikes.
    u = np.arange(stack.shape[0]) - radius
    ux, uy = np.meshgrid(u, u)
    r = np.hypot(ux, uy)
    wx, wy = warped.warp(ux, uy)
    phys = psf.physical(wx, wy)
    w = psf.spike_weight(wx, wy, phys)
    edges = np.geomspace(r_min, radius, int(np.log10(radius / r_min) * SPIKES["empirical"]["radial_bins_per_decade"]) + 1)
    cb = np.sqrt(edges[1:] * edges[:-1])
    fb = np.ones(len(cb))
    snr = np.zeros(len(cb))
    good = np.isfinite(good_stack) & (w == 0)
    for k in range(len(cb)):
        m = good & (r >= edges[k]) & (r < edges[k + 1])
        if m.sum() < 20 or phys[m].sum() <= 0:
            continue
        num, den = good_stack[m].sum(), phys[m].sum()
        err = np.sqrt(np.nansum(sem[m] ** 2)) if sem is not None else 0.0
        snr[k] = abs(num - den) / err if err > 0 else np.inf
        if snr[k] >= between_snr:
            fb[k] = num / den
    fb = np.clip(median_filter(fb, 3, mode="nearest"), 0.2, 5.0)
    last = np.flatnonzero(cb <= between_r_max)
    if len(last):
        fb[cb > between_r_max] = fb[last[-1]]
    corr["between"] = {"r": cb.tolist(), "values": fb.tolist(), "snr": snr.tolist()}
    return corr


def spike_angle_offsets(image_fn, angles, r_range=(150, 700), half_width=8.0):
    """Angle (deg, counter-clockwise) between each spike crest in an image and the given directions.

    `image_fn(dx, dy)` returns the image at canonical offsets. The crest's transverse centroid is
    measured at many radii; its slope against radius is the angular offset.
    """
    out = []
    rs = np.arange(r_range[0], r_range[1], 5.0)
    offs = np.arange(-half_width, half_width + 0.01, 0.5)
    rr, oo = np.meshgrid(rs, offs, indexing="ij")
    for th in angles:
        t = np.radians(th)
        dx = rr * np.cos(t) - oo * np.sin(t)
        dy = rr * np.sin(t) + oo * np.cos(t)
        v = image_fn(dx, dy)
        v = v - np.nanmedian(v, axis=1, keepdims=True)
        v = np.clip(v, 0, None)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.nansum(v * oo, axis=1) / np.nansum(v, axis=1)
        good = np.isfinite(c) & (np.nansum(v, axis=1) > 0)
        if good.sum() > 10:
            out.append(float(np.degrees(np.arctan(np.polyfit(rs[good], c[good], 1)[0]))))
        else:
            out.append(np.nan)
    return np.array(out)


def grid_function(image):
    """Interpolating function over a centred image (canonical offsets in pixels)."""
    from scipy.ndimage import map_coordinates
    c = (image.shape[0] - 1) / 2
    filled = np.nan_to_num(image)

    def fn(dx, dy):
        return map_coordinates(filled, [c + dy, c + dx], order=1, mode="constant", cval=np.nan)
    return fn


@dataclass
class EmpiricalPSF:
    """The stacked image as a model. Inside `taper[0]` the stack alone; between the taper radii a
    linear blend; beyond `taper[1]` (or outside the stack) the fallback (STPSF + correction).
    Without a taper the stack is used out to its edge."""

    stack: np.ndarray
    fallback: SkyPSF
    taper: tuple | None = None

    def __post_init__(self):
        from scipy.ndimage import spline_filter
        filled = np.array(self.stack, dtype=float)
        n = filled.shape[0]
        u = np.arange(n) - (n - 1) / 2
        ux, uy = np.meshgrid(u, u)
        miss = ~np.isfinite(filled)
        filled[miss] = self.fallback._single(ux[miss], uy[miss])
        self._c = spline_filter(filled, order=3)
        edge = (n - 1) / 2 - 2
        self.r_stack, self.r_fallback = (self.taper if self.taper else (edge - 1, edge))

    @property
    def radius(self):
        return self.fallback.radius

    @property
    def correction(self):
        return self.fallback.correction

    def set_rolls(self, offsets, weights=None, resolution=0.04):
        self.fallback.set_rolls(offsets, weights, resolution)
        return self

    def __call__(self, dx, dy):
        from scipy.ndimage import map_coordinates
        dx, dy = np.broadcast_arrays(np.asarray(dx, float), np.asarray(dy, float))
        r = np.hypot(dx, dy)
        w = np.clip((self.r_fallback - r) / (self.r_fallback - self.r_stack), 0.0, 1.0)
        out = np.zeros(dx.shape)
        use_stack = w > 0
        use_fb = w < 1
        if use_stack.any():
            c = (self._c.shape[0] - 1) / 2
            out[use_stack] += w[use_stack] * map_coordinates(self._c, [c + dy[use_stack], c + dx[use_stack]],
                                                             order=3, prefilter=False)
        if use_fb.any():
            out[use_fb] += (1 - w[use_fb]) * self.fallback(dx[use_fb], dy[use_fb])
        return np.maximum(out, 0.0)

    def spike_weight(self, dx, dy, value=None):
        return self.fallback.spike_weight(dx, dy)

    def max_profile(self, radii, n_angles=720):
        t = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
        rr, tt = np.meshgrid(np.asarray(radii, float), t, indexing="ij")
        return self(rr * np.cos(tt), rr * np.sin(tt)).max(axis=1)


class RotatedPSF:
    """A model turned by `deg` on the sky (counter-clockwise in the canonical frame, i.e. the way the
    PSF turns when PA_V3 grows by `deg`). Used to carry a model built at one field's reference roll to
    another field's: deg = destination reference PA_V3 - source reference PA_V3.

    The canonical frame is north-up sky (canonical_from_sky); each field's models sit at that field's
    own reference roll, so a model from another field must be turned before it is used.
    """

    def __init__(self, model, deg, fixed_rolls=False):
        """fixed_rolls: the model already holds its exposure rolls, so set_rolls does nothing."""
        self.model, self.deg, self.fixed_rolls = model, float(deg), bool(fixed_rolls)
        self._inv = rotation(-self.deg)

    def _back(self, dx, dy):
        dx, dy = np.broadcast_arrays(np.asarray(dx, float), np.asarray(dy, float))
        rx, ry = self._inv @ np.vstack([dx.ravel(), dy.ravel()])
        return rx.reshape(dx.shape), ry.reshape(dx.shape)

    @property
    def radius(self):
        return self.model.radius

    @property
    def correction(self):
        return self.model.correction

    def set_rolls(self, offsets, weights=None, resolution=0.04):
        if not self.fixed_rolls:
            self.model.set_rolls(offsets, weights, resolution)
        return self

    def __call__(self, dx, dy):
        return self.model(*self._back(dx, dy))

    def _single(self, dx, dy):
        inner = getattr(self.model, "_single", self.model)
        return inner(*self._back(dx, dy))

    def spike_weight(self, dx, dy, value=None):
        return self.model.spike_weight(*self._back(dx, dy))

    def physical(self, dx, dy):
        return self.model.physical(*self._back(dx, dy))

    def spike_angles(self, r_range=(60, 400), step=0.1):
        return (np.asarray(self.model.spike_angles(r_range, step)) + self.deg) % 360.0

    def max_profile(self, radii, n_angles=720):
        return self.model.max_profile(radii, n_angles)  # an azimuthal maximum does not change on rotation


def rotate_correction(correction, deg):
    """A smooth correction measured in one frame, expressed in a frame where the PSF is turned by `deg`:
    every spike direction moves by `deg`; radial tables are unchanged."""
    if not correction:
        return correction
    c = json.loads(json.dumps(correction))
    if "theta" in c:
        c["theta"] = [(float(t) + deg) % 360.0 for t in c["theta"]]
    if c.get("warp"):
        c["warp"]["theta"] = [(float(t) + deg) % 360.0 for t in c["warp"]["theta"]]
    return c


def turned_grid(psf, name, deg):
    """One of a SkyPSF's grids resampled so that the PSF is turned by `deg` (counter-clockwise)."""
    grid = getattr(psf, name)
    os = getattr(psf, f"{name}_oversample")
    n = grid.shape[0]
    u = (np.arange(n) - (n - 1) / 2) / os
    ux, uy = np.meshgrid(u, u)
    bx, by = rotation(-deg) @ np.vstack([ux.ravel(), uy.ravel()])
    return np.maximum(psf._grid(name, bx.reshape(n, n), by.reshape(n, n)), 0.0)


def angle_mismatch(a, b):
    """Median distance (deg) from each direction in `a` to the nearest direction in `b`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return np.nan
    d = np.abs((a[:, None] - b[None, :] + 180.0) % 360.0 - 180.0)
    return float(np.median(d.min(axis=1)))


def load_model(psf_path, correction):
    """The model used for fitting: STPSF, STPSF + correction, or (with correction['hybrid']) the
    empirical stack near the core blended into STPSF + correction further out. With
    correction['detector'] it is a detector_model.StarModels, which holds one model per star."""
    if correction and correction.get("detector"):
        from .detector_model import StarModels
        return StarModels.load(psf_path, correction)
    base = SkyPSF.load(psf_path)
    if not correction:
        return base
    model = base.with_correction(correction)
    hy = correction.get("hybrid")
    if hy:
        with np.load(hy["stack"]) as z:
            model = EmpiricalPSF(z["mean"], model, tuple(hy["taper"]))
    return model


def mosaic_model(psf_path, correction, md):
    """`load_model` for one mosaic: its exposure rolls set and, for per-star models, its star list chosen."""
    psf = load_model(psf_path, correction)
    if hasattr(psf, "bind"):
        psf.bind(md.path.name)
    psf.set_rolls(md.roll_offsets())
    return psf


def model_for(psf, star):
    """The model of one star: the star's own where models are per star, else the common one."""
    return psf.for_star(star) if hasattr(psf, "for_star") else psf


def neighbour_mask(shape, x0, y0, star, others, *, scale=0.5, min_px=15.0, max_px=600.0, fainter_px=20.0):
    """Mask other target stars: a brightness-scaled radius for comparable or brighter ones, a small
    one for much fainter ones."""
    m = np.zeros(shape, dtype=bool)
    for o in others:
        if o["star_id"] == star["star_id"]:
            continue
        if o["mag"] < star["mag"] + 4:
            r = float(np.clip(scale * old_mask_radius_arcsec(o["mag"]) / MOSAIC_SCALE_ARCSEC, min_px, max_px))
        else:
            r = fainter_px
        if -r < o["x"] - x0 < shape[1] + r and -r < o["y"] - y0 < shape[0] + r:
            m |= source_mask(shape, x0, y0, [o["x"]], [o["y"]], [r])
    return m


def fit_single(md, star, others, psf, sources, to_can, *, r_out=700, neighbour_scale=0.25):
    """Fit one star with its neighbours and off-spike catalogue sources masked (no neighbour models)."""
    cfg = SPIKES["fit"]
    y0, y1, x0, x1 = _cut(md.data.shape, star["x"], star["y"], r_out + 4)
    d = md.data[y0:y1, x0:x1].astype(float)
    e = md.err[y0:y1, x0:x1].astype(float)
    u = md.usable[y0:y1, x0:x1].copy()
    rc = core_radius(md.data, star["x"], star["y"])
    r_in = max(cfg["min_radius_px"], rc + cfg["core_nan_dilate_px"]) if rc > 0 else 0.0
    u &= ~off_spike_source_mask(u.shape, x0, y0, star, sources, psf, to_can, r_in)
    u &= ~neighbour_mask(u.shape, x0, y0, star, others, scale=neighbour_scale)
    fit = fit_star(d, e, u, psf, to_can, star["x"] - x0, star["y"] - y0, r_in=r_in, r_out=r_out, cfg=cfg)
    return fit, (x0, y0), rc, r_in


def off_spike_source_mask(shape, x0, y0, star, sources, psf, to_can, r_in):
    sx, sy = sources["x"], sources["y"]
    near = (sx > x0 - 60) & (sx < x0 + shape[1] + 60) & (sy > y0 - 60) & (sy < y0 + shape[0] + 60)
    dist = np.hypot(sx - star["x"], sy - star["y"])
    cand = near & (dist > max(r_in, 3.0))
    if not cand.any():
        return np.zeros(shape, dtype=bool)
    off = to_can @ np.vstack([sx[cand] - star["x"], sy[cand] - star["y"]])
    on_spike = psf.spike_weight(off[0], off[1]) > 0.5
    idx = np.flatnonzero(cand)[~on_spike]
    return source_mask(shape, x0, y0, sx[idx], sy[idx], sources["r"][idx])


def _stack_worker(args):
    """Fit and normalise the stack stars of one mosaic (run in a worker process)."""
    mosaic, stars, others, psf_path, correction, radius, master_path, reference_pa_v3 = args
    psf = SkyPSF.load(psf_path)
    if correction:
        psf = psf.with_correction(correction)
    md = MosaicData(mosaic)
    master = load_master(master_path)
    sources = catalogue_sources(master, md)
    to_can = md.to_canonical(reference_pa_v3=reference_pa_v3)
    sky_sigma = float(md.sky_sigma())
    out = []
    for star in stars:
        try:
            fit, (x0, y0), rc, r_in = fit_single(md, star, others, psf, sources, to_can,
                                                  r_out=min(700, radius) if star["mag"] < 15.5 else 40)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if fit is None or not fit.converged:
            continue
        fx, fy = fit.x + x0, fit.y + y0
        y0c, y1c, x0c, x1c = _cut(md.data.shape, fx, fy, radius * 1.05 + 3)
        mask = np.zeros(md.data.shape, dtype=bool)
        sub = md.usable[y0c:y1c, x0c:x1c].copy()
        sub &= ~off_spike_source_mask(sub.shape, x0c, y0c, star, sources, psf, to_can, r_in)
        sub &= ~neighbour_mask(sub.shape, x0c, y0c, star, others, scale=0.5)
        mask[y0c:y1c, x0c:x1c] = sub
        norm = normalised_star(md, {"x_ref": star["x"], "y_ref": star["y"]}, fx, fy, fit.amplitude,
                               fit.background, None, to_can, radius, mask)
        out.append({"star": {k: star[k] for k in ("star_id", "mag", "ra", "dec")}, "mosaic": Path(mosaic).name,
                    "x": fx, "y": fy, "amplitude": fit.amplitude, "core_radius": rc, "chi2r": fit.chi2_reduced,
                    "sky_sigma": sky_sigma, "image": norm})
    return out


# ---------------------------------------------------------------- run preparation

def stars_outside(external_dir, targets):
    """Very bright Gaia stars from gaia_bright_margin.parquet that are not targets, at the Roman epoch: the
    field's catalogue ends at the mosaics, but the spikes of such stars reach into them. Empty without the file."""
    import pyarrow.parquet as pq
    from .external import propagate_gaia
    path = Path(external_dir) / "gaia_bright_margin.parquet"
    if not path.exists():
        return []
    g = pq.read_table(path)
    g = {c: g[c].to_numpy(zero_copy_only=False) for c in g.column_names}
    ra, dec = propagate_gaia(g)
    known = {t["star_id"] for t in targets}
    return [{"star_id": f"gaia:{int(s)}", "mag": float(m), "ra": float(r), "dec": float(d)}
            for s, m, r, d in zip(g["source_id"], g["phot_g_mean_mag"], ra, dec) if f"gaia:{int(s)}" not in known]


def prepare(raw_dir, master_path, external_dir, workdir, log=print):
    """`_prepare` (cached) plus `outside`: very bright stars beyond the field (never cached)."""
    prep = _prepare(raw_dir, master_path, external_dir, workdir, log)
    return prep | {"outside": stars_outside(external_dir, prep["targets"])}


def _prepare(raw_dir, master_path, external_dir, workdir, log=print):
    """Targets, mosaic metadata (coverage, rolls, WCS) and the star list of every mosaic (cached)."""
    import asdf
    import pickle
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    cache = workdir / "prepare.pkl"
    paths = mosaic_paths(raw_dir)
    if cache.exists():
        with open(cache, "rb") as f:
            prep = pickle.load(f)
        if [i["name"] for i in prep["infos"]] == [p.name for p in paths]:
            for info in prep["infos"]:
                with asdf.open(info["path"], lazy_load=True, memmap=True) as af:
                    info["wcs"] = af["roman"]["meta"]["wcs"]
            return prep
    master = load_master(master_path)
    targets, summary = build_targets(master, external_dir)
    log(f"targets: {summary}")
    infos = []
    for k, p in enumerate(paths):
        info = mosaic_info(p)
        infos.append(info)
        if k % 16 == 0:
            log(f"  mosaic metadata {k + 1}/{len(paths)}")
    ra = np.array([t["ra"] for t in targets])
    dec = np.array([t["dec"] for t in targets])
    mag = np.array([t["mag"] for t in targets])
    r_px = old_mask_radius_arcsec(mag) / MOSAIC_SCALE_ARCSEC
    for t in targets:
        t["mosaics"] = []
    per_mosaic = {}
    for info in infos:
        with asdf.open(info["path"], lazy_load=True, memmap=True) as af:
            wcs = af["roman"]["meta"]["wcs"]
        x, y = star_pixels(wcs, ra, dec)
        hit = touches(info, x, y, r_px)
        per_mosaic[info["name"]] = [int(i) for i in np.flatnonzero(hit)]
        for i in np.flatnonzero(hit):
            targets[i]["mosaics"].append(info["skycell"])
    prep = {"targets": targets, "target_summary": summary, "infos": infos, "per_mosaic": per_mosaic}
    with open(cache, "wb") as f:
        pickle.dump(prep, f)
    for info in infos:
        with asdf.open(info["path"], lazy_load=True, memmap=True) as af:
            info["wcs"] = af["roman"]["meta"]["wcs"]
    return prep


def stack_selection(prep, master):
    """Wing/spike stack stars (Gaia, centre on a mosaic, no comparable neighbour) and core stars."""
    cfg = SPIKES["empirical"]
    targets = prep["targets"]
    ra = np.array([t["ra"] for t in targets])
    dec = np.array([t["dec"] for t in targets])
    mag = np.array([t["mag"] for t in targets])
    from .catalogs import unit_vectors, separation_arcsec
    wings = []
    for i, t in enumerate(targets):
        if not t["mosaics"] or t["gaia_source_id"] is None or not (cfg["stack_g_range"][0] <= t["mag"] <= cfg["stack_g_range"][1]):
            continue
        sep = separation_arcsec(unit_vectors(ra, dec), unit_vectors([t["ra"]], [t["dec"]]))
        rad = max(cfg["isolation_arcsec"], float(old_mask_radius_arcsec(t["mag"])) * 0.5)
        crowd = (sep > 0.5) & (sep < rad) & (mag < t["mag"] + 1.0)
        bigger = (sep > 0.5) & (sep < old_mask_radius_arcsec(mag) * 0.5) & (mag < t["mag"])
        if crowd.any() or bigger.any():
            continue
        best = best_mosaic_for(prep["infos"], t["ra"], t["dec"])
        if best is None:
            continue
        info, x, y = best
        wings.append({**t, "index": i, "mosaic": info["path"], "x": x, "y": y})
    # Core stars: unsaturated, isolated F158 point sources.
    f158 = np.asarray(master["F158_kron_abmag"], float)
    lo, hi = cfg["core_f158_range"]
    sel = master["detected_F158"] & ~master["F158_is_extended"].astype(bool) & (f158 > lo) & (f158 < hi)
    idx = np.flatnonzero(sel)
    rng = np.random.default_rng(SPIKES["fit"]["seed"])
    rng.shuffle(idx)
    core = []
    tvec = unit_vectors(ra, dec)
    for i in idx:
        if len(core) >= cfg["max_core_stars"]:
            break
        sep = separation_arcsec(tvec, unit_vectors([master["ra"][i]], [master["dec"][i]]))
        if np.any((sep > 0.5) & (sep < old_mask_radius_arcsec(mag) * 1.2)):
            continue
        best = best_mosaic_for(prep["infos"], master["ra"][i], master["dec"][i])
        if best is None:
            continue
        info, x, y = best
        core.append({"star_id": f"roman:{int(master['source_id'][i])}", "ra": float(master["ra"][i]),
                     "dec": float(master["dec"][i]), "mag": float(f158[i]), "mag_source": "F158 Kron",
                     "gaia_source_id": None, "mosaic": info["path"], "x": x, "y": y})
    return wings, core


def run_stack(stars, prep, psf_path, master_path, radius, *, correction=None, workers=6, log=print):
    """Normalised star images for `stars` (grouped by mosaic, run in parallel)."""
    from concurrent.futures import ProcessPoolExecutor
    groups = {}
    for s in stars:
        groups.setdefault(s["mosaic"], []).append(s)
    jobs = []
    for mosaic, ss in groups.items():
        name = Path(mosaic).name
        info = next(i for i in prep["infos"] if i["name"] == name)
        x, y = star_pixels(info["wcs"], [t["ra"] for t in prep["targets"]], [t["dec"] for t in prep["targets"]])
        others = [{"star_id": t["star_id"], "mag": t["mag"], "x": float(x[k]), "y": float(y[k])}
                  for k, t in enumerate(prep["targets"]) if k in set(prep["per_mosaic"][name])]
        ref = SkyPSF.load(psf_path).provenance["reference_pa_v3"]
        jobs.append((mosaic, [{k: s[k] for k in ("star_id", "mag", "ra", "dec", "x", "y")} for s in ss], others,
                     str(psf_path), correction, radius, str(master_path), ref))
    out = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, res in enumerate(pool.map(_stack_worker, jobs)):
            out.extend(res)
            log(f"  stack mosaics {k + 1}/{len(jobs)}: {len(out)} stars")
    return out


# ---------------------------------------------------------------- hold-out comparison

HOLDOUT_BINS = ((8, 30), (30, 100), (100, 300), (300, 700))
HOLDOUT_RADIUS = max(hi for _, hi in HOLDOUT_BINS)


SYSTEMATIC_FRACTIONS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


def residual_stats(resid, err, usable, psf_for_weight, to_can, x, y, r_in, bins=HOLDOUT_BINS, model_img=None):
    """Residual RMS in pixel-error units, on and between spikes, in radial bins (robust: 1.4826 MAD).

    With `model_img`, also the robust RMS of resid / sqrt(err^2 + (f * model)^2) for each trial
    fractional model error f in SYSTEMATIC_FRACTIONS (used to calibrate the uncertainty plane).
    """
    yy, xx = np.indices(resid.shape)
    ox, oy = xx - x, yy - y
    r = np.hypot(ox, oy)
    cxy = to_can @ np.vstack([ox.ravel(), oy.ravel()])
    w = psf_for_weight.spike_weight(cxy[0], cxy[1]).reshape(resid.shape)
    z = resid / err
    out = {}
    for lo, hi in bins:
        ring = usable & np.isfinite(z) & (r >= max(lo, r_in)) & (r < hi)
        for name, sel in (("spike", w > 0.5), ("between", w == 0)):
            v = z[ring & sel]
            out[f"{name}_{lo}_{hi}"] = (float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size > 30 else np.nan,
                                        float(np.sqrt(np.mean(v ** 2))) if v.size > 30 else np.nan, int(v.size))
            if model_img is not None:
                m = ring & sel
                rr_ = resid[m]
                ee = err[m]
                mm = model_img[m]
                out[f"sys_{name}_{lo}_{hi}"] = [
                    float(np.sqrt(np.mean((rr_ / np.sqrt(ee ** 2 + (f * mm) ** 2)) ** 2))) if m.sum() > 30 else np.nan
                    for f in SYSTEMATIC_FRACTIONS]
    return out


def _holdout_worker(args):
    mosaic, stars, others, psf_path, corrections, emp_path, master_path, reference_pa_v3, r_out = args
    base = SkyPSF.load(psf_path)
    models = {"stpsf": base}
    for name, corr in corrections.items():
        models[name] = base.with_correction(corr)
    if emp_path:
        with np.load(emp_path) as z:
            models["empirical"] = EmpiricalPSF(z["mean"], models.get("combined", base))
            if "combined" in models:
                models["hybrid"] = EmpiricalPSF(z["mean"], base.with_correction(corrections["combined"]),
                                                tuple(SPIKES["hybrid_taper_px"]))
    md = MosaicData(mosaic)
    master = load_master(master_path)
    sources = catalogue_sources(master, md)
    to_can = md.to_canonical(reference_pa_v3=reference_pa_v3)
    offsets = md.roll_offsets()
    for m in models.values():
        if hasattr(m, "set_rolls"):
            m.set_rolls(offsets)
    return [holdout_star(md, star, others, models, sources, to_can, base, r_out) for star in stars]


def holdout_star(md, star, others, models, sources, to_can, base, r_out):
    """Fit one hold-out star with each model and measure the residuals in the HOLDOUT_BINS."""
    rec = {"star": {k: star[k] for k in ("star_id", "mag", "ra", "dec")}, "mosaic": Path(md.path).name}
    for name, model in models.items():
        try:
            fit, (x0, y0), rc, r_in = fit_single(md, star, others, model, sources, to_can, r_out=r_out)
        except (ValueError, np.linalg.LinAlgError):
            fit = None
        if fit is None or not fit.converged:
            continue
        # Diagnostics use their own cut-out, through the outermost hold-out radius, and the model is
        # rendered over the whole of it (corners included), whatever the fitting radius was.
        fx, fy = fit.x + x0, fit.y + y0
        dy0, dy1, dx0, dx1 = _cut(md.data.shape, star["x"], star["y"], HOLDOUT_RADIUS + 4)
        d = md.data[dy0:dy1, dx0:dx1].astype(float)
        e = md.err[dy0:dy1, dx0:dx1].astype(float)
        u = md.usable[dy0:dy1, dx0:dx1].copy()
        u &= ~off_spike_source_mask(u.shape, dx0, dy0, star, sources, base, to_can, r_in)
        u &= ~neighbour_mask(u.shape, dx0, dy0, star, others, scale=0.25)
        img, b = render(model, d.shape, fx - dx0, fy - dy0, fit.amplitude, to_can, np.hypot(*d.shape) + 2)
        mod = np.zeros(d.shape)
        mod[b[0]:b[1], b[2]:b[3]] = img
        yy, xx = np.indices(d.shape)
        b0, bx, by = fit.background
        # The plane is referenced to the star's catalogue position (as in fit_star).
        plane = b0 + bx * (xx + dx0 - star["x"]) / 100.0 + by * (yy + dy0 - star["y"]) / 100.0
        rec[name] = {"amplitude": fit.amplitude, "x": fx, "y": fy, "chi2r": fit.chi2_reduced,
                     "fit_r_out": r_out, "diagnostic_radius": HOLDOUT_RADIUS,
                     "stats": residual_stats(d - mod - plane, e, u, base, to_can, fx - dx0, fy - dy0, r_in,
                                             model_img=mod)}
    return rec


# ---------------------------------------------------------------- injection-recovery

INJECT = {"mags": [20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0], "kinds": ["point", "sersic"],
          "radius_fractions": [0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0], "realisations": 4, "min_separation_px": 22.0,
          "match_px": 3.0, "aperture_px": 5.0, "annulus_px": [9.0, 14.0], "avoid_existing_px": 6.0,
          "sersic": {"n": 1.0, "r_e_arcsec": [0.1, 0.3], "ellipticity": [0.0, 0.5]}, "crop_scale": 1.25,
          "crop_max_px": 1700, "seed": 20261210}
SPIKES["inject"] = INJECT
# Sparse injection-recovery: two sources per realisation, each slot used once, at the magnitudes the
# trust test uses, so the star's own fitted amplitude is not pulled up by dozens of injected sources.
INJECT_SPARSE = INJECT | {"mags": [20.0, 21.0, 22.0, 23.0], "per_realisation": 2, "passes": 1,
                          "max_realisations": 30}
SPIKES["inject_sparse"] = INJECT_SPARSE


def local_flux(image, valid, x, y, r_ap, r_annulus):
    """Aperture sum minus the annulus median times the aperture area."""
    out = np.full(len(x), np.nan)
    for k, (cx, cy) in enumerate(zip(x, y)):
        R = r_annulus[1]
        x0, x1 = int(np.floor(cx - R)), int(np.ceil(cx + R)) + 1
        y0, y1 = int(np.floor(cy - R)), int(np.ceil(cy + R)) + 1
        if x0 < 0 or y0 < 0 or x1 > image.shape[1] or y1 > image.shape[0]:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(xx - cx, yy - cy)
        patch = image[y0:y1, x0:x1]
        ok = valid[y0:y1, x0:x1] & np.isfinite(patch)
        ap = (rr <= r_ap)
        an = (rr >= r_annulus[0]) & (rr <= r_annulus[1]) & ok
        if (ap & ok).sum() < 0.9 * ap.sum() or an.sum() < 20:
            continue
        out[k] = np.sum(np.where(ap & ok, patch, 0.0)) * ap.sum() / (ap & ok).sum() - np.median(patch[an]) * ap.sum()
    return out


def spike_directions(psf, r):
    """Canonical directions (deg) of the data's spikes at radius r: STPSF angles plus the warp."""
    c = psf.correction or {}
    theta = np.asarray(c.get("theta") or psf.spike_angles(), float)
    w = c.get("warp")
    if not w:
        return theta
    rc = np.log10(np.asarray(w["r"], float))
    d = np.array([np.interp(np.log10(max(r, 1.0)), rc, row) for row in np.asarray(w["delta"], float)])
    return (np.asarray(w["theta"], float) + d) % 360.0


# How a star's own spikes are followed in its model: from r_px outwards, the crest within start_deg of the
# mean direction first, then within step_deg of the crest one radius further in.
OWN_SPIKES = {"r_px": (60.0, 1500.0), "n_radii": 32, "start_deg": 2.5, "step_deg": 0.7, "grid_deg": 0.05,
              "radial_width": 0.08}


def own_spike_offsets(psf, cfg=OWN_SPIKES):
    """(radii, offsets): how far one star's spike crests lie from `spike_directions`, in degrees, with one row
    per spike. The profile across the spike is averaged over +-radial_width of the radius. Where a spike
    splits in two, the crest followed from further in is kept."""
    r_max = min(cfg["r_px"][1], (psf.radius - 1) / (1 + cfg["radial_width"]))
    radii = np.geomspace(min(cfg["r_px"][0], r_max / 2), r_max, cfg["n_radii"])  # faint stars have small models
    span = cfg["start_deg"] + cfg["n_radii"] * cfg["step_deg"]
    da = np.arange(-min(span, 8.0), min(span, 8.0) + cfg["grid_deg"] / 2, cfg["grid_deg"])
    out, last = [], None
    for r in radii:
        t = np.radians(spike_directions(psf, r)[:, None, None] + da[None, :, None])
        rr = r * np.linspace(1 - cfg["radial_width"], 1 + cfg["radial_width"], 9)
        profile = np.asarray(psf(rr * np.cos(t), rr * np.sin(t))).mean(2)
        near = np.abs(da[None, :] - (0.0 if last is None else last[:, None]))
        k = np.where(near <= (cfg["start_deg"] if last is None else cfg["step_deg"]) + 1e-9, profile, -np.inf).argmax(1)
        k = np.clip(k, 1, len(da) - 2)
        i = np.arange(len(k))
        a, b, c = profile[i, k - 1], profile[i, k], profile[i, k + 1]
        curve = a - 2 * b + c
        with np.errstate(divide="ignore", invalid="ignore"):
            fine = np.where(curve < 0, 0.5 * (a - c) / curve, 0.0)
        last = da[k] + np.clip(fine, -0.5, 0.5) * cfg["grid_deg"]
        out.append(last)
    return radii, np.array(out).T


def star_spike_directions(psf, star, r):
    """Canonical directions (deg) of one star's spikes at radius r: the crests of the star's own model, or
    `spike_directions` where one model serves every star. Beyond the radii followed, the offset is held."""
    model = model_for(psf, star)
    mean = spike_directions(psf, r)
    if model is psf or star.get("blank"):
        return mean
    known = getattr(model, "_own_spikes", None)
    if known is None:
        known = own_spike_offsets(model)
        model._own_spikes = known
    radii, offsets = known
    return (mean + np.array([np.interp(np.log(max(r, 1.0)), np.log(radii), row) for row in offsets])) % 360.0


def angle_to_spike(psf, dx, dy, star=None):
    """Angular distance (deg) from each canonical offset to the nearest spike direction at its radius. With
    `star`, to that star's own spikes."""
    r = np.hypot(dx, dy)
    th = np.degrees(np.arctan2(dy, dx)) % 360.0
    out = np.empty(len(th))
    for k in range(len(th)):
        dirs = spike_directions(psf, r[k]) if star is None else star_spike_directions(psf, star, r[k])
        out[k] = np.min(np.abs((th[k] - dirs + 180.0) % 360.0 - 180.0))
    return out


def injection_slots(psf, star, to_can, r_old, r_in, shape, rng, existing, cfg=INJECT):
    """Injection positions (crop pixels) on and between spikes at radii scaled to the old mask radius.

    "On" positions follow the star's own spikes; "between" ones lie midway between the mean directions."""
    inv = np.linalg.inv(to_can)
    slots = []
    for f in cfg["radius_fractions"]:
        r = f * r_old
        if r < r_in + 8 or r < 10:
            continue
        dirs = np.sort(spike_directions(psf, r))
        mids = (dirs + np.diff(np.concatenate([dirs, dirs[:1] + 360.0])) / 2) % 360.0
        own = np.sort(star_spike_directions(psf, star, r))
        for kind, angs in (("on", own), ("between", mids)):
            for a in angs:
                t = np.radians(a)
                v = inv @ np.array([r * np.cos(t), r * np.sin(t)])
                x, y = star["x"] + v[0], star["y"] + v[1]
                if 30 <= x < shape[1] - 30 and 30 <= y < shape[0] - 30:
                    slots.append({"x": x, "y": y, "r_px": r, "r_frac": f, "spike": kind, "angle": float(a)})
    # pre-existing detections and separation
    keep = []
    ex = np.asarray(existing, float).reshape(-1, 2)
    for s in rng.permutation(len(slots)):
        sl = slots[s]
        if len(ex) and np.min(np.hypot(ex[:, 0] - sl["x"], ex[:, 1] - sl["y"])) < cfg["avoid_existing_px"]:
            continue
        if any(np.hypot(k["x"] - sl["x"], k["y"] - sl["y"]) < cfg["min_separation_px"] for k in keep):
            continue
        keep.append(sl)
    return keep


def _crop_for(md, star_xy, half):
    y0, y1, x0, x1 = _cut(md.data.shape, star_xy[0], star_xy[1], half)
    return md.crop(y0, y1, x0, x1), (x0, y0)


def injection_groups(slots, cfg, rng):
    """The slots injected together in each realisation.

    Dense mode (no cfg["per_realisation"]) injects every slot in each of cfg["realisations"].
    Sparse mode injects k = cfg["per_realisation"] slots per realisation, cycling through one random
    order of the slots (cfg["passes"] times, capped at cfg["max_realisations"] realisations), so the
    star's own fit sees at most k extra sources.
    """
    k_per = cfg.get("per_realisation")
    if not k_per:
        return [list(slots)] * cfg["realisations"]
    if not slots:
        return []
    order = rng.permutation(len(slots))
    n_real = int(np.ceil(len(slots) * cfg.get("passes", 1) / k_per))
    if cfg.get("max_realisations"):
        n_real = min(n_real, int(cfg["max_realisations"]))
    groups = []
    for r in range(n_real):
        idx = [order[(r * k_per + j) % len(slots)] for j in range(k_per)]
        groups.append([slots[i] for i in dict.fromkeys(idx)])
    return groups


def injection_seed(star_id, base):
    """Per-star injection seed: stable across processes and runs (unlike hash(), which is salted)."""
    import hashlib
    return int(base) + int.from_bytes(hashlib.sha256(str(star_id).encode()).digest()[:4], "big") % 100000


def _injection_worker(args):
    """Injection-recovery around one star (or one blank-sky field when star['blank'])."""
    mosaic, star, others, psf_path, correction, master_path, reference_pa_v3, cfg = args
    seed = injection_seed(star["star_id"], cfg["seed"])
    rng = np.random.default_rng(seed)
    md = MosaicData(mosaic)
    psf = mosaic_model(psf_path, correction, md)
    r_old = float(old_mask_radius_arcsec(star["mag"]) / MOSAIC_SCALE_ARCSEC) if not star.get("blank") else 300.0
    half = min(cfg["crop_scale"] * r_old + 40, cfg["crop_max_px"])
    crop, (ox, oy) = _crop_for(md, (star["x"], star["y"]), half)
    to_can = crop.to_canonical(reference_pa_v3=reference_pa_v3)
    master = load_master(master_path)
    sources = catalogue_sources(master, crop)
    cs = []
    for o in others:
        x, y = o["x"] - ox, o["y"] - oy
        ro = float(old_mask_radius_arcsec(o["mag"]) / MOSAIC_SCALE_ARCSEC)
        if -ro < x < crop.data.shape[1] + ro and -ro < y < crop.data.shape[0] + ro:
            cs.append({**o, "x": x, "y": y})
    me = {**star, "x": star["x"] - ox, "y": star["y"] - oy}
    sky = crop.sky_sigma()

    def run(inject):
        if cs:
            fits, model, unc, flags = fit_mosaic(crop, cs, psf, sources, inject=inject, sky_sigma=sky,
                                                 reference_pa_v3=reference_pa_v3)
        else:
            fits, model = [], np.zeros(crop.data.shape)
        img = crop.data.astype(float) + (inject if inject is not None else 0.0)
        return fits, img, img - model

    fits0, raw0, res0 = run(None)
    det_res0 = detect(res0, crop.usable)
    det_raw0 = detect(raw0, crop.usable)
    own = next((f for f in fits0 if f["star_id"] == star["star_id"]), None)
    r_in = own["r_in"] if own else 0.0
    if own and own.get("fit"):
        me["x"], me["y"] = own["x_fit"], own["y_fit"]
    existing = np.column_stack([np.concatenate([det_res0["x"], det_raw0["x"]]),
                                np.concatenate([det_res0["y"], det_raw0["y"]])])
    if star.get("blank"):
        slots = []
        while len(slots) < 150:
            x, y = rng.uniform(40, crop.data.shape[1] - 40), rng.uniform(40, crop.data.shape[0] - 40)
            if crop.usable[int(y), int(x)]:
                slots.append({"x": x, "y": y, "r_px": np.nan, "r_frac": np.nan, "spike": "blank", "angle": np.nan})
        ex = np.asarray(existing).reshape(-1, 2)
        slots = [s for s in slots if not len(ex) or np.min(np.hypot(ex[:, 0] - s["x"], ex[:, 1] - s["y"])) > cfg["avoid_existing_px"]]
        sel = []
        for s in slots:
            if all(np.hypot(k["x"] - s["x"], k["y"] - s["y"]) >= cfg["min_separation_px"] for k in sel):
                sel.append(s)
        slots = sel
    else:
        slots = injection_slots(psf, me, to_can, r_old, r_in, crop.data.shape, rng, existing, cfg)
    slots = [s for s in slots if crop.usable[int(round(s["y"])), int(round(s["x"]))]]
    rows = []
    source_psf = model_for(psf, star)  # an injected source next to a star was seen by the same exposures
    psf_kernel = point_stamp(source_psf, 1.0, to_can, size=31)
    groups = injection_groups(slots, cfg, rng)
    all_slots = slots
    for real, slots in enumerate(groups):
        inj = np.zeros(crop.data.shape)
        truth = []
        for s in slots:
            mag = float(rng.choice(cfg["mags"]))
            kind = str(rng.choice(cfg["kinds"]))
            flux = float(mag_to_data_flux(mag))
            if kind == "point":
                stamp = point_stamp(source_psf, flux, to_can, size=41)
                re = np.nan
            else:
                sc = cfg["sersic"]
                re = float(rng.uniform(*sc["r_e_arcsec"]))
                stamp = sersic_stamp(flux, re / MOSAIC_SCALE_ARCSEC, sc["n"], float(rng.uniform(*sc["ellipticity"])),
                                     float(rng.uniform(0, np.pi)), psf_kernel)
            one = np.zeros(crop.data.shape)
            add_stamp(one, stamp, s["x"], s["y"])
            inj += one
            truth.append((mag, kind, re, local_flux(one, np.ones(one.shape, bool), [s["x"]], [s["y"]],
                                                   cfg["aperture_px"], cfg["annulus_px"])[0]))
        fits, raw, res = run(inj)
        amp_change = None
        f_new = next((f for f in fits if f["star_id"] == star["star_id"]), None)
        if own and own.get("fit") and f_new and f_new.get("fit"):
            amp_change = f_new["fit"]["amplitude"] / own["fit"]["amplitude"] - 1
        batch = [{"star_id": star["star_id"], "star_mag": star["mag"], "mosaic": Path(mosaic).name,
                  "realisation": real, **{kk: s[kk] for kk in ("r_px", "r_frac", "spike", "angle")},
                  "mag": truth[k][0], "kind": truth[k][1], "r_e_arcsec": truth[k][2], "true_flux": truth[k][3],
                  "star_amp_change": amp_change, "r_in": r_in} for k, s in enumerate(slots)]
        sx = np.array([s["x"] for s in slots])
        sy = np.array([s["y"] for s in slots])
        for name, img in (("sub", res), ("raw", raw)):
            det = detect(img, crop.usable)
            idx, sep = match(sx, sy, det["x"], det["y"], cfg["match_px"])
            fl = local_flux(img, crop.usable, sx, sy, cfg["aperture_px"], cfg["annulus_px"])
            for k, row in enumerate(batch):
                row[f"found_{name}"] = bool(idx[k] >= 0)
                row[f"dx_{name}"] = float(det["x"][idx[k]] - sx[k]) if idx[k] >= 0 else np.nan
                row[f"dy_{name}"] = float(det["y"][idx[k]] - sy[k]) if idx[k] >= 0 else np.nan
                row[f"flux_{name}"] = float(fl[k])
        rows.extend(batch)
    # Residual detections (no injection) around the star, for false-positive statistics.
    fp = []
    for name, det in (("sub", det_res0), ("raw", det_raw0)):
        if not len(det["x"]):
            continue
        dx, dy = det["x"] - me["x"], det["y"] - me["y"]
        cxy = to_can @ np.vstack([dx, dy])
        ra, dec = crop.wcs.forward_transform(det["x"], det["y"])
        for k in range(len(dx)):
            fp.append({"star_id": star["star_id"], "image": name, "x": float(det["x"][k] + ox),
                       "y": float(det["y"][k] + oy), "ra": float(ra[k]), "dec": float(dec[k]),
                       "r_px": float(np.hypot(dx[k], dy[k])), "flux": float(det["flux"][k]),
                       "area": float(det["area"][k]), "peak_snr": float(det["peak_snr"][k]),
                       "dtheta_spike": float(angle_to_spike(psf, cxy[0][k:k + 1], cxy[1][k:k + 1], star)[0])})
    usable_area = {"r_old_px": r_old, "r_in": r_in, "sky_sigma": sky, "usable_px": int(crop.usable.sum()),
                   "usable_px_by_frac": {}}
    yy, xx = np.indices(crop.data.shape)
    rr = np.hypot(xx - me["x"], yy - me["y"])
    for lo, hi in [(0.0, 0.1)] + list(FRACTION_RINGS.values()):
        usable_area["usable_px_by_frac"][f"{lo}-{hi}"] = int(np.count_nonzero(crop.usable & (rr >= lo * r_old) & (rr < hi * r_old)))
    return {"star": {k: star[k] for k in ("star_id", "mag")}, "seed": seed, "rows": rows, "fp": fp,
            "area": usable_area, "n_slots": len(all_slots), "n_realisations": len(groups)}


# ---------------------------------------------------------------- full-field passes

def _mosaic_stars(prep, name):
    info = next(i for i in prep["infos"] if i["name"] == name)
    idx = prep["per_mosaic"][name]
    ts = [prep["targets"][k] for k in idx]
    x, y = star_pixels(info["wcs"], [t["ra"] for t in ts], [t["dec"] for t in ts])
    return info, [{"star_id": t["star_id"], "mag": t["mag"], "mag_source": t["mag_source"], "ra": t["ra"],
                   "dec": t["dec"], "x": float(x[k]), "y": float(y[k])} for k, t in enumerate(ts)]


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _fit_worker(args):
    """Fit every target star of one mosaic and save the fitted parameters (JSON)."""
    mosaic, stars, psf_path, correction, master_path, reference_pa_v3, out_path = args
    if Path(out_path).exists():
        return json.loads(Path(out_path).read_text())
    md = MosaicData(mosaic)
    psf = mosaic_model(psf_path, correction, md)
    sources = catalogue_sources(load_master(master_path), md)
    fits, model, unc, flags = fit_mosaic(md, stars, psf, sources, reference_pa_v3=reference_pa_v3)
    out = {"mosaic": md.path.name, "skycell": md.skycell, "sky_sigma": md.sky_sigma(),
           "rolls": roll_summary(md.meta_exposures), "to_canonical": md.to_canonical(
               reference_pa_v3=reference_pa_v3).tolist(), "fits": _jsonable(fits)}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1))
    return out


def render_fits(md, fits, psf, to_can, sky_sigma):
    """Summed star model, model uncertainty and flags rebuilt from saved fit parameters."""
    shape = md.data.shape
    model = np.zeros(shape)
    var = np.zeros(shape)
    flags = np.where(md.usable, 0, FLAG_NO_DATA).astype(np.uint16)
    models = psf
    for f in fits:
        if not f.get("fit"):
            continue
        psf = model_for(models, f)
        a = f["fit"]["amplitude"]
        img, b = render(psf, shape, f["x_fit"], f["y_fit"], a, to_can, f["r_sub"])
        if img is None:
            continue
        sl = (slice(b[0], b[1]), slice(b[2], b[3]))
        model[sl] += img
        sd_a = (f["fit"].get("parameter_std") or {}).get("amplitude") or 0.0
        frac = psf_systematic_fraction(psf, img.shape, f["x_fit"] - b[2], f["y_fit"] - b[0], to_can)
        var[sl] += (img / max(a, 1e-30) * sd_a) ** 2 + (frac * img) ** 2
        yy, xx = np.mgrid[b[0]:b[1], b[2]:b[3]]
        rr = np.hypot(xx - f["x_fit"], yy - f["y_fit"])
        flags[sl] |= np.where(rr < f["r_in"], FLAG_CORE_MARGIN, 0).astype(np.uint16)
        if f.get("beyond_model"):
            flags[sl] |= np.where(rr > psf.radius - 5, FLAG_BEYOND_MODEL, 0).astype(np.uint16)
    unc = np.sqrt(var)
    flags |= np.where(unc > md.err, FLAG_MODEL_DOMINATED, 0).astype(np.uint16)
    return model, unc, flags


def trust_radius_px(mag, rule, r_in=0.0):
    """Trust radius (mosaic px): a fraction of the old mask radius interpolated in magnitude from the
    validation table, never below `min_px` or the fit's inner radius plus `core_pad_px`, never
    above the old mask radius."""
    old = old_mask_radius_arcsec(mag) / MOSAIC_SCALE_ARCSEC
    frac = np.interp(np.asarray(mag, float), rule["mag"], rule["fraction"])
    r = np.maximum(frac * old, np.maximum(rule["min_px"], np.asarray(r_in, float) + rule["core_pad_px"]))
    return np.minimum(r, old)


def star_trust_px(star, fit, rule):
    """The radius that stays masked around one star: the rule's trust radius, or the whole old mask where the
    star was not fitted or its model is outside what was tested (`keep_old_mask`)."""
    r_old = float(old_mask_radius_arcsec(star["mag"]) / MOSAIC_SCALE_ARCSEC)
    if not fit or not fit.get("fit") or fit.get("keep_old_mask"):
        return r_old
    return float(trust_radius_px(star["mag"], rule, fit.get("r_in") or 0.0))


def very_bright_stars(prep, psf=None, cfg=None):
    """The field's stars whose spikes are flagged beyond the model, also those outside every mosaic, with
    the distance and half width that their magnitude tier gives. With per-star models as `psf`, each star
    modelled anywhere also gets `spike_offset_deg`, how far its own spikes lie from the mean directions."""
    cfg = cfg or SPIKES["distant_spike"]
    out = []
    for t in [*prep["targets"], *prep.get("outside", [])]:
        tier = next((q for q in cfg["tiers"] if t["mag"] < q["brighter_than"]), None)
        if tier:
            out.append({**{k: t[k] for k in ("star_id", "mag", "ra", "dec")}, "r_in_px": cfg["r_in_px"],
                        "r_out_px": tier["r_out_px"], "half_width_px": tier["half_width_px"]})
            offset = far_spike_offsets(psf, t["star_id"])
            if offset is not None:
                out[-1]["spike_offset_deg"] = offset
    return out


def far_spike_offsets(psf, star_id):
    """One star's own spike offsets (deg) at the outer end of its model, where they are held for larger radii:
    the median over the mosaics with a model of it, or None without one. They are the same in the canonical
    frame of every mosaic, so they also serve mosaics that only its long spikes reach."""
    names = sorted(k.split("|")[0] for k in getattr(psf, "index", None) or {} if k.split("|")[1] == star_id)
    if not names:
        return None
    bound = psf.mosaic
    rows = [own_spike_offsets(psf.bind(n).for_star({"star_id": star_id}))[1][:, -1] for n in names]
    psf.bind(bound)
    return [float(v) for v in np.median(rows, axis=0)]


def distant_spike_mask(shape, stars, psf, to_can, ring_px=500):
    """Pixels on the spikes of `stars` (from very_bright_stars, with mosaic x and y from `placed`), between
    the model's radius and the distance their light reaches. The stars may lie outside the image. The bands
    follow a star's own spikes where `spike_offset_deg` is known, else the mean directions."""
    out = np.zeros(shape, bool)
    to_can = np.asarray(to_can, float)
    for star in stars:
        x, y, r0, r1 = star["x"], star["y"], star["r_in_px"], star["r_out_px"]
        if not np.isfinite(x + y):
            continue
        y0, y1, x0, x1 = _cut(shape, x, y, r1)
        if y1 <= y0 or x1 <= x0:
            continue
        dx = np.arange(x0, x1, dtype=np.float32)[None, :] - np.float32(x)
        dy = np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(y)
        cx = np.float32(to_can[0, 0]) * dx + np.float32(to_can[0, 1]) * dy
        cy = np.float32(to_can[1, 0]) * dx + np.float32(to_can[1, 1]) * dy
        r = np.hypot(dx, dy)
        hit = np.zeros(r.shape, bool)
        for lo in np.arange(r0, r1, ring_px):
            hi = min(lo + ring_px, r1)
            ring = (r >= lo) & ((r < hi) if hi < r1 else (r <= r1))
            if not ring.any():
                continue
            for th in np.radians(spike_directions(psf, (lo + hi) / 2) + np.asarray(star.get("spike_offset_deg", 0.0))):
                c, s = np.float32(np.cos(th)), np.float32(np.sin(th))
                hit |= ring & (cx * c + cy * s > 0) & (np.abs(cy * c - cx * s) <= star["half_width_px"])
        out[y0:y1, x0:x1] |= hit
    return out


def placed(wcs, stars):
    """The stars with their mosaic pixel position (x, y)."""
    if not stars:
        return []
    x, y = star_pixels(wcs, [s["ra"] for s in stars], [s["dec"] for s in stars])
    return [s | {"x": float(a), "y": float(b)} for s, a, b in zip(stars, x, y)]


def drop_distant_spikes(results, sample, prep, psf, work):
    """Validation results without the sky on distant spikes: drops those detections, and the same share of
    every ring's pixels (from the geometry alone, which assumes evenly spread bad pixels)."""
    very_bright = very_bright_stars(prep, psf)
    infos = {i["name"]: i for i in prep["infos"]}
    where = {s["star_id"]: s for s in sample}
    masks, out = {}, []
    for r in results:
        s = where[r["star"]["star_id"]]
        name = Path(s["mosaic"]).name
        if name not in masks:
            turn = json.loads((Path(work) / "fits" / name.replace(".asdf", ".json")).read_text())["to_canonical"]
            masks[name] = distant_spike_mask(tuple(infos[name]["shape"]), placed(infos[name]["wcs"], very_bright), psf, turn)
        mask = masks[name]
        fp = r["fp"]
        if fp:
            x, y = star_pixels(infos[name]["wcs"], [f["ra"] for f in fp], [f["dec"] for f in fp])
            hit = mask[np.clip(np.round(y).astype(int), 0, mask.shape[0] - 1), np.clip(np.round(x).astype(int), 0, mask.shape[1] - 1)]
            fp = [f for f, h in zip(fp, hit) if not h]
        area = dict(r["area"])
        if area.get("usable_px_by_frac") and area.get("r_old_px"):
            area["usable_px_by_frac"] = {k: int(round(v * (1 - _ring_share(mask, s["x"], s["y"], *(
                float(q) * area["r_old_px"] for q in k.split("-")))))) for k, v in area["usable_px_by_frac"].items()}
        out.append(r | {"fp": fp, "area": area, "fp_dropped_on_distant_spikes": len(r["fp"]) - len(fp)})
    return out


def _ring_share(mask, x, y, lo, hi):
    """Share of the ring's on-image pixels that are in `mask`."""
    y0, y1, x0, x1 = _cut(mask.shape, x, y, hi + 1)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d2 = (xx - x) ** 2 + (yy - y) ** 2
    ring = (d2 >= lo * lo) & (d2 < hi * hi)
    return float(np.count_nonzero(ring & mask[y0:y1, x0:x1]) / max(np.count_nonzero(ring), 1))


def _disk(shape, x, y, r):
    y0, y1, x0, x1 = _cut(shape, x, y, r + 1)
    if y1 <= y0 or x1 <= x0:
        return None, None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return (slice(y0, y1), slice(x0, x1)), (xx - x) ** 2 + (yy - y) ** 2 <= r * r


def ownership_mask(world, shape, centre, neighbours, step=10):
    """Pixels of this mosaic that it "owns": no covering neighbour has its centre nearer.

    Skycells overlap in their margins, so per-mosaic areas and counts double-count that sky.
    Assigning each sky position to the nearest-centred mosaic that covers it gives a partition,
    so owned areas and owned detections add up to union (deduplicated) figures. `world(x, y)`
    maps pixels to (ra, dec); each neighbour is {"centre": (ra, dec), "covers": f(ra, dec) -> bool}.
    The decision is made on a `step`-pixel grid and expanded to full resolution.
    """
    from .catalogs import unit_vectors
    ys = np.arange(step // 2, shape[0], step)
    xs = np.arange(step // 2, shape[1], step)
    gx, gy = np.meshgrid(xs, ys)
    ra, dec = world(gx.ravel().astype(float), gy.ravel().astype(float))
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    v = unit_vectors(ra, dec)
    mine = v @ unit_vectors([centre[0]], [centre[1]])[0]
    owned = np.ones(v.shape[0], bool)
    for nb in neighbours:
        closer = (v @ unit_vectors([nb["centre"][0]], [nb["centre"][1]])[0]) > mine
        closer &= owned
        if not closer.any():
            continue
        lose = np.zeros_like(closer)
        lose[closer] = np.asarray(nb["covers"](ra[closer], dec[closer]), bool)
        owned &= ~lose
    grid = owned.reshape(gy.shape)
    return np.repeat(np.repeat(grid, step, axis=0), step, axis=1)[:shape[0], :shape[1]]


def _coverage_test(path, coverage, coarse):
    """f(ra, dec) -> bool: whether mosaic `path` has data there (coarse coverage map)."""
    import asdf
    with asdf.open(path, lazy_load=True, memmap=True) as af:
        wcs = af["roman"]["meta"]["wcs"]
    cov = np.asarray(coverage, bool)

    def covers(ra, dec):
        x, y = star_pixels(wcs, ra, dec)
        ok = np.isfinite(x) & np.isfinite(y)
        ix = np.where(ok, np.floor(np.where(ok, x, -1) / coarse), -1).astype(int)
        iy = np.where(ok, np.floor(np.where(ok, y, -1) / coarse), -1).astype(int)
        ok &= (ix >= 0) & (iy >= 0) & (ix < cov.shape[1]) & (iy < cov.shape[0])
        out = np.zeros(len(ix), bool)
        out[ok] = cov[iy[ok], ix[ok]]
        return out
    return covers


def retry_write(write, attempts=4, wait_s=1.0):
    """Run `write()`; on Windows a virus scanner or indexer can briefly hold a new file, which fails the
    atomic rename with an OSError. Retried with growing waits; the last error is raised."""
    import time
    for k in range(attempts):
        try:
            return write()
        except OSError:
            if k + 1 == attempts:
                raise
            time.sleep(wait_s * 2 ** k)


def _products_worker(args):
    """Rebuild the model, write the star-subtracted cut-outs and detect sources in the zones."""
    import asdf
    from .firstlook import sliced_wcs
    (mosaic, fit_path, stars, psf_path, correction, reference_pa_v3, rule, out_dir, digest, write_cutouts,
     external_dir, centre, neighbours, very_bright) = args
    fitted = json.loads(Path(fit_path).read_text())
    md = MosaicData(mosaic, planes=("data", "err", "weight", "context"))
    psf = mosaic_model(psf_path, correction, md)
    to_can = np.asarray(fitted["to_canonical"])
    sky = fitted["sky_sigma"]
    fits = fitted["fits"]
    model, unc, flags = render_fits(md, fits, psf, to_can, sky)
    shape = md.data.shape
    # Zones: inside the trust radius of any star (stays masked); between trust and old radius (new);
    # outside every old mask (blank).
    old_any = np.zeros(shape, bool)
    trust_any = np.zeros(shape, bool)
    zone_star = np.full(shape, -1, np.int32)
    fit_by_id = {f["star_id"]: f for f in fits}
    for k, s in enumerate(stars):
        f = fit_by_id.get(s["star_id"])
        r_old = float(old_mask_radius_arcsec(s["mag"]) / MOSAIC_SCALE_ARCSEC)
        ok = f is not None and f.get("fit") is not None
        x = f["x_fit"] if ok else s["x"]
        y = f["y_fit"] if ok else s["y"]
        r_t = star_trust_px(s, f, rule)
        sl, d = _disk(shape, x, y, r_old)
        if sl is None:
            continue
        old_any[sl] |= d
        zone_star[sl][d & (zone_star[sl] < 0)] = k
        sl, d = _disk(shape, x, y, r_t)
        if sl is not None:
            trust_any[sl] |= d
    flags |= np.where(trust_any, FLAG_INSIDE_TRUST, 0).astype(np.uint16)
    resid = md.data.astype(float) - model
    distant = distant_spike_mask(shape, placed(md.wcs, very_bright), psf, to_can)
    flags |= np.where(distant, FLAG_DISTANT_SPIKE, 0).astype(np.uint16)
    valid = md.usable & ((flags & (FLAG_INSIDE_TRUST | FLAG_CORE_MARGIN | FLAG_BEYOND_MODEL | FLAG_NO_DATA)) == 0)
    released = valid & old_any
    distant_px = {"new_px_on_distant_spike": int(np.count_nonzero(released & distant)), "distant_spike_px": int(np.count_nonzero(md.usable & distant))}
    valid &= ~distant
    det = detect(np.where(valid, resid, np.nan), valid)
    ra, dec = md.wcs.forward_transform(det["x"], det["y"]) if len(det["x"]) else (np.array([]), np.array([]))
    xi = np.clip(np.round(det["x"]).astype(int), 0, shape[1] - 1)
    yi = np.clip(np.round(det["y"]).astype(int), 0, shape[0] - 1)
    zone = np.where(old_any[yi, xi], "new", "blank")
    owned = ownership_mask(lambda x, y: md.wcs.forward_transform(x, y), shape, centre,
                           [{"centre": nb["centre"], "covers": _coverage_test(nb["path"], nb["coverage"], nb["coarse"])}
                            for nb in neighbours])
    detections = [{"mosaic": md.path.name, "x": float(det["x"][k]), "y": float(det["y"][k]), "ra": float(ra[k]),
                   "dec": float(dec[k]), "flux": float(det["flux"][k]), "area": float(det["area"][k]),
                   "peak_snr": float(det["peak_snr"][k]), "zone": str(zone[k]), "owned": bool(owned[yi[k], xi[k]]),
                   "edge_px": float(det["edge_px"][k]), "touches_edge": bool(det["touches_edge"][k]),
                   "star_index": int(zone_star[yi[k], xi[k]]),
                   "model_dominated": bool(flags[yi[k], xi[k]] & FLAG_MODEL_DOMINATED),
                   "err": float(md.err[yi[k], xi[k]])}
                  for k in range(len(det["x"]))]
    for d in detections:
        if d["star_index"] >= 0:
            s = stars[d["star_index"]]
            f = fit_by_id.get(s["star_id"]) or {}
            x0, y0 = f.get("x_fit", s["x"]), f.get("y_fit", s["y"])
            cxy = to_can @ np.array([d["x"] - x0, d["y"] - y0])
            d.update({"star_id": s["star_id"], "star_mag": s["mag"], "r_px": float(np.hypot(*cxy)),
                      "r_old_px": float(old_mask_radius_arcsec(s["mag"]) / MOSAIC_SCALE_ARCSEC),
                      "dtheta_spike": float(angle_to_spike(psf, cxy[:1], cxy[1:], s)[0])})
    # External sources that fall in the newly usable zone, with the distance to the nearest
    # residual detection (for the external_without_roman test).
    ext_in_new = []
    if external_dir is not None:
        ext = _external_sets(external_dir)
        from scipy.spatial import cKDTree
        tree = cKDTree(np.column_stack([det["x"], det["y"]])) if len(det["x"]) else None
        for cat, era, edec, mag, ident, extra in (
                ("LS-DR10", ext["legacy"]["ra"], ext["legacy"]["dec"], ext["legacy"]["mag_r"], ext["legacy"]["ls_id"],
                 {"snr_r": ext["legacy"]["snr_r"], "maskbits": ext["legacy"]["maskbits"]}),
                ("Gaia-DR3", ext["gaia"]["ra_epoch"], ext["gaia"]["dec_epoch"], ext["gaia"]["phot_g_mean_mag"],
                 ext["gaia"]["source_id"], {})):
            ex, ey = star_pixels(md.wcs, np.asarray(era, float), np.asarray(edec, float))
            inside = np.isfinite(ex) & (ex >= 0) & (ey >= 0) & (ex < shape[1] - 0.5) & (ey < shape[0] - 0.5)
            for k in np.flatnonzero(inside):
                xi_, yi_ = int(round(ex[k])), int(round(ey[k]))
                if not (valid[yi_, xi_] and old_any[yi_, xi_]):
                    continue
                dmin = float(tree.query((ex[k], ey[k]))[0]) if tree is not None else np.inf
                ext_in_new.append({"catalog": cat, "id": str(ident[k]), "ra": float(era[k]), "dec": float(edec[k]),
                                   "mag": float(mag[k]), "x": float(ex[k]), "y": float(ey[k]),
                                   "nearest_residual_detection_px": dmin,
                                   **{n: (float(v[k]) if n != "maskbits" else int(v[k])) for n, v in extra.items()}})
    area = {"new_px": int(np.count_nonzero(valid & old_any)), "blank_px": int(np.count_nonzero(valid & ~old_any)),
            "old_masked_px": int(np.count_nonzero(md.usable & old_any)),
            "trust_masked_px": int(np.count_nonzero(md.usable & old_any & ~valid))}
    # The same areas restricted to the sky this mosaic owns: summed over mosaics these are union areas.
    area.update({"new_px_owned": int(np.count_nonzero(valid & old_any & owned)),
                 "blank_px_owned": int(np.count_nonzero(valid & ~old_any & owned)),
                 "old_masked_px_owned": int(np.count_nonzero(md.usable & old_any & owned)),
                 "trust_masked_px_owned": int(np.count_nonzero(md.usable & old_any & ~valid & owned))})
    area.update(distant_px)
    area["new_px_on_distant_spike_owned"] = int(np.count_nonzero(released & distant & owned))
    # Depth: median err in each zone (same-depth comparison).
    area["err_new"] = float(np.median(md.err[valid & old_any])) if area["new_px"] else np.nan
    area["err_blank"] = float(np.median(md.err[valid & ~old_any])) if area["blank_px"] else np.nan
    products = []
    if write_cutouts:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for s in stars:
            f = fit_by_id.get(s["star_id"])
            if f is None:
                continue
            x = f.get("x_fit", s["x"])
            y = f.get("y_fit", s["y"])
            r_old = float(old_mask_radius_arcsec(s["mag"]) / MOSAIC_SCALE_ARCSEC)
            y0, y1, x0, x1 = _cut(shape, x, y, r_old * 1.05 + 8)
            if y1 - y0 < 8 or x1 - x0 < 8 or not md.usable[y0:y1, x0:x1].any():
                continue
            name = f"{Path(mosaic).name.replace('_coadd.asdf', '')}_{s['star_id'].replace(':', '-')}_spikesub.asdf"
            inside = [g for g in fits if g.get("fit") and x0 - g["r_sub"] < g["x_fit"] < x1 + g["r_sub"]
                      and y0 - g["r_sub"] < g["y_fit"] < y1 + g["r_sub"]]
            tree = {
                "star": _jsonable({**s, "fit": f.get("fit"), "x_fit": f.get("x_fit"), "y_fit": f.get("y_fit"),
                                   "r_in": f.get("r_in"), "r_sub": f.get("r_sub"), "core_radius_px": f.get("core_radius_px"),
                                   "saturated": f.get("saturated"),
                                   "trust_radius_px": star_trust_px(s, f, rule),
                                   "old_mask_radius_px": r_old}),
                "stars_modelled_in_cutout": _jsonable(inside),
                "data": md.data[y0:y1, x0:x1].copy(),
                "residual": resid[y0:y1, x0:x1].astype(np.float32),
                "model": model[y0:y1, x0:x1].astype(np.float32),
                "model_uncertainty": unc[y0:y1, x0:x1].astype(np.float32),
                "err": md.err[y0:y1, x0:x1].copy(),
                "weight": md.weight[y0:y1, x0:x1].copy(),
                "context": md.context[..., y0:y1, x0:x1].copy(),
                "flags": flags[y0:y1, x0:x1].copy(),
                "flag_names": {str(k): v for k, v in FLAG_NAMES.items()},
                "wcs": sliced_wcs(md.wcs, x0, y0, (y1 - y0, x1 - x0)),
                "provenance": {"source_mosaic": md.path.name, "source_mosaic_sha256": digest[0],
                               "source_mosaic_sha256_source": digest[1],
                               "pixel_bounds": {"x0": x0, "x1": x1, "y0": y0, "y1": y1,
                                                "convention": "0-based, end-exclusive, [y0:y1, x0:x1]"},
                               "data_err_weight_context": "copied unchanged from the L3 mosaic",
                               "residual": "data - model (sum of every fitted star overlapping the cut-out)",
                               "psf_model": Path(psf_path).name, "correction_sha256": hashlib.sha256(
                                   json.dumps(correction, sort_keys=True).encode()).hexdigest() if correction else None,
                               "trust_rule": rule, "settings": SPIKES},
            }
            path = out_dir / name
            with asdf.AsdfFile(_jsonable(tree)) as af:
                retry_write(lambda: af.write_to(path))
            products.append({"star_id": s["star_id"], "path": str(path).replace("\\", "/"),
                             "bytes": path.stat().st_size})
    return {"mosaic": md.path.name, "detections": detections, "area": area, "products": products,
            "external_in_new_zone": ext_in_new}


# ---------------------------------------------------------------- tables (pyarrow + numpy)

def _table_write(rows, path):
    """Write a list of flat dicts as Parquet (columns = union of keys, missing values null)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    keys = list(dict.fromkeys(k for r in rows for k in r))
    pq.write_table(pa.table({k: pa.array([_jsonable(r.get(k)) for r in rows]) for k in keys}), path)


def _table_read(path):
    """Parquet as a dict of numpy columns (null booleans read as False, null numbers as NaN)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    out = {}
    for name in t.column_names:
        c = t[name]
        if pa.types.is_boolean(c.type):
            c = c.fill_null(False)
        out[name] = c.to_numpy(zero_copy_only=False)
    return out


def _nrows(cols):
    return len(next(iter(cols.values()))) if cols else 0


def _subset(cols, idx):
    return {k: v[idx] for k, v in cols.items()}


def _group(keys, values, fn):
    """{key tuple: fn(values of that group)}, keys sorted."""
    groups = {}
    for i, k in enumerate(zip(*[np.asarray(a).tolist() for a in keys])):
        groups.setdefault(k, []).append(i)
    values = np.asarray(values)
    return {k: fn(values[np.array(ix)]) for k, ix in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0])))}


def _med(v, q=None):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    return float(np.median(v)) if q is None else float(np.quantile(v, q))


def _write_csv(cols, path):
    import csv
    keys = list(cols)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(_nrows(cols)):
            w.writerow([cols[k][i] for k in keys])


def _row(cols, i, keys):
    return {k: _jsonable(cols[k][i].item() if hasattr(cols[k][i], "item") else cols[k][i]) for k in keys if k in cols}


# ---------------------------------------------------------------- orchestration

def _log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _reference_path(args):
    import os
    ref = Path(args.reference or os.environ.get("STPSF_PATH") or Path.home() / "data" / "stpsf-data")
    if not (ref / "version.txt").is_file():
        raise FileNotFoundError(f"STPSF reference data not found at {ref}; set STPSF_PATH or --reference")
    return ref.resolve()


def _jobs_others(prep, name):
    info, stars = _mosaic_stars(prep, name)
    return info, stars


def _holdout_summary(out, models=("stpsf", "combined", "empirical", "hybrid")):
    keys = [f"{c}_{lo}_{hi}" for lo, hi in HOLDOUT_BINS for c in ("spike", "between")]
    table = {}
    for m in models:
        table[m] = {}
        for k in keys:
            v = [o[m]["stats"][k][0] for o in out if m in o and np.isfinite(o[m]["stats"][k][0])]
            table[m][k] = {"median_rms": float(np.median(v)) if v else None, "n_stars": len(v),
                           "p84_rms": float(np.percentile(v, 84)) if v else None}
    return table


def _systematic_table(out, model="hybrid", target=1.1):
    """Smallest fractional model error f making the hold-out residual RMS <= target (median star)."""
    sysf = {"spike": [], "between": [], "centres": []}
    for lo, hi in HOLDOUT_BINS:
        sysf["centres"].append(float(np.sqrt(lo * hi)))
        for c in ("spike", "between"):
            rows = np.array([o[model]["stats"].get(f"sys_{c}_{lo}_{hi}") for o in out
                             if model in o and o[model]["stats"].get(f"sys_{c}_{lo}_{hi}") is not None], float)
            if not len(rows):
                sysf[c].append(SPIKES["fit"]["model_error_fraction"])
                continue
            med = np.nanmedian(rows, axis=0)
            ok = np.flatnonzero(med <= target)
            sysf[c].append(float(SYSTEMATIC_FRACTIONS[ok[0]]) if len(ok) else float(SYSTEMATIC_FRACTIONS[-1]))
    return sysf


def step_model(args, work, report, log=_log):
    """STPSF sky model, empirical stacks, smooth correction, hold-out comparison and final model."""
    import glob
    import pickle
    ref = _reference_path(args)
    cal = sorted(glob.glob(str(Path(args.raw) / f"*{SPIKES['stpsf']['detector'].lower()}_f158_cal.asdf")))
    if not cal:
        raise FileNotFoundError("No F158 exposure of the reference detector to orient the STPSF model")
    psf_path = work / "stpsf_f158_wfi07.npz"
    psf = build_stpsf(cal[0], ref, psf_path, log=log)
    prep = prepare(args.raw, args.master, args.external, work, log=log)
    master = load_master(args.master)
    wings, core = stack_selection(prep, master)
    log(f"stack stars: {len(wings)} wing/spike, {len(core)} core")
    stack_file = work / "stack_stars.pkl"
    if stack_file.exists():
        st = pickle.loads(stack_file.read_bytes())
    else:
        st = {"core": run_stack(core, prep, psf_path, args.master, SPIKES["empirical"]["core_radius_px"],
                                workers=args.workers, log=log),
              "wings": run_stack(wings, prep, psf_path, args.master, SPIKES["empirical"]["radius_px"],
                                 workers=args.workers, log=log)}
        stack_file.write_bytes(pickle.dumps(st, protocol=4))
    ws = sorted(st["wings"], key=lambda s: s["star"]["mag"])
    cs = sorted(st["core"], key=lambda s: s["star"]["mag"])

    def stack_of(wing_group, core_group):
        wing = stack_records(wing_group)
        if not core_group:
            return wing, {"core_only_px": 0, "combined_px": 0}
        return merge_core(wing, stack_records(core_group))

    (mean, cnt, sem), merge_all = stack_of(ws, cs)
    log(f"core stars merged into the stack centre: {merge_all}")
    np.savez_compressed(work / "stack_all.npz", mean=mean, cnt=cnt, sem=sem)
    correction = measure_correction(psf, mean, cnt, sem)
    # Hold-out: correction and empirical stack from half A (wing and core stars), tested on half B.
    a_half, b_half = ws[0::2], ws[1::2]
    (ma, ca, sa), merge_a = stack_of(a_half, cs[0::2])
    np.savez_compressed(work / "stack_A.npz", mean=ma, cnt=ca, sem=sa)
    corr_a = measure_correction(psf, ma, ca, sa)
    b_ids = {s["star"]["star_id"] for s in b_half}
    b_stars = [w for w in wings if w["star_id"] in b_ids]
    jobs = []
    groups = {}
    for s in b_stars:
        groups.setdefault(s["mosaic"], []).append(s)
    for mosaic, ss in groups.items():
        info, others = _mosaic_stars(prep, Path(mosaic).name)
        jobs.append((mosaic, [{k: s[k] for k in ("star_id", "mag", "ra", "dec", "x", "y")} for s in ss], others,
                     str(psf_path), {"combined": corr_a}, str(work / "stack_A.npz"), str(args.master),
                     psf.provenance["reference_pa_v3"], 500))
    from concurrent.futures import ProcessPoolExecutor
    out = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, res in enumerate(pool.map(_holdout_worker, jobs)):
            out.extend(res)
            log(f"  hold-out mosaics {k + 1}/{len(jobs)}")
    holdout = {"n_train": len(a_half), "n_test": len(b_stars), "bins_px": HOLDOUT_BINS,
               "summary": _holdout_summary(out), "systematic": _systematic_table(out),
               "per_star": _jsonable([{k: v for k, v in o.items()} for o in out])}
    correction["systematic"] = holdout["systematic"]
    correction["hybrid"] = {"stack": str((work / "stack_all.npz").resolve()), "taper": SPIKES["hybrid_taper_px"],
                            "stack_sha256": sha256(work / "stack_all.npz")}
    correction["provenance"] = {"stack_stars": len(ws), "core_stars": len(cs), "core_merge": merge_all,
                                "core_merge_half_a": merge_a,
                                "hold_out": "correction from half A (alternate stars in G order), tested on half B"}
    (work / "correction.json").write_text(json.dumps(_jsonable(correction), indent=1))
    (work / "holdout.json").write_text(json.dumps(_jsonable(holdout), indent=1))
    log("hold-out median residual RMS (pixel-error units):")
    for m, row in holdout["summary"].items():
        log(f"  {m}: " + ", ".join(f"{k}={v['median_rms']:.2f}" for k, v in row.items() if v["median_rms"] is not None))
    return correction


def step_fit(args, work, report, log=_log):
    from concurrent.futures import ProcessPoolExecutor
    prep = prepare(args.raw, args.master, args.external, work, log=log)
    correction = json.loads((work / "correction.json").read_text())
    psf_path = work / "stpsf_f158_wfi07.npz"
    ref_pa = SkyPSF.load(psf_path).provenance["reference_pa_v3"]
    jobs = []
    for info in prep["infos"]:
        if not prep["per_mosaic"][info["name"]]:
            continue
        _, stars = _mosaic_stars(prep, info["name"])
        jobs.append((info["path"], stars, str(psf_path), correction, str(args.master), ref_pa,
                     str(work / "fits" / info["name"].replace(".asdf", ".json"))))
    # Big mosaics (many bright stars) first, so the pool stays busy.
    jobs.sort(key=lambda j: min(s["mag"] for s in j[1]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, res in enumerate(pool.map(_fit_worker, jobs)):
            n_ok = sum(1 for f in res["fits"] if f.get("fit"))
            log(f"  fitted {k + 1}/{len(jobs)} {res['skycell']}: {n_ok}/{len(res['fits'])} stars")


def validation_sample(prep, n_faint=36, n_blank=10, seed=20261210):
    """Stars for injection-recovery: every G<12.5 target with its centre on a mosaic plus a random,
    magnitude-stratified set of fainter ones; plus blank-sky fields far from all targets."""
    rng = np.random.default_rng(seed)
    bright, faint = [], {}
    for t in prep["targets"]:
        if not t["mosaics"]:
            continue
        best = best_mosaic_for(prep["infos"], t["ra"], t["dec"])
        if best is None:
            continue
        info, x, y = best
        entry = {"star_id": t["star_id"], "mag": t["mag"], "ra": t["ra"], "dec": t["dec"], "mosaic": info["path"],
                 "x": x, "y": y}
        if t["mag"] < 12.5:
            bright.append(entry)
        else:
            faint.setdefault(int(t["mag"]), []).append(entry)
    per_bin = max(1, n_faint // max(len(faint), 1))
    chosen = list(bright)
    for k in sorted(faint):
        group = faint[k]
        idx = rng.choice(len(group), min(per_bin, len(group)), replace=False)
        chosen += [group[i] for i in idx]
    # Blank fields: covered points at least 1.5 old-mask radii from every target.
    ra = np.array([t["ra"] for t in prep["targets"]])
    dec = np.array([t["dec"] for t in prep["targets"]])
    r_old = old_mask_radius_arcsec([t["mag"] for t in prep["targets"]])
    from .catalogs import unit_vectors, separation_arcsec
    blanks = []
    tries = 0
    infos = [i for i in prep["infos"] if i["coverage"].mean() > 0.6]
    while len(blanks) < n_blank and tries < 5000:
        tries += 1
        info = infos[rng.integers(len(infos))]
        x, y = rng.uniform(400, info["shape"][1] - 400), rng.uniform(400, info["shape"][0] - 400)
        c = info["coarse"]
        if not info["coverage"][int(y // c) - 8:int(y // c) + 8, int(x // c) - 8:int(x // c) + 8].all():
            continue
        r, d = info["wcs"].forward_transform(x, y)
        sep = separation_arcsec(unit_vectors(ra, dec), unit_vectors([float(r)], [float(d)]))
        if np.any(sep < 1.5 * r_old + 20):
            continue
        blanks.append({"star_id": f"blank:{len(blanks)}", "mag": 99.0, "ra": float(r), "dec": float(d),
                       "mosaic": info["path"], "x": x, "y": y, "blank": True})
    return chosen, blanks


FRACTION_RINGS = {0.1: (0.1, 0.2), 0.2: (0.2, 0.3), 0.3: (0.3, 0.45), 0.45: (0.45, 0.6), 0.6: (0.6, 0.8),
                  0.8: (0.8, 1.0), 1.0: (1.0, 1.2)}


def derive_trust_rule(rows, fp, ring_px, blank_rows, blank_density, *, min_completeness_ratio=0.8,
                      max_flux_bias=0.1, max_fp_ratio=3.0, min_sector_samples=2):
    """Per-star trust radius from injection-recovery and false positives, then a rule in magnitude.

    For each star and tested radius fraction f (of the old mask radius), the test sources are the
    magnitudes blank sky detects at >= 90% (points and galaxies together). Fraction f passes when
    (i) on and between spikes the completeness is at least `min_completeness_ratio` x the blank
    completeness for those magnitudes, (ii) the median flux bias of recovered sources is within
    `max_flux_bias`, and (iii) in the ring that becomes usable (FRACTION_RINGS[f], in units of the
    old radius) the density of residual detections absent from the master catalogue is at most
    `max_fp_ratio` x the reference density. A sector (on or between spikes) with fewer than
    `min_sector_samples` test injections makes the fraction fail. The star's trust fraction is the smallest tested
    fraction from which every larger one passes (1.0 if the largest fails: the old mask stays).
    """
    bm = np.array([r["mag"] for r in blank_rows], float)
    bf = np.array([bool(r["found_sub"]) for r in blank_rows])
    good_mags = [float(m) for m in np.unique(bm) if bf[bm == m].mean() >= 0.9]
    good = set(good_mags)
    cb = float(bf[np.isin(bm, good_mags)].mean())
    fracs = sorted({float(r["r_frac"]) for r in rows if r.get("r_frac") is not None and np.isfinite(r["r_frac"])})
    by_star = {}
    for r in rows:
        by_star.setdefault(r["star_id"], []).append(r)
    fp_r = {}
    for f in fp:
        if f["image"] == "sub" and not f.get("in_master", False):
            fp_r.setdefault(f["star_id"], []).append(f["r_px"])
    per_star = []
    for sid, g in by_star.items():
        mag = float(g[0]["star_mag"])
        r_old = float(old_mask_radius_arcsec(mag) / MOSAIC_SCALE_ARCSEC)
        rp = np.array(fp_r.get(sid, []), float)
        status = {}
        for f in fracs:
            h = [r for r in g if r.get("r_frac") == f and float(r["mag"]) in good]
            if len(h) < 4:
                continue
            ok = True
            detail = {"n": len(h)}
            for sp in ("on", "between"):
                hh = [r for r in h if r["spike"] == sp]
                if len(hh) < min_sector_samples:
                    # Too few injections in this sector to judge it: inconclusive, so the radius fails
                    # (the old mask stays) rather than passing on the other sector alone.
                    detail[f"completeness_{sp}"] = None
                    detail[f"inconclusive_{sp}"] = int(len(hh))
                    ok = False
                    continue
                c = float(np.mean([bool(r["found_sub"]) for r in hh]))
                detail[f"completeness_{sp}"] = c
                ok &= c >= min_completeness_ratio * cb
            found = [r["flux_sub"] / r["true_flux"] - 1 for r in h if r["found_sub"] and r.get("flux_sub") is not None]
            bias = _med(found)
            detail["flux_bias"] = bias
            ok &= bool(bias is not None and abs(bias) <= max_flux_bias)
            lo, hi = FRACTION_RINGS.get(float(f), (f, f * 1.2))
            area = ring_px.get(sid, {}).get(f"{lo}-{hi}")
            if area and fp:
                n = int(np.count_nonzero((rp >= lo * r_old) & (rp < hi * r_old)))
                detail["fp_ratio"] = float(n / area / blank_density) if blank_density > 0 else np.nan
                detail["fp_count"] = n
                # Small rings hold few pixels: require at least 3 excess detections before failing.
                expected = blank_density * area
                ok &= bool(detail["fp_ratio"] <= max_fp_ratio or n < expected + 3)
            status[float(f)] = (bool(ok), detail)
        trust = 1.0
        for f in sorted(status, reverse=True):
            if status[f][0]:
                trust = f
            else:
                break
        per_star.append({"star_id": sid, "mag": mag, "trust_fraction": float(trust), "r_old_px": r_old,
                         "trust_px": float(trust * r_old), "tests": {str(k): v for k, v in status.items()}})
    pm = np.array([p["mag"] for p in per_star], float)
    pf = np.array([p["trust_fraction"] for p in per_star], float)
    edges = [0, 10, 11.5, 13, 14.5, 16, 18]
    mags, fr = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (pm >= lo) & (pm < hi)
        if sel.any():
            mags.append(float(np.median(pm[sel])))
            fr.append(float(np.percentile(pf[sel], 90)))
    rule = {"mag": mags, "fraction": fr, "min_px": 10.0, "core_pad_px": 10.0,
            "definition": "trust radius = clip(fraction(mag) x old mask radius, max(min_px, r_in + core_pad_px), "
                          "old mask radius); fraction(mag) = 90th percentile of the per-star trust fractions in "
                          "magnitude bins, interpolated linearly (held flat beyond the end bins)",
            "criteria": {"min_completeness_ratio": min_completeness_ratio, "max_flux_bias": max_flux_bias,
                         "max_fp_ratio": max_fp_ratio, "min_sector_samples": min_sector_samples,
                         "test_mags": good_mags,
                         "blank_completeness_at_test_mags": cb}}
    return rule, per_star


def _match_sky(ra, dec, ref_ra, ref_dec, radius_arcsec):
    from .firstlook import _nearest_with_sep
    if len(ra) == 0 or len(ref_ra) == 0:
        return np.full(len(ra), -1), np.full(len(ra), np.nan)
    return _nearest_with_sep(np.asarray(ra, float), np.asarray(dec, float), np.asarray(ref_ra, float),
                             np.asarray(ref_dec, float), radius_arcsec)


def _external_sets(external_dir):
    import pyarrow.parquet as pq
    from .external import propagate_gaia
    out = {}
    lpath = Path(external_dir) / "legacy_dr10.parquet"
    if lpath.exists():
        ls = pq.read_table(lpath)
        out["legacy"] = {c: ls[c].to_numpy(zero_copy_only=False) for c in ls.column_names}
    else:
        # No Legacy Surveys catalogue for this field (not covered, or not fetched): empty columns, so the
        # Legacy cross-checks report zero matches and the Legacy-coverage lead test passes nothing.
        out["legacy"] = {c: np.zeros(0, float) for c in ("ra", "dec", "mag_r", "snr_r", "maskbits", "ls_id")}
        out["legacy_missing"] = True
    g = pq.read_table(Path(external_dir) / "gaia_dr3.parquet")
    g = {c: g[c].to_numpy(zero_copy_only=False) for c in g.column_names}
    g["ra_epoch"], g["dec_epoch"] = propagate_gaia(g)
    out["gaia"] = g
    return out


def step_validate(args, work, report, log=_log, *, cfg=None, tag=""):
    """Injection-recovery and false positives; derive the trust rule (dense run, cfg=INJECT).

    With `tag` (e.g. "_sparse") the stars are rerun with `cfg` into work/validate<tag>/ and written to
    validation<tag>.json etc.; the blank fields are shared with the dense run (work/validate/).
    """
    from concurrent.futures import ProcessPoolExecutor
    cfg = cfg or INJECT
    prep = prepare(args.raw, args.master, args.external, work, log=log)
    correction = json.loads((work / "correction.json").read_text())
    psf_path = work / "stpsf_f158_wfi07.npz"
    ref_pa = SkyPSF.load(psf_path).provenance["reference_pa_v3"]
    chosen, blanks = validation_sample(prep)
    log(f"injection-recovery: {len(chosen)} stars, {len(blanks)} blank fields")
    vdir = work / f"validate{tag}"
    vdir.mkdir(parents=True, exist_ok=True)
    blank_dir = work / "validate"  # blank fields are shared by every tag
    blank_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in sorted(chosen + blanks, key=lambda s: s["mag"]):
        cache = (blank_dir if s.get("blank") else vdir) / f"{s['star_id'].replace(':', '-')}.json"
        if cache.exists():
            continue
        _, others = _mosaic_stars(prep, Path(s["mosaic"]).name)
        jobs.append(((s["mosaic"], {k: s[k] for k in ("star_id", "mag", "x", "y") if k in s} | (
            {"blank": True} if s.get("blank") else {}), others, str(psf_path), correction, str(args.master),
            ref_pa, INJECT if s.get("blank") else cfg), cache))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_injection_worker, j): c for j, c in jobs}
        from concurrent.futures import as_completed
        for k, fut in enumerate(as_completed(futures)):
            res = fut.result()
            futures[fut].write_text(json.dumps(_jsonable(res)))
            log(f"  injection {k + 1}/{len(jobs)} {res['star']['star_id']} G={res['star']['mag']:.2f}: "
                f"{len(res['rows'])} injections")
    wanted = {s["star_id"] for s in chosen + blanks}
    results = [json.loads(p.read_text()) for p in sorted(vdir.glob("*.json"))]
    if tag:
        results += [json.loads(p.read_text()) for p in sorted(blank_dir.glob("blank-*.json"))]
    results = [r for r in results if r["star"]["star_id"] in wanted]
    results = drop_distant_spikes(results, chosen + blanks, prep, load_model(psf_path, correction), work)
    stars = [r for r in results if not r["star"]["star_id"].startswith("blank:")]
    blank = [r for r in results if r["star"]["star_id"].startswith("blank:")]
    rows = [row for r in stars for row in r["rows"]]
    blank_rows = [row for r in blank for row in r["rows"]]
    master = load_master(args.master)
    ext = _external_sets(args.external)
    fp = [f for r in results for f in r["fp"]]
    if fp:
        ra = np.array([f["ra"] for f in fp])
        dec = np.array([f["dec"] for f in fp])
        im, _ = _match_sky(ra, dec, master["ra"], master["dec"], SPIKES["match_radius_arcsec"])
        il, _ = _match_sky(ra, dec, ext["legacy"]["ra"], ext["legacy"]["dec"], 0.5)
        ig, _ = _match_sky(ra, dec, ext["gaia"]["ra_epoch"], ext["gaia"]["dec_epoch"], 0.3)
        for k, f in enumerate(fp):
            f["in_master"] = bool(im[k] >= 0)
            f["in_legacy"] = bool(il[k] >= 0)
            f["in_gaia"] = bool(ig[k] >= 0)
    blank_fp = [f for f in fp if f["star_id"].startswith("blank:") and f["image"] == "sub"]
    blank_px = sum(r["area"]["usable_px"] for r in blank)
    blank_density = sum(1 for f in blank_fp if not f["in_master"]) / max(blank_px, 1)
    blank_density_all = len(blank_fp) / max(blank_px, 1)
    ring_px = {r["star"]["star_id"]: r["area"]["usable_px_by_frac"] for r in stars}
    # False-positive reference: the ring just outside the old mask (1.0-1.2 x r_old), pooled over all
    # stars. firstlook already treats that sky as usable, and master_l3 is less complete next to bright
    # stars than in blank fields (the unsubtracted image shows the same excess of non-master detections),
    # so blank fields would be the wrong baseline for "did the subtraction add spurious sources".
    lo_c, hi_c = FRACTION_RINGS[1.0]
    r_old_of = {r["star"]["star_id"]: r["area"]["r_old_px"] for r in stars}
    ctrl_px = sum(v.get(f"{lo_c}-{hi_c}", 0) for v in ring_px.values())
    ctrl_n = sum(1 for f in fp if f["image"] == "sub" and not f["star_id"].startswith("blank:")
                 and not f.get("in_master", False) and f["star_id"] in r_old_of
                 and lo_c * r_old_of[f["star_id"]] <= f["r_px"] < hi_c * r_old_of[f["star_id"]])
    control_density = ctrl_n / max(ctrl_px, 1)
    reference_density = max(control_density, blank_density)
    rule, per_star = derive_trust_rule(rows, [f for f in fp if not f["star_id"].startswith("blank:")], ring_px,
                                       blank_rows, reference_density)
    seeds = {r["star"]["star_id"]: r.get("seed") for r in results}
    for p in per_star:
        p["injection_seed"] = seeds.get(p["star_id"])
    rule["criteria"]["fp_reference"] = "non-master detection density in the 1.0-1.2 x r_old ring, pooled over stars"
    rule["criteria"]["fp_reference_per_px"] = reference_density
    out = {"rule": rule, "per_star": per_star, "blank": {"fields": len(blank), "usable_px": blank_px,
                                                         "detections_per_px": blank_density_all,
                                                         "non_master_detections_per_px": blank_density},
           "injection_seeds": seeds,
           "control_ring": {"fraction_range": [lo_c, hi_c], "usable_px": ctrl_px, "non_master_detections": ctrl_n,
                            "non_master_detections_per_px": control_density},
           "distant_spikes": {"dropped_detections": {r["star"]["star_id"]: r["fp_dropped_on_distant_spikes"]
                                                     for r in results if r["fp_dropped_on_distant_spikes"]},
                              "note": "ring areas in ring_px are without the flagged spikes"},
           "ring_px": ring_px,
           "inject_settings": cfg, "own_spikes": OWN_SPIKES, "n_realisations": {r["star"]["star_id"]: r.get("n_realisations")
                                                      for r in stars}}
    (work / f"validation{tag}.json").write_text(json.dumps(_jsonable(out), indent=1))
    _table_write(rows + blank_rows, work / f"injections{tag}.parquet")
    _table_write(fp, work / f"residual_detections_validation{tag}.parquet")
    log(f"trust rule: mag {np.round(rule['mag'], 2).tolist()} fraction {rule['fraction']}")
    return out


def step_validate_sparse(args, work, report, log=_log):
    """Sparse injection-recovery (INJECT_SPARSE): at most 2 injected sources per realisation."""
    return step_validate(args, work, report, log, cfg=INJECT_SPARSE, tag="_sparse")


def estimate_product_bytes(prep):
    total = 0
    for name, idx in prep["per_mosaic"].items():
        for k in idx:
            r = old_mask_radius_arcsec(prep["targets"][k]["mag"]) / MOSAIC_SCALE_ARCSEC * 1.05 + 8
            total += (2 * r) ** 2 * 30  # 7 float32 planes, uint32 context, uint16 flags
    return total


def mosaic_neighbours(prep, max_sep_arcsec=900.0):
    """Mosaic centres and, per mosaic, the overlapping neighbours for ownership_mask."""
    from .catalogs import unit_vectors, separation_arcsec
    centres = {}
    for info in prep["infos"]:
        cy, cx = (np.asarray(info["shape"], float) - 1) / 2
        r, d = info["wcs"].forward_transform(cx, cy)
        centres[info["name"]] = (float(r), float(d))
    names = list(centres)
    vec = unit_vectors([centres[n][0] for n in names], [centres[n][1] for n in names])
    out = {}
    for info in prep["infos"]:
        sep = separation_arcsec(vec, vec[names.index(info["name"])])
        out[info["name"]] = [{"path": o["path"], "centre": centres[o["name"]], "coverage": o["coverage"],
                              "coarse": o["coarse"]}
                             for o, d in zip(prep["infos"], sep) if o["name"] != info["name"] and d < max_sep_arcsec]
    return centres, out


def step_products(args, work, report, log=_log):
    import shutil
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from .catalogs import receipt_digests
    prep = prepare(args.raw, args.master, args.external, work, log=log)
    correction = json.loads((work / "correction.json").read_text())
    rule = json.loads((work / "validation.json").read_text())["rule"]
    psf_path = work / "stpsf_f158_wfi07.npz"
    ref_pa = SkyPSF.load(psf_path).provenance["reference_pa_v3"]
    need = estimate_product_bytes(prep)
    free = shutil.disk_usage(work).free
    write = free - need > args.min_free_gb * 1e9
    log(f"cut-out products need about {need / 1e9:.1f} GB; {free / 1e9:.0f} GB free; writing={write}")
    digests = receipt_digests(args.receipts)
    centres, neighbours = mosaic_neighbours(prep)
    very_bright = very_bright_stars(prep, load_model(psf_path, correction))
    log(f"spikes beyond the model are flagged for {len(very_bright)} stars")
    jobs = []
    for info in prep["infos"]:
        fit_path = work / "fits" / info["name"].replace(".asdf", ".json")
        if not fit_path.exists():
            continue
        _, stars = _mosaic_stars(prep, info["name"])
        dg = (digests.get(info["name"]), "receipt") if info["name"] in digests else (None, "missing")
        nbs = neighbours[info["name"]]
        jobs.append((info["path"], str(fit_path), stars, str(psf_path), correction, ref_pa, rule,
                     str(work / "cutouts"), dg, write, str(args.external), centres[info["name"]], nbs, very_bright))
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_products_worker, j) for j in jobs]
        for k, fut in enumerate(as_completed(futures)):
            res = fut.result()
            results.append(res)
            log(f"  products {k + 1}/{len(jobs)} {res['mosaic']}: {len(res['detections'])} detections, "
                f"{len(res['products'])} cut-outs")
    (work / "products.json").write_text(json.dumps(_jsonable(
        {"mosaics": [{k: v for k, v in r.items() if k != "detections"} for r in results]}), indent=1))
    _table_write([d for r in results for d in r["detections"]], work / "residual_detections.parquet")
    _table_write([d | {"mosaic": r["mosaic"]} for r in results for d in r["external_in_new_zone"]],
                 work / "external_in_new_zone.parquet")
    return results


def find_leads(work, master_path, external_dir, log=_log):
    """New-zone residual detections that are not in master_l3 and their firstlook-style lead tests.

    Only F158 is star-subtracted, so the multi-band lists cannot be rebuilt. Two firstlook lists
    have an F158 analogue and are applied: `unmatched_bright` (compact, S/N > 20, >= 2 mag above the
    local Legacy r 5-sigma depth, no external source within 1.5", inside Legacy coverage, outside
    resolved Legacy galaxies and the NGC 1316 mask) and `external_without_roman` (Legacy/Gaia
    sources in the new zones with no Roman master source and no residual detection within 1.5",
    applied in step_report). Returns dicts of numpy columns.
    """
    from . import firstlook as F
    det = _table_read(work / "residual_detections.parquet")
    master = load_master(master_path)
    ext = _external_sets(external_dir)
    zone = det["zone"]
    new = _subset(det, zone == "new")
    blank = _subset(det, zone == "blank")
    for frame in (new, blank):
        im, _ = _match_sky(frame["ra"], frame["dec"], master["ra"], master["dec"], SPIKES["match_radius_arcsec"])
        frame["in_master"] = im >= 0
        il, _ = _match_sky(frame["ra"], frame["dec"], ext["legacy"]["ra"], ext["legacy"]["dec"], 0.5)
        frame["in_legacy"] = il >= 0
        ig, _ = _match_sky(frame["ra"], frame["dec"], ext["gaia"]["ra_epoch"], ext["gaia"]["dec_epoch"], 0.3)
        frame["in_gaia"] = ig >= 0

    # Overlapping mosaics can list the same source twice: keep one per 0.15" group.
    def dedupe(frame):
        if not _nrows(frame):
            return frame
        frame = _subset(frame, np.argsort(-np.asarray(frame["peak_snr"], float), kind="stable"))
        keep = np.ones(_nrows(frame), bool)
        from scipy.spatial import cKDTree
        from .catalogs import unit_vectors, chord
        tree = cKDTree(unit_vectors(frame["ra"], frame["dec"]))
        for i, j in sorted(tree.query_pairs(chord(0.15))):
            if keep[i] and keep[j]:
                keep[j] = False
        return _subset(frame, keep)
    if "owned" in det:
        # Each sky position belongs to one mosaic (ownership_mask): keep only owned detections, so
        # counts match the union areas and nothing in a skycell overlap is counted twice.
        new = _subset(new, np.asarray(new["owned"], bool))
        blank_u = _subset(blank, np.asarray(blank["owned"], bool))
    else:
        new = dedupe(new)
        blank_u = dedupe(blank)
    cand = _subset(new, ~new["in_master"])
    flux = np.asarray(cand["flux"], float)
    area = np.asarray(cand["area"], float)
    cand["f158_mag"] = data_flux_to_mag(flux)
    cand["snr"] = flux / (np.asarray(cand["err"], float) * np.sqrt(np.maximum(area, 1.0)))
    ext_ra, ext_dec = F._all_external_positions(external_dir)
    legacy = ext["legacy"]
    no_legacy = bool(ext.get("legacy_missing"))
    cut = F.SELECTION["unmatched_bright"]
    ra, dec = np.asarray(cand["ra"], float), np.asarray(cand["dec"], float)
    lra, ldec = np.asarray(legacy["ra"], float), np.asarray(legacy["dec"], float)
    if len(ra) and no_legacy:
        # Without a Legacy catalogue there is no depth or coverage to test against: the lead test is
        # undetermined and selects nothing.
        local_r = np.full(len(ra), np.nan)
        far = F._no_neighbour(ra, dec, ext_ra, ext_dec, cut["no_external_within_arcsec"])
        covered = np.zeros(len(ra), bool)
        outside_gal = np.ones(len(ra), bool)
        in_ngc = F.ngc1316_mask(ra, dec)
    elif len(ra):
        local_r = F.local_median(ra, dec, lra, ldec, F.nanomaggie_depth_to_mag(legacy["psfdepth_r"]))
        far = F._no_neighbour(ra, dec, ext_ra, ext_dec, cut["no_external_within_arcsec"])
        covered = F.neighbour_count(ra, dec, lra, ldec, cut["ls_coverage_radius_arcsec"]) >= cut["ls_coverage_min_sources"]
        outside_gal = ~F._inside_resolved_galaxies(ra, dec, legacy)
        in_ngc = F.ngc1316_mask(ra, dec)
    else:
        local_r = np.array([])
        far = covered = outside_gal = in_ngc = np.zeros(0, bool)
    compact = area < 80  # segment area in 0.055" pixels; point sources at S/N 20 cover ~20-60
    cand["margin_over_ls_depth"] = local_r - cand["f158_mag"]
    cand["no_external_1p5"] = far
    cand["ls_covered"] = covered
    cand["outside_resolved_galaxy"] = outside_gal
    cand["in_ngc1316_mask"] = in_ngc
    cand["unmatched_bright"] = (far & covered & outside_gal & ~in_ngc & compact & (cand["snr"] > cut["min_f062_snr"])
                                & (cand["margin_over_ls_depth"] > cut["min_margin_over_ls_depth_mag"])
                                & ~np.asarray(cand["model_dominated"], bool))
    return {"new": new, "blank": blank_u, "candidates": cand}


# ---------------------------------------------------------------- report

def _stretch(img, sigma, lo=-2.0, hi=8.0):
    return np.clip(np.arcsinh(img / (3 * sigma)), lo, hi)


def contact_sheet(work, out_path, star_ids, half_px=500, max_px=420, title=""):
    """Original, model, residual (and residual with the trust radius) for a few stars, from cut-outs."""
    import asdf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import zoom
    files = {p.name: p for p in (Path(work) / "cutouts").glob("*_spikesub.asdf")}
    rows = []
    for sid in star_ids:
        cand = [p for n, p in files.items() if n.endswith(f"_{sid.replace(':', '-')}_spikesub.asdf")]
        if not cand:
            continue
        # The cut-out with the most usable pixels around the star.
        best = None
        for p in cand:
            with asdf.open(p, lazy_load=True, memmap=False) as af:
                st = af["star"]
                if st.get("x_fit") is None:
                    continue  # no fit in this mosaic: nothing was subtracted, so there is nothing to show
                b = af["provenance"]["pixel_bounds"]
                x, y = st["x_fit"] - b["x0"], st["y_fit"] - b["y0"]
                fl = np.asarray(af["flags"])
                h = int(min(half_px, max(st["old_mask_radius_px"] * 1.05, 60)))
                yy, xx = int(round(y)), int(round(x))
                win = (slice(max(0, yy - h), yy + h), slice(max(0, xx - h), xx + h))
                good = np.count_nonzero((fl[win] & FLAG_NO_DATA) == 0)
                if best is None or good > best[0]:
                    best = (good, p, win, x - win[1].start, y - win[0].start)
        if best is None:
            continue
        _, p, win, cx, cy = best
        with asdf.open(p, lazy_load=True, memmap=False) as af:
            st = dict(af["star"])
            d = np.asarray(af["data"])[win].astype(float)
            m = np.asarray(af["model"])[win].astype(float)
            r = np.asarray(af["residual"])[win].astype(float)
            e = np.asarray(af["err"])[win].astype(float)
            fl = np.asarray(af["flags"])[win]
        clean = np.isfinite(r) & ((fl & (FLAG_NO_DATA | FLAG_MODEL_DOMINATED | FLAG_CORE_MARGIN)) == 0)
        sky = float(np.median(r[clean])) if clean.sum() > 100 else 0.0
        sig = float(np.nanmedian(e[np.isfinite(e)]))
        rows.append((st, d - sky, m, r - sky, fl, sig, cx, cy))
    if not rows:
        return None
    fig, axes = plt.subplots(len(rows), 4, figsize=(12, 3.05 * len(rows)))
    axes = np.atleast_2d(axes)
    for (st, d, m, r, fl, sig, cx, cy), ax in zip(rows, axes):
        scale = min(1.0, max_px / max(d.shape))
        for a, img, name in zip(ax, (d, m, r, r), ("original", "star model", "residual", "residual, trust zone")):
            show = _stretch(np.nan_to_num(img, nan=0.0), sig)
            if scale < 1:
                show = zoom(show, scale, order=1)
            a.imshow(show, origin="lower", cmap="gray", vmin=-2, vmax=6, interpolation="nearest")
            if name == "residual, trust zone":
                # Tint (do not hide) the pixels still excluded: inside the trust radius or no data.
                excl = ((fl & (FLAG_INSIDE_TRUST | FLAG_NO_DATA)) != 0).astype(float)
                if scale < 1:
                    excl = zoom(excl, scale, order=0)
                a.imshow(np.ma.masked_equal(excl, 0), origin="lower", cmap="autumn", alpha=0.25, vmin=0, vmax=1,
                         interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            if ax is axes[0]:
                a.set_title(name, fontsize=10)
            if name.startswith("residual, trust"):
                for rad, col in ((st["trust_radius_px"], "tab:orange"), (st["old_mask_radius_px"], "tab:cyan")):
                    a.add_patch(plt.Circle((cx * scale, cy * scale), rad * scale, fill=False, color=col, lw=0.8))
        ax[0].set_ylabel(f"{st['star_id'].split(':')[0]} {st['mag_source'].split()[0]}={st['mag']:.1f}\n"
                         f"F158 fit={data_flux_to_mag(st['fit']['amplitude']):.1f}", fontsize=8)
    fig.suptitle(title + "  (asinh stretch, 3x pixel error; orange circle/tint: trust radius, still excluded; cyan: old mask)",
                 fontsize=9)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=60)
    plt.close(fig)
    return out_path


def _completeness_table(t, which, by=("r_frac", "spike"), mags=None):
    sel = np.ones(_nrows(t), bool) if mags is None else np.isin(t["mag"], mags)
    g = _group([t[b][sel] for b in by], np.asarray(t[f"found_{which}"][sel], float),
               lambda v: (float(v.mean()), int(v.size)))
    return {"|".join(map(str, k)): {"completeness": c, "n": n} for k, (c, n) in g.items()}


def summarise_validation(work):
    inj = _table_read(work / "injections.parquet")
    val = json.loads((work / "validation.json").read_text())
    is_blank = inj["spike"] == "blank"
    stars = _subset(inj, ~is_blank)
    blank = _subset(inj, is_blank)
    test = val["rule"]["criteria"]["test_mags"]
    out = {"n_injections": _nrows(stars), "n_blank_injections": _nrows(blank),
           "n_stars": int(len(np.unique(stars["star_id"].astype(str)))), "test_mags": test}
    out["blank_completeness_by_mag"] = {str(k[0]): float(v) for k, v in _group(
        [blank["mag"]], np.asarray(blank["found_sub"], float), np.mean).items()}
    for which in ("sub", "raw"):
        out[f"completeness_{which}_by_frac_spike_testmags"] = _completeness_table(stars, which, mags=test)
        out[f"completeness_{which}_by_mag"] = _completeness_table(stars, which, by=("mag",))
        out[f"completeness_{which}_by_frac_mag"] = _completeness_table(stars, which, by=("r_frac", "mag"))
        f = _subset(stars, np.asarray(stars[f"found_{which}"], bool))
        rel = np.asarray(f[f"flux_{which}"], float) / np.asarray(f["true_flux"], float) - 1
        out[f"flux_bias_{which}_by_frac"] = {str(k[0]): {"median": _med(v), "p16": _med(v, 0.16), "p84": _med(v, 0.84),
                                                          "n": int(v.size)}
                                             for k, v in _group([f["r_frac"]], rel, lambda v: v).items()}
        out[f"flux_bias_{which}_by_mag"] = {str(k[0]): {"median": _med(v), "n": int(v.size)}
                                            for k, v in _group([f["mag"]], rel, lambda v: v).items()}
        pos = np.hypot(np.asarray(f[f"dx_{which}"], float), np.asarray(f[f"dy_{which}"], float)) * MOSAIC_SCALE_ARCSEC
        out[f"position_error_arcsec_{which}_by_mag"] = {str(k[0]): v for k, v in _group([f["mag"]], pos, _med).items()}
        out[f"position_error_arcsec_{which}_by_frac"] = {str(k[0]): v for k, v in _group([f["r_frac"]], pos, _med).items()}
    # Outside the trust radius only (what the products will use).
    per = {p["star_id"]: p["trust_fraction"] for p in val["per_star"]}
    trust = np.array([per.get(k, np.nan) for k in stars["star_id"]], float)
    ok = _subset(stars, np.asarray(stars["r_frac"], float) >= trust)
    tm = np.isin(ok["mag"], test)
    out["outside_trust"] = {"n": _nrows(ok)}
    for which in ("sub", "raw"):
        fw = np.asarray(ok[f"found_{which}"], float)
        out["outside_trust"][f"completeness_{which}_testmags"] = float(fw[tm].mean()) if tm.any() else None
        out["outside_trust"][f"completeness_{which}_by_spike_testmags"] = {
            str(k[0]): float(v) for k, v in _group([ok["spike"][tm]], fw[tm], np.mean).items()}
        out["outside_trust"][f"completeness_{which}_by_mag"] = {
            str(k[0]): float(v) for k, v in _group([ok["mag"]], fw, np.mean).items()}
        fm = fw.astype(bool)
        out["outside_trust"][f"flux_bias_{which}_median"] = _med(
            np.asarray(ok[f"flux_{which}"], float)[fm] / np.asarray(ok["true_flux"], float)[fm] - 1)
        out["outside_trust"][f"flux_bias_{which}_testmags_median"] = _med(
            np.asarray(ok[f"flux_{which}"], float)[fm & tm] / np.asarray(ok["true_flux"], float)[fm & tm] - 1)
    bt = np.isin(blank["mag"], test)
    out["outside_trust"]["blank_completeness_testmags"] = float(np.asarray(blank["found_sub"], float)[bt].mean())
    # Star amplitude change caused by the injected sources (does the fit react to them?)
    first = {}
    for i, k in enumerate(zip(stars["star_id"].tolist(), stars["realisation"].tolist())):
        first.setdefault(k, i)
    ac = np.asarray(stars["star_amp_change"], float)[sorted(first.values())] if "star_amp_change" in stars else np.array([])
    ac = ac[np.isfinite(ac)]
    out["star_amplitude_change"] = {"median": _med(ac), "p95_abs": _med(np.abs(ac), 0.95)}
    return out


def false_positive_summary(work):
    fp = _table_read(work / "residual_detections_validation.parquet")
    val = json.loads((work / "validation.json").read_text())
    per = {p["star_id"]: p for p in val["per_star"]}
    out = {"blank_non_master_per_arcmin2": val["blank"]["non_master_detections_per_px"] / (MOSAIC_SCALE_ARCSEC / 60) ** 2,
           "blank_all_per_arcmin2": val["blank"]["detections_per_px"] / (MOSAIC_SCALE_ARCSEC / 60) ** 2,
           "by_image": {}}
    if not _nrows(fp):
        return out
    s = _subset(fp, np.array([not str(k).startswith("blank:") for k in fp["star_id"]], bool))
    r_old = np.array([per.get(k, {}).get("r_old_px", np.nan) for k in s["star_id"]], float)
    trust = np.array([per.get(k, {}).get("trust_px", np.nan) for k in s["star_id"]], float)
    r = np.asarray(s["r_px"], float)
    inm = np.asarray(s["in_master"], bool)
    for img in ("sub", "raw"):
        z = (s["image"] == img) & (r >= trust) & (r < r_old)
        nm = z & ~inm
        out["by_image"][img] = {"n": int(z.sum()), "n_not_in_master": int(nm.sum()),
                                "n_not_in_master_but_in_legacy": int((nm & np.asarray(s["in_legacy"], bool)).sum()),
                                "n_not_in_master_in_gaia": int((nm & np.asarray(s["in_gaia"], bool)).sum())}
        dt = np.asarray(s["dtheta_spike"], float)[nm]
        hist, edges = np.histogram(dt[np.isfinite(dt)], bins=np.arange(0, 32, 2.0))
        out["by_image"][img]["dtheta_hist"] = hist.tolist()
        out["by_image"][img]["dtheta_edges"] = edges.tolist()
    return out


def run_cli(args):
    work = Path(args.work)
    report = Path(args.report)
    work.mkdir(parents=True, exist_ok=True)
    order = ["model", "fit", "validate", "products", "report"]
    steps = order if args.spikes_command == "all" else [args.spikes_command]
    manifest_path = work / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"steps": {}}
    for st in steps:
        _log(f"step {st}")
        fn = globals().get(f"step_{st.replace('-', '_')}")
        if fn is None:
            from . import detector_model, newzone, spike_stats
            name = f"step_{st.replace('-', '_')}"
            fn = next(getattr(m, name) for m in (spike_stats, detector_model, newzone) if hasattr(m, name))
        fn(args, work, report)
        manifest["steps"][st] = manifest_header() | {"argv": {k: str(v) for k, v in vars(args).items()}}
        manifest_path.write_text(json.dumps(_jsonable(manifest), indent=1, default=str))


def _plot_validation(work, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    inj = _table_read(work / "injections.parquet")
    val = json.loads((work / "validation.json").read_text())
    test = val["rule"]["criteria"]["test_mags"]
    is_blank = inj["spike"] == "blank"
    in_test = np.isin(inj["mag"], test)
    frac = np.asarray(inj["r_frac"], float)
    mag = np.asarray(inj["mag"], float)
    label = {"sub": "subtracted", "raw": "no subtraction"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ax = axes[0]
    for sp, ls in (("on", "-"), ("between", "--")):
        for which, col in (("sub", "tab:blue"), ("raw", "tab:red")):
            sel = ~is_blank & in_test & (inj["spike"] == sp)
            g = _group([frac[sel]], np.asarray(inj[f"found_{which}"], float)[sel], np.mean)
            ax.plot([k[0] for k in g], list(g.values()), ls, color=col, marker="o", ms=3,
                    label=f"{label[which]}, {sp} spike")
    ax.axhline(float(np.asarray(inj["found_sub"], float)[is_blank & in_test].mean()), color="k", lw=0.8,
               label="blank sky")
    ax.set_xlabel("radius / old mask radius")
    ax.set_ylabel(f"completeness, F158 {min(test):.0f}-{max(test):.0f}")
    ax.legend(fontsize=7)
    ax = axes[1]
    for which, col in (("sub", "tab:blue"), ("raw", "tab:red")):
        g = _group([mag[~is_blank]], np.asarray(inj[f"found_{which}"], float)[~is_blank], np.mean)
        ax.plot([k[0] for k in g], list(g.values()), color=col, marker="o", ms=3, label=label[which])
    g = _group([mag[is_blank]], np.asarray(inj["found_sub"], float)[is_blank], np.mean)
    ax.plot([k[0] for k in g], list(g.values()), color="k", marker="o", ms=3, label="blank sky")
    ax.set_xlabel("injected F158 AB mag")
    ax.set_ylabel("completeness (all radii)")
    ax.legend(fontsize=7)
    ax = axes[2]
    for which, col in (("sub", "tab:blue"), ("raw", "tab:red")):
        sel = ~is_blank & in_test & np.asarray(inj[f"found_{which}"], bool)
        rel = np.asarray(inj[f"flux_{which}"], float)[sel] / np.asarray(inj["true_flux"], float)[sel] - 1
        g = _group([frac[sel]], rel, lambda v: (_med(v), _med(v, 0.16), _med(v, 0.84)))
        xs = np.array([k[0] for k in g]) + (0.01 if which == "raw" else 0)
        med = np.array([v[0] for v in g.values()], float)
        lo = np.array([v[1] for v in g.values()], float)
        hi = np.array([v[2] for v in g.values()], float)
        ax.errorbar(xs, med, yerr=[med - lo, hi - med], color=col, marker="o", ms=3, capsize=2, label=label[which])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylim(-1, 2)
    ax.set_xlabel("radius / old mask radius")
    ax.set_ylabel("flux bias (recovered, test mags)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = Path(out_dir) / "injection_recovery.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path


LEAD_KEYS = ("ra", "dec", "f158_mag", "snr", "area", "peak_snr", "margin_over_ls_depth", "mosaic", "star_id",
             "star_mag", "r_px", "r_old_px", "dtheta_spike", "model_dominated")


def step_report(args, work, report, log=_log):
    prep = prepare(args.raw, args.master, args.external, work, log=log)
    report = Path(report)
    report.mkdir(parents=True, exist_ok=True)
    summary = {"targets": prep["target_summary"],
               "targets_touching_f158": sum(1 for t in prep["targets"] if t["mosaics"]),
               "star_mosaic_pairs": sum(len(v) for v in prep["per_mosaic"].values())}
    rolls = [i["rolls"] for i in prep["infos"]]
    summary["rolls"] = {"mosaics": len(rolls),
                        "max_distinct_rolls_per_mosaic": max(len(r["distinct_rolls"]) for r in rolls),
                        "pa_v3_min": min(min(e["pa_v3"] for e in i["exposures"]) for i in prep["infos"]),
                        "pa_v3_max": max(max(e["pa_v3"] for e in i["exposures"]) for i in prep["infos"]),
                        "max_spread_within_mosaic": max(r["pa_v3_spread"] for r in rolls),
                        "exposures_per_mosaic": [min(r["n_exposures"] for r in rolls),
                                                 max(r["n_exposures"] for r in rolls)]}
    psf = SkyPSF.load(work / "stpsf_f158_wfi07.npz")
    summary["psf"] = {k: v for k, v in psf.provenance.items() if k not in ("azimuthal_median",)}
    summary["psf"]["spike_angles_deg"] = np.asarray(psf.spike_angles()).tolist()
    corr = json.loads((work / "correction.json").read_text())
    summary["correction"] = {"warp_deg": corr["warp"], "spike_factor": corr["spike"],
                             "between_factor": corr["between"], "systematic": corr.get("systematic")}
    hold = json.loads((work / "holdout.json").read_text())
    summary["holdout"] = {k: hold[k] for k in ("n_train", "n_test", "summary", "systematic")}
    fits = [f for p in sorted((work / "fits").glob("*.json")) for f in json.loads(p.read_text())["fits"]]
    summary["fits"] = {"star_mosaic_pairs": len(fits), "fitted": sum(1 for f in fits if f.get("fit"))}
    summary["validation"] = summarise_validation(work)
    summary["false_positives"] = false_positive_summary(work)
    val = json.loads((work / "validation.json").read_text())
    summary["trust_rule"] = val["rule"]
    summary["trust_per_star"] = [{k: p[k] for k in ("star_id", "mag", "trust_fraction", "r_old_px", "trust_px")}
                                 for p in val["per_star"]]
    prod = json.loads((work / "products.json").read_text())
    areas = [m["area"] for m in prod["mosaics"]]
    px2 = (MOSAIC_SCALE_ARCSEC / 60) ** 2
    summary["area"] = {
        "old_masked_arcmin2": sum(a["old_masked_px_owned"] for a in areas) * px2,
        "newly_usable_arcmin2": sum(a["new_px_owned"] for a in areas) * px2,
        "still_masked_arcmin2": sum(a["trust_masked_px_owned"] for a in areas) * px2,
        "left_out_on_distant_spikes_arcmin2": sum(a.get("new_px_on_distant_spike_owned", 0) for a in areas) * px2,
        "blank_arcmin2": sum(a["blank_px_owned"] for a in areas) * px2,
        "note": "union areas: each sky position is counted once, in the covering mosaic with the nearest "
                "centre (ownership_mask, 10 px grid); detection densities use the same owned detections",
        "summed_over_mosaics": {"old_masked_arcmin2": sum(a["old_masked_px"] for a in areas) * px2,
                                "newly_usable_arcmin2": sum(a["new_px"] for a in areas) * px2,
                                "still_masked_arcmin2": sum(a["trust_masked_px"] for a in areas) * px2,
                                "blank_arcmin2": sum(a["blank_px"] for a in areas) * px2,
                                "note": "overlapping skycell margins count once per mosaic"}}
    summary["area"]["usable_fraction_of_old_mask"] = (summary["area"]["newly_usable_arcmin2"]
                                                      / max(summary["area"]["old_masked_arcmin2"], 1e-12))
    summary["products"] = {"cutouts": sum(len(m["products"]) for m in prod["mosaics"]),
                           "bytes": sum(p["bytes"] for m in prod["mosaics"] for p in m["products"])}
    leads = find_leads(work, args.master, args.external, log=log)
    new, blank, cand = leads["new"], leads["blank"], leads["candidates"]
    a_new = summary["area"]["newly_usable_arcmin2"]
    a_blank = summary["area"]["blank_arcmin2"]
    n_new, n_blank = _nrows(new), _nrows(blank)
    nm_new = ~new["in_master"] if n_new else np.zeros(0, bool)
    nm_blank = ~blank["in_master"] if n_blank else np.zeros(0, bool)
    summary["detections"] = {
        "new_zone": n_new, "new_zone_in_master": int((~nm_new).sum()),
        "new_zone_not_in_master": int(nm_new.sum()),
        "new_zone_not_in_master_in_legacy": int((nm_new & new.get("in_legacy", nm_new)).sum()),
        "new_zone_not_in_master_in_gaia": int((nm_new & new.get("in_gaia", nm_new)).sum()),
        "blank": n_blank, "blank_not_in_master": int(nm_blank.sum()),
        "blank_not_in_master_in_legacy": int((nm_blank & blank.get("in_legacy", nm_blank)).sum()),
        "density_new_per_arcmin2": n_new / a_new if a_new else None,
        "density_blank_per_arcmin2": n_blank / a_blank if a_blank else None,
        "density_new_not_in_master_per_arcmin2": int(nm_new.sum()) / a_new if a_new else None,
        "density_blank_not_in_master_per_arcmin2": int(nm_blank.sum()) / a_blank if a_blank else None,
    }
    ctrl = val.get("control_ring", {})
    summary["detections"]["control_ring_not_in_master_per_arcmin2"] = (
        ctrl["non_master_detections_per_px"] / px2 if ctrl else None)
    dts = np.asarray(new["dtheta_spike"], float) if n_new else np.array([])
    off_spike = nm_new & np.isfinite(dts) & (dts >= 2.0)
    summary["detections"]["new_zone_not_in_master_off_spike"] = int(off_spike.sum())
    summary["detections"]["density_new_not_in_master_off_spike_per_arcmin2"] = (
        int(off_spike.sum()) / (a_new * (1 - 12 * 4.0 / 360.0)) if a_new else None)
    dt = np.asarray(new["dtheta_spike"], float)[nm_new] if n_new else np.array([])
    hist, edges = np.histogram(dt[np.isfinite(dt)], bins=np.arange(0, 32, 2.0))
    summary["detections"]["new_not_in_master_dtheta_hist"] = {"edges": edges.tolist(), "counts": hist.tolist()}
    ub = _subset(cand, np.asarray(cand["unmatched_bright"], bool)) if _nrows(cand) else {}
    # external_without_roman analogue: Legacy/Gaia sources inside the new zones.
    from . import firstlook as F
    path = work / "external_in_new_zone.parquet"
    ext = _table_read(path) if path.exists() else {}
    ewr = {}
    n_ext = _nrows(ext)
    if n_ext:
        master = load_master(args.master)
        ra, dec = np.asarray(ext["ra"], float), np.asarray(ext["dec"], float)
        im, _ = _match_sky(ra, dec, master["ra"], master["dec"], 1.5)
        ext["roman_master_within_1p5"] = im >= 0
        c = F.SELECTION["external_without_roman"]
        snr = np.asarray(ext["snr_r"], float) if "snr_r" in ext else np.full(n_ext, np.nan)
        mb = np.asarray(ext["maskbits"], float) if "maskbits" in ext else np.full(n_ext, np.nan)
        mag = np.asarray(ext["mag"], float)
        ls_ok = (ext["catalog"] == "LS-DR10") & (snr > c["ls_min_snr_r"]) & (mb == 0) & (mag < c["ls_r_brighter_than"])
        ga_ok = (ext["catalog"] == "Gaia-DR3") & (mag > c["gaia_g_fainter_than"]) & (mag < c["gaia_g_brighter_than"])
        sel = ((ls_ok | ga_ok) & ~ext["roman_master_within_1p5"]
               & (np.asarray(ext["nearest_residual_detection_px"], float) > 1.5 / MOSAIC_SCALE_ARCSEC)
               & ~F.ngc1316_mask(ra, dec))
        ewr = _subset(ext, sel)
        if _nrows(ewr):
            _, first = np.unique(ewr["id"].astype(str), return_index=True)
            ewr = _subset(ewr, np.sort(first))
    summary["leads"] = {
        "new_zone_candidates_not_in_master": _nrows(cand),
        "unmatched_bright": [_row(ub, i, LEAD_KEYS) for i in range(_nrows(ub))],
        # False: no Legacy catalogue, so an empty unmatched_bright list means "not tested", not "none found".
        "unmatched_bright_testable": (Path(args.external) / "legacy_dr10.parquet").exists(),
        "external_without_roman": [_row(ewr, i, ("catalog", "id", "ra", "dec", "mag", "nearest_residual_detection_px",
                                                 "mosaic")) for i in range(_nrows(ewr))],
        "external_in_new_zone": n_ext,
        "external_in_new_zone_with_roman_master": int(np.sum(ext["roman_master_within_1p5"])) if n_ext else 0,
        "note": "firstlook's external_without_roman also requires >= 20 Roman sources within 20 arcsec; "
                "that coverage test is not applied here (new zones are inside mosaics by construction)",
    }
    if _nrows(cand):
        _write_csv(cand, work / "new_zone_candidates.csv")
    if _nrows(ub):
        _write_csv(ub, work / "leads_unmatched_bright_spikesub.csv")
    if _nrows(ewr):
        _write_csv(ewr, work / "leads_external_without_roman_spikesub.csv")
    (report / "summary.json").write_text(json.dumps(_jsonable(summary), indent=1, default=str))
    # Figures are generated binary products: they stay outside Git, beside the other outputs.
    figures = work / "figures"
    _plot_validation(work, figures)
    # Contact sheets: six of the brightest and six mid-brightness stars.
    # Only stars whose display window lies on the mosaic, so every panel shows data.
    seen, bright, mid = set(), [], []

    def on_mosaic(f, half):
        h = min(half, max(old_mask_radius_arcsec(f["mag"]) / MOSAIC_SCALE_ARCSEC * 1.05, 60))
        return h <= f["x_fit"] <= 5000 - h and h <= f["y_fit"] <= 5000 - h

    for f in sorted((f for f in fits if f.get("fit") and f.get("x_fit") is not None), key=lambda f: f["mag"]):
        if f["star_id"] in seen:
            continue
        if f["mag"] < 11.5 and len(bright) < 6 and on_mosaic(f, 900):
            bright.append(f["star_id"])
            seen.add(f["star_id"])
        elif 12.5 <= f["mag"] < 15.5 and len(mid) < 6 and on_mosaic(f, 300):
            mid.append(f["star_id"])
            seen.add(f["star_id"])
    contact_sheet(work, figures / "contact_bright.png", bright, half_px=900, max_px=300,
                  title="Six bright stars (G < 11.5)")
    contact_sheet(work, figures / "contact_mid.png", mid, half_px=300, max_px=300,
                  title="Six stars with 12.5 < G < 15.5")
    log(f"report written to {report}; figures in {figures}")
    return summary
