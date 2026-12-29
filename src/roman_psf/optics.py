"""Roman WFI detector-frame PSFs and uncertainty-weighted stellar comparisons."""

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
import os

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

CORE_RADIUS = 3.0
WING_INNER_RADIUS = 8.0
WING_OUTER_RADIUS = 40.0
CORE_GROWTH_RADII = (2, 3)
GROWTH_RADII = (*CORE_GROWTH_RADII, 4, 8, 16, 32)


@dataclass(frozen=True)
class PSFConfig:
    """Field coordinates use the full, zero-based 4096-pixel detector."""

    filter_name: str
    detector: str
    detector_x: int
    detector_y: int
    fov_pixels: int = 129
    oversample: int = 4
    nlambda: int | None = None
    jitter_sigma: float = 0.006
    temperature_k: float = 5700.0

    def __post_init__(self):
        if not (
            self.filter_name.startswith("F")
            and self.filter_name[1:].isdigit()
            and self.detector in tuple(f"WFI{i:02}" for i in range(1, 19))
        ):
            raise ValueError("Expected a WFI imaging filter and detector WFI01..WFI18")
        if any(not isinstance(p, (int, np.integer)) or not 4 <= p <= 4091
               for p in (self.detector_x, self.detector_y)):
            raise ValueError("PSF location must be integer coordinates in the detector science region")
        if not isinstance(self.fov_pixels, int) or self.fov_pixels < 9 or self.fov_pixels % 2 != 1:
            raise ValueError("fov_pixels must be an odd integer of at least 9")
        if not isinstance(self.oversample, int) or self.oversample < 2:
            raise ValueError("oversample must be an integer of at least 2")
        if self.nlambda is not None and (not isinstance(self.nlambda, int) or self.nlambda < 2):
            raise ValueError("nlambda must allow a broadband PSF or be left unset")
        if not np.isfinite(self.jitter_sigma) or self.jitter_sigma < 0:
            raise ValueError("jitter_sigma must be finite and nonnegative (arcsec per axis)")
        if not np.isfinite(self.temperature_k) or self.temperature_k <= 0:
            raise ValueError("temperature_k must be finite and positive")


@dataclass(frozen=True)
class PSFModel:
    """Sampled optical outputs plus a pixel-integrated ePSF in detector coordinates."""

    config: PSFConfig
    oversampled: np.ndarray
    detector_sampled: np.ndarray
    epsf: np.ndarray
    provenance: dict = field(default_factory=dict)

    @cached_property
    def _spline(self):
        height, width = self.epsf.shape
        y = (np.arange(height) - (height - 1) / 2) / self.config.oversample
        x = (np.arange(width) - (width - 1) / 2) / self.config.oversample
        return RectBivariateSpline(y, x, self.epsf)

    def _sample(self, dx, dy, *, derivatives=False):
        dx, dy = np.broadcast_arrays(dx, dy)
        valid = self._inside_stamp(dx, dy)
        values = np.zeros(dx.shape, dtype=float)
        values[valid] = np.maximum(self._spline.ev(dy[valid], dx[valid]), 0.0)
        if not derivatives:
            return values
        positive = valid & (values > 0)
        dcenter_x = np.zeros_like(values)
        dcenter_y = np.zeros_like(values)
        dcenter_x[positive] = -self._spline.ev(dy[positive], dx[positive], dy=1)
        dcenter_y[positive] = -self._spline.ev(dy[positive], dx[positive], dx=1)
        return values, dcenter_x, dcenter_y

    def _inside_stamp(self, dx, dy):
        height, width = self.epsf.shape
        extent_x = (width - 1) / (2 * self.config.oversample)
        extent_y = (height - 1) / (2 * self.config.oversample)
        return (np.abs(dx) <= extent_x) & (np.abs(dy) <= extent_y)

    def evaluate(self, shape, x, y):
        """Evaluate unit incident flux at a zero-based, possibly fractional centroid."""
        rows, columns = np.ogrid[:shape[0], :shape[1]]
        return self._sample(columns - x, rows - y)

    def write_fits(self, path):
        """Write modeled and detector-integrated arrays. Preserve an existing output."""
        from astropy.io import fits

        header = fits.Header()
        header["INSTRUME"] = "WFI"
        header["FILTER"] = self.config.filter_name
        header["DETECTOR"] = self.config.detector
        header["DETXPIXL"] = self.config.detector_x
        header["DETYPIXL"] = self.config.detector_y
        header["DETFRAME"] = ("SCI", "Zero-based, with reference border")
        header["JITRSIGM"] = (self.config.jitter_sigma, "Nominal jitter sigma in arcsec per axis")
        header["BBSRCTMP"] = (self.config.temperature_k, "Assumed blackbody source temperature in K")
        for key, keyword in (
            ("stpsf_version", "STPSFVER"),
            ("reference_version", "OPTREF"),
            ("pixel_scale_arcsec", "DETPIXS"),
            ("extra_sigma_px", "EXTRASIG"),
            ("detector_l1_difference", "NATDIFF"),
            ("wavelength_samples", "NWAVES"),
        ):
            if self.provenance.get(key) is not None:
                header[keyword] = self.provenance[key]
        primary = fits.PrimaryHDU(header=header)
        primary.header.add_history("POPPY normalize=first, finite stamp is not renormalized.")
        primary.header.add_history("EPSF encodes the response integrated over one detector pixel.")
        for key in ("wavelength_microns", "photon_weights"):
            if key in self.provenance:
                primary.header.add_history(f"{key} = {self.provenance[key]}")
        extensions = []
        for name, data, sampling in (
            ("OVERDIST", self.oversampled, self.config.oversample),
            ("DET_DIST", self.detector_sampled, 1),
            ("EPSF", self.epsf, self.config.oversample),
        ):
            image = fits.ImageHDU(data, name=name)
            image.header["OVERSAMP"] = sampling
            image.header["ORIGINX"] = (data.shape[1] - 1) / 2
            image.header["ORIGINY"] = (data.shape[0] - 1) / 2
            extensions.append(image)
        with fits.HDUList([primary, *extensions]) as output:
            output.writeto(path, checksum=True)


def generate_psf(config: PSFConfig, *, reference_path=None) -> PSFModel:
    """Generate a broadband WFI model from local, versioned STPSF reference data."""
    import stpsf
    import synphot
    from astropy import units
    from photutils.psf import make_epsf_from_psf
    from synphot.models import BlackBodyNorm1D

    ref_path = Path(
        reference_path or os.environ.get("STPSF_PATH") or Path.home() / "data" / "stpsf-data"
    ).resolve()
    if not (ref_path / "version.txt").is_file():
        raise FileNotFoundError(f"Install STPSF reference data and set STPSF_PATH. Checked {ref_path}.")

    with stpsf.conf.set_temp("STPSF_PATH", str(ref_path)):
        _, reference_version = stpsf.utils.get_stpsf_data_path(
            data_version_min=stpsf.DATA_VERSION_MIN, return_version=True
        )
        wfi = stpsf.roman.WFI()
        wfi.detector = config.detector
        wfi.filter = config.filter_name
        wfi.detector_position = (config.detector_x, config.detector_y)
        wfi.options["output_mode"] = "both"
        wfi.options["parity"] = "odd"
        wfi.options["add_ipc"] = True
        wfi.options["jitter"] = "gaussian" if config.jitter_sigma > 0 else None
        wfi.options["jitter_sigma"] = config.jitter_sigma
        spectrum = synphot.SourceSpectrum(BlackBodyNorm1D, temperature=config.temperature_k * units.K)
        with wfi.calc_psf(
            fov_pixels=config.fov_pixels, oversample=config.oversample,
            nlambda=config.nlambda, source=spectrum, normalize="first",
        ) as psf:
            oversampled = np.array(psf["OVERDIST"].data, dtype=float)
            detector_sampled = np.array(psf["DET_DIST"].data, dtype=float)
            header = psf["OVERDIST"].header
            count = int(header["NWAVES"])
            provenance = {
                "stpsf_version": stpsf.__version__,
                "reference_version": reference_version,
                "normalization": "POPPY first optical plane",
                "spectrum": "blackbody",
                "temperature_k": config.temperature_k,
                "pixel_scale_arcsec": float(wfi.pixelscale),
                "wavelength_samples": count,
                "wavelength_microns": [float(header[f"WAVE{i}"]) * 1e6 for i in range(count)],
                "photon_weights": [float(header[f"WGHT{i}"]) for i in range(count)],
                "oversampled_capture": float(oversampled.sum()),
                "detector_capture": float(detector_sampled.sum()),
            }

    if detector_sampled.shape != (config.fov_pixels, config.fov_pixels):
        raise ValueError(f"Unexpected STPSF detector stamp shape: {detector_sampled.shape}")
    if oversampled.shape != tuple(length * config.oversample for length in detector_sampled.shape):
        raise ValueError(f"Unexpected STPSF oversampled stamp shape: {oversampled.shape}")
    for image in (oversampled, detector_sampled):
        if not np.all(np.isfinite(image)) or image.sum() <= 0:
            raise ValueError("STPSF produced a nonfinite or empty stamp")

    # STPSF stores integrated flux per finely sampled cell. ImagePSF expects
    # the integral over a full detector pixel at every ePSF coordinate.
    epsf = make_epsf_from_psf(
        oversampled * config.oversample**2,
        oversampling=config.oversample,
        midpoints=config.oversample % 2 == 0,
    )
    if not np.all(np.isfinite(epsf)) or epsf.sum() <= 0:
        raise ValueError("Resampling produced a nonfinite or empty ePSF")
    model = PSFModel(config, oversampled, detector_sampled, epsf, provenance)
    center_y, center_x = (np.array(detector_sampled.shape) - 1) / 2
    native = model.evaluate(detector_sampled.shape, center_x, center_y)
    provenance["detector_l1_difference"] = float(
        np.sum(np.abs(native - detector_sampled)) / detector_sampled.sum()
    )
    return model


def generate_grid(configs, *, reference_path=None):
    """Generate the supplied filter and detector field samples in input order."""
    return [generate_psf(config, reference_path=reference_path) for config in configs]


@dataclass(frozen=True)
class StarFit:
    """Source and local constant background, conditional on a fixed PSF shape."""

    x: float
    y: float
    amplitude: float
    background: float
    model: np.ndarray
    source_model: np.ndarray
    model_error: np.ndarray
    residual: np.ndarray
    used: np.ndarray
    metrics: dict
    parameter_std: dict
    covariance: np.ndarray | None


def fit_star(science, error, valid, model: PSFModel, *, x, y, fit_radius=None) -> StarFit:
    """Fit one star and constant background with fixed per-pixel standard deviations."""
    science = np.asarray(science, dtype=float)
    error = np.asarray(error, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if science.ndim != 2 or science.shape != error.shape or science.shape != valid.shape:
        raise ValueError("Science, error, and valid must be same-shaped 2D arrays")
    if min(science.shape) < 2:
        raise ValueError("Science array must have at least two pixels on each axis")
    if not (0 <= x < science.shape[1] and 0 <= y < science.shape[0]):
        raise ValueError("Initial centroid is outside the science image")
    centroid_tolerance = 2
    radius_limit = (min(model.detector_sampled.shape) - 1) / 2 - centroid_tolerance
    fit_radius = min(WING_OUTER_RADIUS, radius_limit) if fit_radius is None else fit_radius
    if not np.isfinite(fit_radius) or not CORE_RADIUS < fit_radius <= radius_limit:
        raise ValueError("Fit radius must extend past the core and stay inside PSF support")

    cy, cx = np.indices(science.shape, dtype=float)
    initial_radius = np.hypot(cx - x, cy - y)
    clean = valid & np.isfinite(science) & np.isfinite(error) & (error > 0)
    used = clean & (initial_radius <= fit_radius)
    if np.count_nonzero(used) < 8:
        raise ValueError("Too few usable pixels for a stellar PSF fit")
    yy, xx = cy[used], cx[used]
    sigmas = error[used]
    background_pixels = used & (initial_radius > fit_radius * 2/3)
    background_guess = float(np.median(science[background_pixels if background_pixels.any() else used]))
    template = model._sample(xx - x, yy - y)
    weighted_template = template / sigmas
    weight = np.dot(weighted_template, weighted_template)
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError("Usable pixels have no model support")
    data = science[used]
    amplitude_guess = max(0.0, float(np.dot(weighted_template, (data - background_guess) / sigmas) / weight))

    def residual(parameters):
        amplitude, px, py, background = parameters
        predicted = amplitude * model._sample(xx - px, yy - py) + background
        return (predicted - data) / sigmas

    def jacobian(parameters):
        amplitude, px, py, _ = parameters
        response, dx, dy = model._sample(xx - px, yy - py, derivatives=True)
        return np.column_stack((response, amplitude * dx, amplitude * dy, np.ones_like(response))) / sigmas[:, None]

    optimum = least_squares(
        residual, (amplitude_guess, x, y, background_guess), jac=jacobian, x_scale="jac",
        bounds=(
            (0, max(0, x - centroid_tolerance), max(0, y - centroid_tolerance), -np.inf),
            (np.inf, min(science.shape[1] - 1, x + centroid_tolerance),
             min(science.shape[0] - 1, y + centroid_tolerance), np.inf),
        ),
    )
    if not optimum.success:
        raise ValueError(f"Stellar PSF fit did not converge: {optimum.message}")
    amplitude, px, py, background = map(float, optimum.x)
    offset_x, offset_y = cx - px, cy - py
    response, dx, dy = model._sample(offset_x, offset_y, derivatives=True)
    source_model = amplitude * response
    prediction = source_model + background
    fit_residual = np.where(clean, science - prediction, np.nan)

    covariance = _fit_covariance(optimum)
    model_error = np.full(science.shape, np.nan)
    parameter_std = dict.fromkeys(("amplitude", "x", "y", "background"))
    if covariance is not None:
        prediction_jac = np.stack((response, amplitude * dx, amplitude * dy, np.ones_like(response)), axis=-1)
        variance = np.einsum("...i,ij,...j->...", prediction_jac, covariance, prediction_jac)
        model_error = np.sqrt(np.maximum(variance, 0))
        parameter_std.update(zip(parameter_std, np.sqrt(np.maximum(np.diag(covariance), 0)).tolist()))

    metrics = _measure_fit(
        science, error, clean, source_model, response, fit_residual, offset_x, offset_y,
        background, model._inside_stamp(offset_x, offset_y),
    )
    metrics["fit_pixels"] = int(np.count_nonzero(used))
    metrics["fit_radius_pixels"] = float(fit_radius)
    metrics["reduced_chi2"] = float(2 * optimum.cost / (metrics["fit_pixels"] - 4))
    metrics["covariance_status"] = (
        "conditional on PSF and independent input errors" if covariance is not None
        else "unavailable at a fit bound or with a rank-deficient Jacobian"
    )
    return StarFit(px, py, amplitude, background, prediction, source_model, model_error, fit_residual,
                   used, metrics, parameter_std, covariance)


def _fit_covariance(optimum):
    if np.any(optimum.active_mask):
        return None
    jac = optimum.jac
    _, values, vt = np.linalg.svd(jac, full_matrices=False)
    if values[-1] <= np.finfo(float).eps * max(jac.shape) * values[0]:
        return None
    # Input standard deviations are absolute. Do not scale by reduced chi-square.
    return (vt.T / values**2) @ vt


def _measure_fit(science, error, valid, source, template, residual, dx, dy, background, supported):
    radius = np.hypot(dx, dy)

    def stats(region):
        good = valid & supported & region
        count = int(np.count_nonzero(good))
        pixels = int(np.count_nonzero(region))
        supported_count = int(np.count_nonzero(supported & region))
        sigma_residual = residual[good] / error[good]
        return {
            "pixels": pixels,
            "model_supported_pixels": supported_count,
            "valid_pixels": count,
            "valid_fraction": count / pixels if pixels else None,
            "signed_residual_sum": float(residual[good].sum()) if count else None,
            "weighted_residual_rms": float(np.linalg.norm(sigma_residual) / np.sqrt(count)) if count else None,
        }

    wings = (radius >= WING_INNER_RADIUS) & (radius <= WING_OUTER_RADIUS)
    spikes = _spike_pixels(radius, template, supported)
    return {
        "core": stats(radius <= CORE_RADIUS),
        "wings": stats(wings),
        "spikes": stats(spikes),
        "interspike_wings": stats(wings & ~spikes),
        "matched_aperture_growth": _aperture_growth(science - background, source, radius, valid & supported),
        "growth_reference_radius_pixels": GROWTH_RADII[-1],
    }


def _spike_pixels(radius, template, supported):
    # Rank the model within each ring without assuming uniformly spaced spike angles.
    spikes = np.zeros(radius.shape, dtype=bool)
    for r in np.arange(WING_INNER_RADIUS, WING_OUTER_RADIUS + 1, 2):
        ring = supported & (radius >= r) & (radius < r + 2) & (radius <= WING_OUTER_RADIUS)
        if ring.any():
            spikes[ring] = template[ring] > np.quantile(template[ring], 0.75)
    return spikes


def _aperture_growth(observed, source, radius, valid, radii=GROWTH_RADII):
    # Data and model use identical valid pixels and a common reference aperture.
    aperture = valid & (radius <= GROWTH_RADII[-1])
    observed_total = float(observed[aperture].sum())
    model_total = float(source[aperture].sum())
    growth = {}
    for r in radii:
        pixels = aperture & (radius <= r)
        growth[str(r)] = {
            "observed": float(observed[pixels].sum() / observed_total) if observed_total > 0 else None,
            "modeled": float(source[pixels].sum() / model_total) if model_total > 0 else None,
        }
    return growth


@dataclass(frozen=True)
class CalibrationStar:
    source_id: str
    science: np.ndarray
    error: np.ndarray
    valid: np.ndarray
    model: PSFModel
    x: float
    y: float


def broaden(model: PSFModel, sigma_px: float):
    """Apply a Gaussian of fixed width in detector pixels without renormalizing."""
    if not np.isfinite(sigma_px) or sigma_px < 0:
        raise ValueError("Broadening width must be finite and nonnegative")
    if sigma_px == 0:
        return model
    sampling = model.config.oversample
    sigma_oversampled = sigma_px * sampling
    oversampled = gaussian_filter(model.oversampled, sigma_oversampled, mode="constant")
    height, width = model.detector_sampled.shape
    detector_sampled = oversampled.reshape(height, sampling, width, sampling).sum(axis=(1, 3))
    epsf = gaussian_filter(model.epsf, sigma_oversampled, mode="constant")
    provenance = {
        **model.provenance, "extra_sigma_px": sigma_px,
        "oversampled_capture": float(oversampled.sum()), "detector_capture": float(detector_sampled.sum()),
    }
    corrected = PSFModel(model.config, oversampled, detector_sampled, epsf, provenance)
    native_center = (np.array(detector_sampled.shape) - 1) / 2
    native = corrected.evaluate(detector_sampled.shape, native_center[1], native_center[0])
    provenance["detector_l1_difference"] = float(np.sum(np.abs(native - detector_sampled)) / detector_sampled.sum())
    return corrected


def compare_broadening(calibration, holdout, *, sigma_candidates=(0, 0.10, 0.20, 0.30, 0.45, 0.60)):
    """Assess a calibration-only width using three independent holdout guards."""
    calibration, holdout = tuple(calibration), tuple(holdout)
    stars = calibration + holdout
    if len(calibration) < 3 or len(holdout) < 2:
        return {
            "status": "insufficient stars", "retention_eligible": False,
            "calibration_count": len(calibration), "holdout_count": len(holdout),
        }
    if len({star.source_id for star in stars}) != len(stars):
        raise ValueError("Each calibration or holdout source must have a distinct identity")
    if len({star.model.config.filter_name for star in stars}) != 1:
        raise ValueError("Empirical broadening is assessed within one filter")
    candidates = sorted({0.0, *(float(sigma) for sigma in sigma_candidates)})
    if any(not np.isfinite(sigma) or sigma < 0 for sigma in candidates):
        raise ValueError("Broadening candidates must be finite and nonnegative")

    def fit_group(group, sigma):
        return {
            star.source_id: fit_star(
                star.science, star.error, star.valid, broaden(star.model, sigma), x=star.x, y=star.y
            )
            for star in group
        }

    def summarize(group, fits, nominal):
        rows = {}
        for star in group:
            fit = fits[star.source_id]
            base_fit = nominal[star.source_id]
            if base_fit.metrics["core"]["valid_fraction"] != 1 or base_fit.covariance is None:
                raise ValueError(f"Empirical calibration requires a well-constrained, unmasked core: {star.source_id}")
            yy, xx = np.ogrid[:star.science.shape[0], :star.science.shape[1]]
            dx, dy = xx - base_fit.x, yy - base_fit.y
            radius = np.hypot(dx, dy)
            support = star.model._inside_stamp(dx, dy)
            valid = support & star.valid & np.isfinite(base_fit.residual) & (star.error > 0)
            spike_pixels = valid & _spike_pixels(radius, base_fit.source_model, support)
            if not np.any(spike_pixels):
                raise ValueError(f"Empirical calibration requires usable on-spike pixels: {star.source_id}")
            weighted = fit.residual[spike_pixels] / star.error[spike_pixels]
            annulus = valid & (radius > 24) & (radius <= GROWTH_RADII[-1])
            if not np.any(annulus):
                raise ValueError(f"Empirical calibration requires a usable background annulus: {star.source_id}")
            aperture_background = float(np.median(star.science[annulus]))
            rows[star.source_id] = {
                "spike_weighted_rms": float(np.linalg.norm(weighted) / np.sqrt(weighted.size)),
                "spike_valid_pixels": int(weighted.size),
                "core_aperture_growth": _aperture_growth(
                    star.science - aperture_background, fit.source_model, radius, valid, CORE_GROWTH_RADII
                ),
                "aperture_background": aperture_background,
                "amplitude": fit.amplitude,
                "centroid_xy": [fit.x, fit.y],
                "parameter_std": fit.parameter_std,
            }
        median = float(np.median([row["spike_weighted_rms"] for row in rows.values()]))
        return {"per_source": rows, "median_spike_weighted_rms": median}

    calibration_nominal = fit_group(calibration, 0)
    calibration_scores = {
        sigma: summarize(calibration, fit_group(calibration, sigma) if sigma else calibration_nominal,
                         calibration_nominal)
        for sigma in candidates
    }
    selected = min(candidates, key=lambda sigma: calibration_scores[sigma]["median_spike_weighted_rms"])
    holdout_nominal = fit_group(holdout, 0)
    holdout_broadened = fit_group(holdout, selected) if selected else holdout_nominal
    baseline = summarize(holdout, holdout_nominal, holdout_nominal)
    corrected = summarize(holdout, holdout_broadened, holdout_nominal)
    holdout_improved = corrected["median_spike_weighted_rms"] < baseline["median_spike_weighted_rms"]
    per_source_guard = {}
    for star in holdout:
        source_id = star.source_id
        core_before = baseline["per_source"][source_id]["core_aperture_growth"]
        core_after = corrected["per_source"][source_id]["core_aperture_growth"]
        per_source_guard[source_id] = _holdout_guards(
            holdout_nominal[source_id], holdout_broadened[source_id], core_before, core_after
        )
    core_preserved = all(guard["core_preserved"] for guard in per_source_guard.values())
    parameters_preserved = all(guard["parameters_preserved"] for guard in per_source_guard.values())
    return {
        "status": "evaluated",
        "scope": (
            "One filter. Nominal spike masks and apertures. Shared 24–32 pixel median background for "
            "core aperture growth. Statistical fit errors only."
        ),
        "selected_sigma_px": selected,
        "calibration": {str(sigma): score for sigma, score in calibration_scores.items()},
        "holdout_baseline": baseline,
        "holdout_corrected": corrected,
        "holdout_improved": holdout_improved,
        "held_out_core_preserved": core_preserved,
        "held_out_parameters_preserved": parameters_preserved,
        "retention_eligible": selected > 0 and holdout_improved and core_preserved and parameters_preserved,
        "holdout_guards_by_source": per_source_guard,
    }


def _holdout_guards(before, after, core_before, core_after):
    def errors(growth):
        return {
            radius: abs(values["observed"] - values["modeled"])
            if values["observed"] is not None and values["modeled"] is not None else None
            for radius, values in growth.items()
        }

    errors_before = errors(core_before)
    errors_after = errors(core_after)
    core_preserved = all(
        errors_before[r] is not None and errors_after[r] is not None
        and errors_after[r] <= errors_before[r] + 1e-12
        for r in errors_before
    )
    delta_flux = after.amplitude - before.amplitude
    delta_centroid = np.array([after.x - before.x, after.y - before.y])
    amplitude_sigma = amplitude_change_sigma = centroid_change_sigma = None
    if before.covariance is not None and after.covariance is not None:
        combined = before.covariance + after.covariance
        amplitude_sigma = float(np.sqrt(combined[0, 0]))
        if amplitude_sigma > 0:
            amplitude_change_sigma = abs(delta_flux) / amplitude_sigma
        try:
            weighted = np.linalg.solve(combined[1:3, 1:3], delta_centroid)
            centroid_change_sigma = float(np.sqrt(max(0, delta_centroid @ weighted)))
        except np.linalg.LinAlgError:
            pass
    parameters_preserved = (
        amplitude_change_sigma is not None and amplitude_change_sigma <= 1
        and centroid_change_sigma is not None and centroid_change_sigma <= 1
    )
    return {
        "core_fraction_error_before": errors_before,
        "core_fraction_error_after": errors_after,
        "core_preserved": core_preserved,
        "amplitude_change": delta_flux,
        "amplitude_combined_std": amplitude_sigma,
        "amplitude_change_sigma": amplitude_change_sigma,
        "centroid_delta_pixels": delta_centroid.tolist(),
        "centroid_change_sigma": centroid_change_sigma,
        "parameters_preserved": parameters_preserved,
    }
