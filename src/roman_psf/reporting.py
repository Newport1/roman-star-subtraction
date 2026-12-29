"""Persist scientific arrays and render diagnostics for a single observation."""

from dataclasses import asdict
from pathlib import Path
import json
import math

import numpy as np


def _json_value(value):
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def write_json(path, data):
    Path(path).write_text(json.dumps(_json_value(data), indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")


def write_grid(output, models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    output.mkdir(parents=True, exist_ok=True)
    position_count = len({(model.config.detector_x, model.config.detector_y) for model in models})
    fig, axes = plt.subplots(len(models) // position_count, position_count,
                             figsize=(5 * position_count, 3.8 * len(models) / position_count),
                             squeeze=False, layout="constrained")
    entries = []
    for axis, model in zip(axes.flat, models, strict=True):
        config = model.config
        filename = f"{config.filter_name}-{config.detector}-{config.detector_x}-{config.detector_y}.fits"
        model.write_fits(output / filename)
        peak = float(np.max(model.detector_sampled))
        display = np.ma.masked_less_equal(model.detector_sampled / peak, 0)
        axis.imshow(display, norm=LogNorm(vmin=1e-6, vmax=1), origin="lower",
                    interpolation="nearest", cmap="magma")
        axis.set_title(f"{config.filter_name} · {config.detector} · ({config.detector_x}, {config.detector_y})")
        axis.set_xlabel("Detector x offset (pixels)")
        axis.set_ylabel("Detector y offset (pixels)")
        half = config.fov_pixels // 2
        axis.set_xticks([0, half, 2 * half], [-half, 0, half])
        axis.set_yticks([0, half, 2 * half], [-half, 0, half])
        entries.append({
            "config": asdict(config),
            "file": filename,
            "detector_sampled_sum": float(np.sum(model.detector_sampled)),
            "peak": peak,
        })
    fig.suptitle("SIMULATED · Roman WFI point-spread functions\nLog intensity relative to each model peak")
    fig.savefig(output / "grid.png", dpi=150)
    plt.close(fig)
    write_json(output / "grid.json", {"source_kind": "simulated", "models": entries})


def write_star_products(output, cutout, optics, fit, observation, summary):
    import asdf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.visualization import AsinhStretch, ImageNormalize

    output.mkdir(parents=True, exist_ok=True)
    optics.write_fits(output / "psf.fits")
    tree = {
        "source_kind": observation["source_kind"],
        "observation": _json_value(observation),
        "summary": _json_value(summary),
        "science": cutout.science,
        "error": cutout.error,
        "data_quality": cutout.dq,
        "auxiliary_data_quality": cutout.auxiliary_dq,
        "variance": cutout.variance,
        "valid": cutout.valid,
        "fit_used": fit.used,
        "modeled_stellar_light": fit.source_model,
        "modeled_signal_with_background": fit.model,
        "conditional_model_error": fit.model_error,
        "fit_covariance": fit.covariance,
        "residual": fit.residual,
        "parent_gwcs": cutout.wcs,
        "origin_xy": list(cutout.origin_xy),
    }
    with asdf.AsdfFile(tree) as result:
        result.write_to(output / "comparison.asdf")
    write_json(output / "metrics.json", summary)

    signal = cutout.science[cutout.valid]
    low, high = np.percentile(signal, [5, 99.95])
    scale = max(float(high - low), np.finfo(np.float64).eps)
    norm = ImageNormalize(vmin=low, vmax=low + scale, stretch=AsinhStretch(0.02), clip=True)
    residual = np.divide(fit.residual, cutout.error, where=cutout.valid,
                         out=np.full(cutout.science.shape, np.nan))
    unit = observation["data_unit"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    panels = [
        ("Calibrated cutout", np.where(cutout.valid, cutout.science, np.nan), {"norm": norm}),
        ("Fitted PSF and background", fit.model, {"norm": norm}),
        ("Residual / original ERR", residual, {"cmap": "RdBu_r", "vmin": -6, "vmax": 6}),
        ("Original ERR", np.where(cutout.valid, cutout.error, np.nan), {}),
        ("Conditional model uncertainty", fit.model_error, {}),
        ("Valid pixel mask", cutout.valid, {"cmap": "gray", "vmin": 0, "vmax": 1}),
    ]
    units = [unit, unit, "sigma", unit, unit, ""]
    for index, (axis, (title, pixels, options), label) in enumerate(
        zip(axes.flat, panels, units, strict=True),
    ):
        if pixels is not None and np.isfinite(pixels).any():
            view = axis.imshow(pixels, origin="lower", interpolation="nearest",
                               **({"cmap": "magma"} | options))
            ticks = low + scale * np.array([0, 0.02, 0.10, 0.35, 1]) if index < 2 else None
            fig.colorbar(view, ax=axis, shrink=0.8, label=label, ticks=ticks, format="%.3g")
        else:
            axis.text(0.5, 0.5, "Unavailable", transform=axis.transAxes, ha="center")
        axis.set_title(title)
        axis.set_xlabel("Cutout x (pixels)")
        axis.set_ylabel("Cutout y (pixels)")
    fig.suptitle(f"{observation['source_kind'].upper()} · {observation['filter']} · "
                 f"{observation['detector']} · {summary['id']}")
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)


def write_comparison_report(path, result):
    observation = result["observation"]
    unit = observation["data_unit"]
    lines = [
        "# Roman WFI stellar PSF comparison",
        "",
        f"**Input** · {observation['source_kind'].upper()} · "
        f"Program {observation['program']} · {observation['detector']}/{observation['filter']}",
        f"`{observation['input_file']}`",
        "",
        "Fit residual RMS is measured in units of the original pixel ERR. The core covers "
        "3 detector pixels in radius. The wings cover 8–40 pixels. Spike pixels are the "
        "brightest modeled quartile in each 2-pixel radial ring.",
        "",
        f"| Cutout | ICRS RA (deg) | ICRS Dec (deg) | Flux scale ({unit}) | Core RMS | "
        f"Spike RMS | Interspike RMS | Reduced χ² |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for star in result["stars"]:
        astrometry = star["astrometry"]
        metrics = star["metrics"]
        sigma = star["parameter_std"].get("amplitude")
        uncertainty = f" ± {sigma:.2f}" if sigma is not None and np.isfinite(sigma) else ""
        values = [metrics[key]["weighted_residual_rms"]
                  for key in ("core", "spikes", "interspike_wings")]
        residuals = " | ".join(f"{value:.2f}" if value is not None else "Unavailable" for value in values)
        lines.append(
            f"| [{star['id']}]({star['id']}/comparison.png) | {astrometry['ra_deg']:.7f} | "
            f"{astrometry['dec_deg']:.7f} | {star['flux_amplitude']:.2f}{uncertainty} | "
            f"{residuals} | {metrics['reduced_chi2']:.2f} |"
        )
    lines.extend([
        "",
        "The quoted flux-scale uncertainties are conditional on the PSF, background, "
        "and diagonal measurement error assumptions. The sources are drawn from a single "
        "commissioning exposure. Nearby stars and detector systematics can contribute to the residuals.",
        "",
        "The [comparison manifest](comparison.json) records WCS checks, aperture growth, "
        "and the per-star measurements. The [broadening diagnostic](comparison.json) uses "
        "up to three calibration stars and two held-out stars in this exposure.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
