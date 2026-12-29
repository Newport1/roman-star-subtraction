"""Run the optical grid and single-exposure validation workflows."""

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import os

from .ingestion import bad_pixel_bits, check_wcs, detector_coordinates, dq_counts
from .ingestion import read_exposure, select_stars, sha256_file, sky_coordinates
from .reporting import write_comparison_report, write_grid, write_json, write_star_products


@contextmanager
def open_l2(path):
    from roman_datamodels import datamodels

    with datamodels.open(path) as data:
        if not isinstance(data, datamodels.ImageModel):
            raise ValueError(f"{path.name} is not a Roman L2 ImageModel")
        yield read_exposure(data, bad_bits=bad_pixel_bits())


def exposure_info(path, exposure):
    height, width = exposure.science.shape
    return exposure.metadata | {
        "input_file": path.name,
        "input_bytes": path.stat().st_size,
        "input_sha256": sha256_file(path),
        "dq_excluded": ["DO_NOT_USE", "SATURATED"],
        "dq_counts": dq_counts(exposure.dq),
        "wcs_checks": [check_wcs(exposure.wcs, width * fx, height * fy)
                       for fx, fy in ((0.5, 0.5), (0.25, 0.7))],
    }


def inspect_l2(path, output):
    with open_l2(path) as exposure:
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, exposure_info(path, exposure))


def _reference_info(reference):
    path = Path(reference or os.environ.get("STPSF_PATH", ""))
    version = path / "version.txt"
    if not version.is_file():
        raise FileNotFoundError("Set STPSF_PATH to the unpacked Roman-capable reference data")
    selected = version.read_text(encoding="utf-8").strip()
    archive = path.with_name(f"stpsf-data-{selected}.tar.gz")  # the archive of the selected release
    return {
        "version": selected,
        "archive_sha256": sha256_file(archive) if archive.is_file() else None,
    }


def run_grid(config, output, reference=None):
    from .optics import PSFConfig, generate_psf

    optical = config["optics"]
    ref = _reference_info(reference)
    models = [
        generate_psf(
            PSFConfig(filter_name, optical["grid_detector"], x, y,
                      fov_pixels=optical["fov_pixels"], oversample=optical["oversample"]),
            reference_path=reference,
        )
        for filter_name in optical["filters"]
        for x, y in optical["grid_positions"]
    ]
    write_grid(output, models)
    write_json(output / "references.json", ref)


def _axis_orientation(wcs, x, y):
    from astropy.coordinates import SkyCoord

    origin = SkyCoord(*sky_coordinates(wcs, x, y), unit="deg", frame="icrs")
    x_sky = SkyCoord(*sky_coordinates(wcs, x + 1, y), unit="deg", frame="icrs")
    y_sky = SkyCoord(*sky_coordinates(wcs, x, y + 1), unit="deg", frame="icrs")
    return {
        "x_position_angle_deg": float(origin.position_angle(x_sky).deg),
        "y_position_angle_deg": float(origin.position_angle(y_sky).deg),
    }


def compare_l2(path, config, output, *, source_kind, centers=None, reference=None):
    from .optics import CalibrationStar, PSFConfig, compare_broadening, fit_star, generate_psf

    optical = config["optics"]
    selection = config["selection"]
    stamp_size = selection["stamp_size"]
    reference_info = _reference_info(reference)
    with open_l2(path) as exposure:
        observation = exposure_info(path, exposure) | {"source_kind": source_kind}
        if source_kind == "commissioning" and observation["program_category"] != "COM":
            raise ValueError("The L2 metadata does not identify this as a Roman commissioning exposure")
        coordinates = centers or select_stars(exposure, stamp_size, selection["max_stars"])
        if not coordinates:
            raise ValueError("No isolated, unsaturated stellar detections passed selection")
        summaries = []
        failures = []
        calibration_stars = []
        for index, (x, y) in enumerate(coordinates, start=1):
            star_id = f"star-{index:02d}"
            try:
                cutout = exposure.cutout(x, y, stamp_size)
                field_x, field_y = detector_coordinates(round(x), round(y))
                model_config = PSFConfig(
                    observation["filter"], observation["detector"], field_x, field_y,
                    fov_pixels=optical["fov_pixels"], oversample=optical["oversample"],
                )
                psf = generate_psf(model_config, reference_path=reference)
                local_x = x - cutout.origin_xy[0]
                local_y = y - cutout.origin_xy[1]
                fit = fit_star(cutout.science, cutout.error, cutout.valid, psf, x=local_x, y=local_y)
                x_fit, y_fit = fit.x + cutout.origin_xy[0], fit.y + cutout.origin_xy[1]
                summary = {
                    "id": star_id,
                    "initial_l2_xy": [x, y],
                    "cutout_origin_xy": list(cutout.origin_xy),
                    "astrometry": check_wcs(exposure.wcs, x_fit, y_fit)
                    | _axis_orientation(exposure.wcs, x_fit, y_fit),
                    "flux_amplitude": fit.amplitude,
                    "background": fit.background,
                    "parameter_std": fit.parameter_std,
                    "covariance_parameter_order": ["amplitude", "x", "y", "background"],
                    "flux_unit": observation["data_unit"],
                    "valid_fraction": float(cutout.valid.mean()),
                    "dq_counts": dq_counts(cutout.dq),
                    "psf_config": asdict(model_config),
                    "metrics": fit.metrics,
                }
            except ValueError as error:
                failures.append({"id": star_id, "initial_l2_xy": [x, y], "reason": str(error)})
                continue
            output.mkdir(parents=True, exist_ok=True)
            write_star_products(output / star_id, cutout, psf, fit, observation, summary)
            summaries.append(summary)
            if fit.metrics["core"]["valid_fraction"] == 1 and fit.covariance is not None:
                calibration_stars.append((*cutout.origin_xy, CalibrationStar(
                    star_id, cutout.science, cutout.error, cutout.valid, psf, local_x, local_y,
                )))
    if not summaries:
        reasons = "; ".join(item["reason"] for item in failures)
        raise ValueError(f"No stellar fits passed: {reasons}")
    disjoint = []
    for x, y, star in calibration_stars:
        if all(max(abs(x - other_x), abs(y - other_y)) >= stamp_size
               for other_x, other_y, _ in disjoint):
            disjoint.append((x, y, star))
    broadening = {"status": "insufficient disjoint, valid stellar cores", "eligible_count": len(disjoint)}
    if len(disjoint) >= 5:
        stars = [star for _, _, star in disjoint[:5]]
        try:
            broadening = compare_broadening(stars[:3], stars[3:])
        except ValueError as error:
            broadening = {"status": "inconclusive", "reason": str(error)}
    summary = {
        "observation": observation,
        "reference_data": reference_info,
        "stars": summaries,
        "rejected_centers": failures,
        "broadening_test": broadening,
    }
    if sha256_file(path) != observation["input_sha256"]:
        raise RuntimeError(f"Input archive file changed during the run: {path}")
    write_json(output / "comparison.json", summary)
    write_comparison_report(output / "report.md", summary)
    return summary
