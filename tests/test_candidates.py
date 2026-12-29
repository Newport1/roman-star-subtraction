import numpy as np
import pytest

from roman_psf import candidates as C
from roman_psf import dropouts as D


def _star_image(shape=(200, 200), stars=(), sigma=1.6, noise=0.02, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]].astype(float)
    data = rng.normal(scale=noise, size=shape)
    for x, y, total in stars:
        data += total * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
    return data


def test_matched_aperture_photometry_recovers_total_flux_and_scale():
    # Stars of known catalogue flux calibrate both the aperture correction and the units (x 50 nJy/unit).
    stars = [(60 + 70 * i, 60 + 70 * j, 20.0) for i in range(5) for j in range(5) if (i, j) != (2, 2)]
    target = (200.0, 200.0, 4.0)
    data = _star_image(shape=(400, 400), stars=stars + [target])
    cal = [(x, y, f * 50.0) for x, y, f in stars]
    out = D.measure_band(data, np.full(data.shape, 0.02), 0.055, 200.0, 200.0, cal, seed=1)
    assert out["status"] == "ok" and out["n_stars"] == 24
    assert out["flux_scale_njy"] == pytest.approx(50.0, rel=0.03)
    assert out["flux_njy"] == pytest.approx(200.0, rel=0.05)
    assert out["mag_ab"] == pytest.approx(D.AB_NJY - 2.5 * np.log10(200.0), abs=0.05)
    assert out["fwhm_arcsec"] == pytest.approx(out["star_fwhm_arcsec"], rel=0.1)  # point-like


def test_undetected_band_gives_a_limit_and_colour_limit():
    stars = [(60 + 70 * i, 60 + 70 * j, 20.0) for i in range(5) for j in range(5) if (i, j) != (2, 2)]
    data = _star_image(shape=(400, 400), stars=stars)
    cal = [(x, y, f * 50.0) for x, y, f in stars]
    blank = D.measure_band(data, np.full(data.shape, 0.02), 0.055, 200.0, 200.0, cal, seed=2)
    assert "mag_ab" not in blank and np.isfinite(blank["limit5_ab"])
    detected = {"mag_ab": 25.0, "mag_err": 0.05, "limit5_ab": 27.0}
    value, err, kind = D.colour(blank, detected)
    assert kind == ">" and value == pytest.approx(blank["limit5_ab"] - 25.0)


def _lc_rows(fluxes, detectors, dq=None):
    rows = []
    for k, (f, d) in enumerate(zip(fluxes, detectors)):
        rows.append({"lead": "x", "exposure": f"e{k}", "filter": "F158", "detector": d, "mjd": 61354.7 + k * 0.02,
                     "forced_status": "ok", "psf_flux_njy": f, "psf_flux_err_njy": 5.0, "snr": f / 5.0,
                     "dq_or": (dq[k] if dq else 0), "dq_unusable": (dq[k] & ~3 if dq else 0),
                     "forced_d_east_arcsec": 0.0, "forced_d_north_arcsec": 0.0})
    return rows


def test_detector_offset_is_not_variability():
    fluxes = [500, 505, 498, 502, 700, 705, 698, 702]
    curves, stats = C.light_curves(_lc_rows(fluxes, ["WFI01"] * 4 + ["WFI02"] * 4))
    verdict, why = C.variability_verdict(stats)
    assert verdict == "not variable at pixel level" and "between detectors" in why


def test_variation_within_two_detectors_is_variable_and_dq_rows_are_set_aside():
    fluxes = [500, 800, 500, 800, 500, 800, 500, 800]
    _, stats = C.light_curves(_lc_rows(fluxes, ["WFI01", "WFI01", "WFI01", "WFI01", "WFI02", "WFI02", "WFI02", "WFI02"]))
    assert C.variability_verdict(stats)[0] == "variable (pixel level)"
    # The same jumps only on HOT-flagged exposures: not established once DQ-flagged rows are left out.
    fluxes = [500, 800, 500, 800, 500, 800, 500, 800, 500, 500, 500]
    dq = [0, 2048, 0, 2048, 0, 2048, 0, 2048, 0, 0, 0]
    _, stats = C.light_curves(_lc_rows(fluxes, ["WFI01"] * 11, dq))
    verdict, why = C.variability_verdict(stats)
    assert verdict == "not variable at pixel level" and "DQ-flagged" in why


def test_motion_fit_measures_rate_and_direction():
    rows = _lc_rows([1000.0] * 10, ["WFI01"] * 10)
    for k, r in enumerate(rows):
        hours = k * 0.02 * 24
        r["forced_d_east_arcsec"] = 0.1 * hours   # 0.1"/h to the east
        r["forced_d_north_arcsec"] = 0.0
    m = C.motion(rows)
    assert m["rate_arcsec_per_hour"] == pytest.approx(0.1, rel=0.01)
    assert m["position_angle_deg"] == pytest.approx(90.0, abs=1.0)
    assert m["moving"]
    still = C.motion(_lc_rows([1000.0] * 10, ["WFI01"] * 10))
    assert not still["moving"]


def test_flagged_scatter_does_not_turn_a_detector_offset_into_variability():
    fluxes = [500, 505, 498, 502, 700, 705, 698, 702] + [100, 1200, 50, 1500, 80, 1300, 60, 1400]
    dets = ["WFI01"] * 4 + ["WFI02"] * 4 + ["WFI01", "WFI01", "WFI01", "WFI01", "WFI02", "WFI02", "WFI02", "WFI02"]
    dq = [0] * 8 + [2048] * 8
    _, stats = C.light_curves(_lc_rows(fluxes, dets, dq))
    verdict, why = C.variability_verdict(stats)
    assert verdict == "not variable at pixel level" and "between detectors" in why


def test_centroid_scatter_without_motion_is_rarely_called_moving():
    moving = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        rows = _lc_rows([1000.0] * 12, ["WFI01", "WFI02", "WFI03"] * 4)
        for r in rows:
            r["mjd"] = 61354.7 + rng.uniform(0, 0.3)
            r["forced_d_east_arcsec"] = rng.normal(scale=0.06)
            r["forced_d_north_arcsec"] = rng.normal(scale=0.06)
        moving += C.motion(rows)["moving"]
    assert moving <= 2


def test_lead_flux_is_normalised_by_the_stars_in_the_same_exposure():
    from roman_psf import detcal

    offsets = {"e0": {"median_ratio": 0.6, "median_err": 0.006, "n_stars": 20, "scatter": 0.03},
               "e1": {"median_ratio": 0.3, "median_err": 0.003, "n_stars": 20, "scatter": 0.03}}
    rows = [{"exposure": e, "filter": "F213", "detector": d, "mjd": "61354.7", "forced_status": "ok",
             "psf_flux_njy": f, "psf_flux_err_njy": 10.0} for e, d, f in (("e0", "WFI01", 600.0), ("e1", "WFI02", 300.0))]
    lc = detcal.normalised_light_curve(rows, offsets, {"F213": 1000.0})
    assert [round(p["relative_to_stars"], 3) for p in lc] == [1.0, 1.0]  # a shared halving is calibration
    table = detcal.detector_table(offsets, {"e0": ("F213", "WFI01"), "e1": ("F213", "WFI02")})
    assert table["F213"]["WFI02"]["offset_mag"] - table["F213"]["WFI01"]["offset_mag"] == pytest.approx(0.753, abs=0.01)


def test_single_centroid_groups_do_not_make_a_mover():
    rows = _lc_rows([1000.0] * 13, [f"WFI{k:02d}" for k in range(13)])
    for k, r in enumerate(rows):
        r["forced_d_east_arcsec"] = 0.4 if k % 3 else 0.0
    m = C.motion(rows)
    assert m["status"].startswith("too few repeated centroids") and not m.get("moving")


def test_relative_errors_stay_finite_and_nonnegative_at_zero_or_negative_flux():
    from roman_psf import detcal

    offsets = {f"e{k}": {"median_ratio": 0.5, "median_err": 0.005, "n_stars": 20, "scatter": 0.03} for k in range(3)}
    rows = [{"exposure": f"e{k}", "filter": "F213", "detector": "WFI01", "mjd": "61354.7", "forced_status": "ok",
             "psf_flux_njy": f, "psf_flux_err_njy": 10.0} for k, f in enumerate((-30.0, 0.0, 500.0))]
    lc = detcal.normalised_light_curve(rows, offsets, {"F213": 1000.0})
    errs = [p["relative_err"] for p in lc]
    assert all(np.isfinite(e) and e > 0 for e in errs)
    assert errs[1] == pytest.approx(10.0 / 500.0)  # at zero flux only the flux error remains
    assert errs[2] == pytest.approx(np.hypot(0.02, 1.0 * 0.01))
