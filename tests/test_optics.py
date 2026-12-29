from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtr

from roman_psf.optics import (
    CalibrationStar,
    PSFConfig,
    PSFModel,
    _holdout_guards,
    broaden,
    compare_broadening,
    fit_star,
)


def _gaussian_axis(coordinates, width):
    return ndtr((coordinates + 0.5) / width) - ndtr((coordinates - 0.5) / width)


def _profile(shape, x, y):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return _gaussian_axis(yy - y, 1.32) * _gaussian_axis(xx - x, 0.76)


@pytest.fixture
def psf():
    config = PSFConfig("F158", "WFI03", 1234, 567, fov_pixels=65, oversample=4)
    native_axis = np.arange(-32.0, 33.0)
    sample_axis = np.arange(-32.5, 32.5, 0.25) + 0.125
    epsf_y = _gaussian_axis(sample_axis, 1.32)
    epsf_x = _gaussian_axis(sample_axis, 0.76)
    over_y = ndtr((sample_axis + 0.125) / 1.32) - ndtr((sample_axis - 0.125) / 1.32)
    over_x = ndtr((sample_axis + 0.125) / 0.76) - ndtr((sample_axis - 0.125) / 0.76)
    return PSFModel(
        config=config,
        oversampled=np.outer(over_y, over_x),
        detector_sampled=np.outer(_gaussian_axis(native_axis, 1.32), _gaussian_axis(native_axis, 0.76)),
        epsf=np.outer(epsf_y, epsf_x),
        provenance={"reference_version": "fixture"},
    )


@pytest.mark.parametrize("x,y", [(30.0, 31.0), (30.23, 30.67), (30.49, 30.51)])
def test_detector_psf_keeps_flux_at_fractional_centers(psf, x, y):
    image = psf.evaluate((65, 67), x, y)
    np.testing.assert_allclose(image, _profile(image.shape, x, y), rtol=0, atol=2e-5)
    assert image.sum() == pytest.approx(1.0, abs=5e-6)
    np.testing.assert_allclose(psf.evaluate((65, 65), 32.0, 32.0), psf.detector_sampled, atol=2e-5)


def test_fit_recovers_flux_centroid_and_conditional_covariance(psf):
    shape = (65, 67)
    x, y, flux, background = 31.4, 30.3, 836.0, 17.3
    error = np.full(shape, 2.1)
    observed = flux * _profile(shape, x, y) + background
    valid = np.ones(shape, dtype=bool)
    valid[30, 31] = False
    observed[30, 31] = 1e12
    observed[31, 32] = np.nan
    error[29, 32] = 0
    observed[29, 32] = -1e12
    initial_science = observed.copy()
    initial_error = error.copy()

    result = fit_star(observed, error, valid, psf, x=31, y=30, fit_radius=12)
    np.testing.assert_allclose((result.x, result.y), (x, y), atol=4e-5)
    assert result.amplitude == pytest.approx(flux, rel=2e-4)
    assert result.background == pytest.approx(background, abs=1e-4)
    assert result.source_model.sum() == pytest.approx(flux, rel=2e-4)
    assert not result.used[30, 31]
    assert not result.used[31, 32]
    assert not result.used[29, 32]
    assert np.isnan(result.residual[30, 31])
    np.testing.assert_array_equal(observed, initial_science)
    np.testing.assert_array_equal(error, initial_error)

    # Check against finite differences of the independent analytic profile.
    delta = 1e-5
    jac = np.stack((
        _profile(shape, x, y),
        flux * (_profile(shape, x + delta, y) - _profile(shape, x - delta, y)) / (2 * delta),
        flux * (_profile(shape, x, y + delta) - _profile(shape, x, y - delta)) / (2 * delta),
        np.ones(shape),
    ), axis=-1)
    weighted_jac = jac[result.used] / error[result.used, None]
    expected_covariance = np.linalg.inv(weighted_jac.T @ weighted_jac)
    assert result.covariance is not None
    np.testing.assert_allclose(result.covariance, expected_covariance, rtol=0.03, atol=2e-5)
    expected_error = np.sqrt(jac[30, 31] @ expected_covariance @ jac[30, 31])
    assert result.model_error[30, 31] == pytest.approx(expected_error, rel=0.015)
    assert result.metrics["core"]["valid_fraction"] < 1


def test_fit_rejects_missing_usable_pixels(psf):
    data = np.ones((65, 65))
    with pytest.raises(ValueError, match="Too few usable pixels"):
        fit_star(data, data, np.zeros(data.shape, dtype=bool), psf, x=32, y=32)


def test_broadening_width_selected_before_holdout(psf):
    shape = (65, 65)
    broadened = broaden(psf, 0.45)
    stars = []
    for index in range(5):
        x = 31.3 + index * 0.06
        y = 32.2 - index * 0.06
        stars.append(CalibrationStar(
            str(index), 40 + 1900 * broadened.evaluate(shape, x, y),
            np.ones(shape), np.ones(shape, bool), psf, x, y,
        ))
    assert compare_broadening(stars[:2], stars[3:])["status"] == "insufficient stars"
    with pytest.raises(ValueError, match="distinct identity"):
        compare_broadening(stars[:3], stars[2:4])
    result = compare_broadening(stars[:3], stars[3:], sigma_candidates=(0.15, 0.45, 0.60))
    assert result["selected_sigma_px"] == 0.45
    assert result["holdout_improved"]
    assert result["held_out_core_preserved"]
    assert not result["held_out_parameters_preserved"]
    assert not result["retention_eligible"]
    assert set(result["calibration"]["0.45"]["per_source"]) == {"0", "1", "2"}
    assert set(result["holdout_corrected"]["per_source"]) == {"3", "4"}
    relaxed = [replace(star, error=200 * star.error) for star in stars]
    result = compare_broadening(relaxed[:3], relaxed[3:], sigma_candidates=(0.15, 0.45, 0.60))
    assert result["selected_sigma_px"] == 0.45
    assert result["retention_eligible"]


def test_broadening_core_guard_rejects_degradation_at_one_radius(psf):
    x, y = 32.4, 30.1
    image = 1000 * psf.evaluate((65, 65), x, y) + 4
    fit = fit_star(image, np.ones(image.shape), np.ones(image.shape, bool), psf, x=x, y=y)
    before = {"2": {"observed": 0.70, "modeled": 0.70}, "3": {"observed": 0.86, "modeled": 0.88}}
    after = {"2": {"observed": 0.70, "modeled": 0.71}, "3": {"observed": 0.86, "modeled": 0.86}}
    guard = _holdout_guards(fit, fit, before, after)
    assert not guard["core_preserved"]
    assert guard["parameters_preserved"]
    moved = replace(fit, x=fit.x + 0.1, y=fit.y - 0.1)
    guard = _holdout_guards(fit, moved, before, before)
    assert guard["core_preserved"]
    assert guard["amplitude_change_sigma"] == 0
    assert guard["centroid_change_sigma"] > 1
    assert not guard["parameters_preserved"]


def test_saved_psf_has_detector_coordinates_and_distinct_sampling(psf, tmp_path):
    from astropy.io import fits

    path = tmp_path / "psf.fits"
    psf.write_fits(path)
    with fits.open(path, checksum=True) as stamp:
        assert stamp[0].header["FILTER"] == "F158"
        assert stamp[0].header["DETXPIXL"] == 1234
        assert stamp[0].header["DETYPIXL"] == 567
        assert stamp["OVERDIST"].header["OVERSAMP"] == 4
        assert stamp["DET_DIST"].header["OVERSAMP"] == 1
        np.testing.assert_array_equal(stamp["EPSF"].data, psf.epsf)
