from types import SimpleNamespace

import numpy as np
import pytest

from roman_psf.ingestion import bad_pixel_bits, check_wcs, detector_coordinates, dq_counts
from roman_psf.ingestion import read_exposure, select_stars


class AsymmetricWCS:
    def __call__(self, x, y):
        return 50.0 - 0.001 * x, -37.0 + 0.002 * y

    def invert(self, ra, dec):
        return (50.0 - ra) / 0.001, (dec + 37.0) / 0.002


def model(science):
    return SimpleNamespace(
        data=science,
        err=np.ones_like(science),
        dq=np.zeros(science.shape, dtype=np.uint32),
        var_poisson=np.ones_like(science),
        var_rnoise=np.full_like(science, 2),
        var_flat=np.full_like(science, 3),
        meta=SimpleNamespace(
            instrument=SimpleNamespace(detector="WFI09", optical_element="F158"),
            filename="fixture_cal.asdf",
            wcs=AsymmetricWCS(),
        ),
    )


def test_mask_cutout_and_wcs_preserve_native_axes():
    data = model(np.arange(63, dtype=float).reshape(7, 9))
    data.dq[2, 5] = 2 | 4
    data.dq[2, 6] = 4
    data.err[3, 4] = 0
    data.data[4, 5] = np.nan
    before = data.data.copy(), data.err.copy(), data.dq.copy()
    exposure = read_exposure(data, bad_bits=bad_pixel_bits(), expected_shape=(7, 9))
    crop = exposure.cutout(5, 3, 3)
    assert crop.origin_xy == (4, 2)
    assert detector_coordinates(5, 3) == (9, 7)
    assert crop.sky_coordinates(1, 0) == (49.995, -36.996)
    assert check_wcs(exposure.wcs, 5, 3)["roundtrip_error_px"] < 1e-9
    assert list(crop.variance) == ["var_poisson", "var_rnoise", "var_flat"]
    assert not crop.valid[0, 1]
    assert crop.valid[0, 2]
    assert not crop.valid[1, 0]
    assert not crop.valid[2, 1]
    assert dq_counts(crop.dq) == {"SATURATED": 1, "JUMP_DET": 2}
    crop.dq[0, 1] = 0
    crop.science.fill(0)
    for value, original in zip((data.data, data.err, data.dq), before, strict=True):
        np.testing.assert_array_equal(value, original)


def test_reject_schema_misalignment_and_out_of_bounds_cutout():
    data = model(np.ones((7, 9)))
    exposure = read_exposure(data, bad_bits=3, expected_shape=(7, 9))
    with pytest.raises(ValueError, match="boundary"):
        exposure.cutout(1, 0, 5)
    data.err = np.ones((9, 7))
    with pytest.raises(ValueError, match="same shape"):
        read_exposure(data, bad_bits=3, expected_shape=(7, 9))
    with pytest.raises(ValueError, match="4088"):
        read_exposure(data, bad_bits=3)


def test_current_prompt_schema_retains_poisson_variance_and_auxiliary_dq():
    data = model(np.ones((7, 9)))
    del data.var_rnoise
    del data.var_flat
    data.dq2 = np.zeros(data.data.shape, dtype=np.uint32)
    data.dq2[2, 5] = 128
    crop = read_exposure(data, bad_bits=3, expected_shape=(7, 9)).cutout(5, 3, 3)
    assert list(crop.variance) == ["var_poisson"]
    assert crop.auxiliary_dq["dq2"][0, 1] == 128
    assert crop.valid[0, 1]


def test_bright_clean_source_is_selected_over_saturation():
    y, x = np.mgrid[:192, :208]
    rng = np.random.default_rng(1060)
    noise = rng.normal(0, 1, x.shape)
    clean = 100 * np.exp(-((x - 59.3) ** 2 + (y - 80.1) ** 2) / 2)
    saturated = 300 * np.exp(-((x - 142.1) ** 2 + (y - 110.2) ** 2) / 2)
    data = model(30 + noise + clean + saturated)
    data.dq[108:113, 140:145] = 2
    exposure = read_exposure(data, bad_bits=bad_pixel_bits(), expected_shape=x.shape)
    stars = select_stars(exposure, 33, count=2, tile_size=64)
    assert len(stars) == 1
    assert stars[0] == pytest.approx((59.3, 80.1), abs=0.2)
