import csv
import json

import numpy as np
import pytest

from roman_psf import archival as A
from roman_psf import tns as T


def _image(tmp_path, *, flux=0.0, zp=None, sigma_pix=2.0, noise=1.0, scale=0.5, seed=1, shape=(101, 101), name="img.fits",
           extra_stars=()):
    from astropy.io import fits
    from astropy.wcs import WCS

    rng = np.random.default_rng(seed)
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [50.5, -37.0]
    w.wcs.crpix = [51, 51]  # FITS 1-based: the lead lands on 0-based pixel (50, 50)
    w.wcs.cdelt = [-scale / 3600, scale / 3600]
    yy, xx = np.mgrid[: shape[0], : shape[1]].astype(float)
    data = 100.0 + rng.normal(scale=noise, size=shape)
    for x, y, f in ((50.0, 50.0, flux), *extra_stars):
        data += f * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma_pix ** 2)) / (2 * np.pi * sigma_pix ** 2)
    header = w.to_header()
    if zp is not None:
        header["MAGZERO"] = zp
    path = tmp_path / name
    fits.PrimaryHDU(data.astype(np.float32), header=header).writeto(path)
    return path


def test_forced_photometry_recovers_a_point_source(tmp_path):
    fwhm = 2.0 * 2.3548 * 0.5
    path = _image(tmp_path, flux=10 ** (-0.4 * (20.0 - 30.0)))  # 20 mag with zp 30
    row = A.measure(A.Epoch("test", "r", 60000.0, path, fwhm_arcsec=fwhm, zp=30.0), 50.5, -37.0)
    assert row["status"] == "ok"
    assert row["mag_ab"] == pytest.approx(20.0, abs=0.05)
    assert row["limit5_ab"] > 24.0


def test_blank_position_gives_only_a_limit(tmp_path):
    fwhm = 2.0 * 2.3548 * 0.5
    path = _image(tmp_path, flux=0.0, noise=2.0)
    row = A.measure(A.Epoch("test", "r", 60000.0, path, fwhm_arcsec=fwhm, zp=30.0), 50.5, -37.0)
    assert row["status"] == "ok" and "mag_ab" not in row
    radius = max(fwhm / 0.5, A.SETTINGS["min_aperture_radius_pix"])
    expected = 30.0 - 2.5 * np.log10(5 * 2.0 * np.sqrt(np.pi * radius ** 2)) + 2.5 * np.log10(A.gaussian_enclosed(fwhm, fwhm))
    assert row["limit5_ab"] == pytest.approx(expected, abs=0.15)


def test_vega_bands_are_converted_to_ab(tmp_path):
    fwhm = 2.0 * 2.3548 * 0.5
    path = _image(tmp_path, flux=10 ** (-0.4 * (16.0 - 25.0)))
    row = A.measure(A.Epoch("VHS", "Ks", 55176.0, path, fwhm_arcsec=fwhm, zp=25.0, system="Vega"), 50.5, -37.0)
    assert row["mag_ab"] == pytest.approx(16.0 + A.VEGA_TO_AB["Ks"], abs=0.05)


def test_star_zero_point_calibrates_unknown_units(tmp_path):
    fwhm = 2.0 * 2.3548 * 0.5
    stars = [(25.0 + 10 * i, 25.0 if i % 2 else 75.0, 10 ** (-0.4 * (18.0 + 0.3 * i - 27.0))) for i in range(6)]
    path = _image(tmp_path, flux=10 ** (-0.4 * (20.0 - 27.0)), extra_stars=stars, noise=0.3)
    from astropy.io import fits
    from astropy.wcs import WCS

    w = WCS(fits.getheader(path))
    ra, dec = w.pixel_to_world_values([s[0] for s in stars], [s[1] for s in stars])
    refs = {"ra": ra, "dec": dec, "type": np.array(["PSF"] * 6), "maskbits": np.zeros(6),
            "mag_r": np.array([18.0 + 0.3 * i for i in range(6)])}
    row = A.measure(A.Epoch("test", "r", None, path, fwhm_arcsec=fwhm, zp=None, calibrate_with="r"), 50.5, -37.0, refs)
    assert row["zp_source"].startswith("Legacy DR10 r stars")
    assert row["mag_ab"] == pytest.approx(20.0, abs=0.05)


def test_resample_puts_east_left_and_north_up():
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [50.5, -37.0]
    w.wcs.crpix = [31, 31]
    w.wcs.cd = [[0, 0.2 / 3600], [0.2 / 3600, 0]]  # rotated 90 degrees and flipped
    data = np.zeros((61, 61))
    x, y = w.world_to_pixel_values(50.5 + 4 / 3600 / np.cos(np.radians(-37.0)), -37.0 + 2 / 3600)  # 4″ east, 2″ north
    data[int(round(float(y))), int(round(float(x)))] = 1.0
    stamp = A.resample(data, lambda r, d: w.world_to_pixel_values(r, d), 50.5, -37.0, size_arcsec=12.0, scale=0.2)
    iy, ix = np.unravel_index(np.argmax(stamp), stamp.shape)
    c = (stamp.shape[0] - 1) / 2
    assert ix - c == pytest.approx(-20, abs=1)  # east to the left
    assert iy - c == pytest.approx(10, abs=1)  # north up (origin lower)


def test_cache_records_provenance_and_refuses_changed_files(tmp_path):
    class Response:
        url = "https://example.invalid/x?a=1"
        status_code = 200
        headers = {"content-type": "application/octet-stream"}
        content = b"abc"

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            yield self.content

        def close(self):
            pass

    class Session:
        headers = {}

        def request(self, *args, **kwargs):
            return Response()

    cache = A.Cache(tmp_path, session=Session(), pause=0)
    path = cache.fetch("a/b.bin", "https://example.invalid/x", params={"a": 1})
    meta = json.loads((tmp_path / "a" / "b.bin.json").read_text())
    assert meta["sha256"] == A.sha256_bytes(b"abc") and meta["bytes"] == 3 and meta["params"] == {"a": 1}
    path.write_bytes(b"abd")
    with pytest.raises(ValueError):
        cache.fetch("a/b.bin", "https://example.invalid/x")


def test_tns_match_and_lead_columns(tmp_path):
    rows = [{"Name": "AT 2026x", "ra_deg": 50.5 + 1.0 / 3600 / np.cos(np.radians(-37.0)), "dec_deg": -37.0,
             "Reporting Group/s": "RAPID", "Discovery Date (UT)": "2026-11-11", "Discovery Mag/Flux": "23.1",
             "Discovery Filter": "F062-Roman"},
            {"Name": "AT 2026y", "ra_deg": 50.6, "dec_deg": -37.0, "Reporting Group/s": "ATLAS",
             "Discovery Date (UT)": "2026-01-01", "Discovery Mag/Flux": "18", "Discovery Filter": "o"}]
    index, sep = T.match(np.array([50.5, 50.5, 50.55]), np.array([-37.0, -37.0 + 4 / 3600, -37.0]), rows)
    assert list(index) == [0, 0, -1]
    assert sep[0] == pytest.approx(1.0, abs=0.01) and sep[1] == pytest.approx(np.hypot(1, 4), abs=0.01)
    lead_dir = tmp_path / "leads"
    lead_dir.mkdir()
    with (lead_dir / "leads_test.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(["source_id", "ra", "dec"])
        w.writerow([1, 50.5, -37.0])
        w.writerow([2, 50.55, -37.0])
    summary = T.annotate_lead_csvs(lead_dir, rows)
    assert summary["leads_test.csv"]["tns_within_2arcsec"] == 1
    with (lead_dir / "leads_test.csv").open(encoding="utf-8") as stream:
        out = list(csv.DictReader(stream))
    assert out[0]["tns_name"] == "AT 2026x" and out[0]["tns_reporter"] == "RAPID" and out[1]["tns_name"] == ""
    T.annotate_lead_csvs(lead_dir, rows)  # idempotent: no duplicated columns
    with (lead_dir / "leads_test.csv").open(encoding="utf-8") as stream:
        assert list(csv.DictReader(stream))[0].keys() == out[0].keys()


def test_survey_cutout_keeps_pixels_planes_wcs_and_provenance(tmp_path):
    from astropy.io import fits
    from astropy.wcs import WCS

    path = _image(tmp_path, flux=500.0)
    with fits.open(path) as hdul:  # add a weight plane of the same shape, as a survey product would have
        weight = np.full(hdul[0].data.shape, 2.0, dtype=np.float32)
        fits.HDUList([hdul[0].copy(), fits.ImageHDU(weight, header=hdul[0].header.copy(), name="WEIGHT")]).writeto(
            tmp_path / "with_weight.fits")
    source = tmp_path / "with_weight.fits"
    (tmp_path / "with_weight.fits.json").write_text(json.dumps({"sha256": "a" * 64, "url": "https://example.org/x"}))
    epoch = A.Epoch("DECam", "r", 57000.0, source, hdu=0)
    out = tmp_path / "cut.fits"
    prov = A.survey_cutout(epoch, 50.5, -37.0, out, size_arcsec=10.0, cache_root=tmp_path)
    assert prov["source_sha256"] == "a" * 64 and prov["source_file"] == "with_weight.fits"
    assert prov["planes"] == ["SCI", "WEIGHT"]
    b = prov["pixel_bounds"]
    with fits.open(out) as cut, fits.open(source) as original:
        assert cut[0].header["SRCSHA"] == "a" * 64
        np.testing.assert_array_equal(cut["SCI"].data, original[0].data[b["y0"]:b["y1"], b["x0"]:b["x1"]])
        np.testing.assert_array_equal(cut["WEIGHT"].data, 2.0)
        x, y = WCS(cut["SCI"].header).celestial.world_to_pixel_values(50.5, -37.0)
        assert (float(x) + b["x0"], float(y) + b["y0"]) == pytest.approx((50.0, 50.0), abs=1e-6)
    assert A.survey_cutout(epoch, 52.0, -37.0, tmp_path / "off.fits") is None


def test_roman_stamps_write_asdf_products_with_every_plane(tmp_path, monkeypatch):
    import asdf

    from roman_psf import firstlook as F
    from tests.test_firstlook import _synthetic_mosaic

    mosaic = tmp_path / "mosaic_f158_coadd.asdf"
    original = _synthetic_mosaic(mosaic, shape=(60, 60))
    monkeypatch.setattr(F, "mosaic_footprints", lambda raw, band: [mosaic] if band == "f158" else [])
    monkeypatch.setattr(F, "_best_mosaic", lambda found, ra, dec: found[0] if found else None)
    sky = original["meta"]["wcs"].pixel_to_world(30, 30)
    stamps = A.roman_stamps(tmp_path, float(sky.ra.deg), float(sky.dec.deg), tmp_path / "cutouts",
                            bands=("F158",), size_arcsec=1.1)
    data, to_pixel, name, prov = stamps["F158"]
    assert name == mosaic.name and len(prov["source_mosaic_sha256"]) == 64
    with asdf.open(tmp_path / "cutouts" / "roman_F158.asdf") as product:
        assert {"data", "err", "weight", "context"} <= set(product["planes_present"])
        np.testing.assert_array_equal(np.asarray(product["data"]), data)
    x, y = to_pixel(float(sky.ra.deg), float(sky.dec.deg))
    assert (float(x), float(y)) == pytest.approx((30 - prov["pixel_bounds"]["x0"], 30 - prov["pixel_bounds"]["y0"]), abs=1e-6)
