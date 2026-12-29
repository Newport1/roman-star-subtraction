import numpy as np
import pytest

from roman_psf import firstlook as F


def test_nanomaggie_depth_to_mag():
    # 5 sigma = 1 nanomaggie (22.5 AB) when sigma = 0.2 nanomaggie, i.e. ivar = 25.
    out = F.nanomaggie_depth_to_mag([25.0, 0.0])
    assert abs(out[0] - 22.5) < 1e-9
    assert np.isnan(out[1])


def test_bright_star_mask_radius_grows_with_brightness():
    star_ra, star_dec = [50.5], [-37.0]
    offset = 20.0 / 3600  # 20 arcsec north
    ra, dec = np.array([50.5]), np.array([-37.0 + offset])
    assert not F.bright_star_mask(ra, dec, star_ra, star_dec, [16.0])[0]  # 6 arcsec radius
    assert F.bright_star_mask(ra, dec, star_ra, star_dec, [12.0])[0]  # 6 * 2.5**2 = 37.5 arcsec
    assert not F.bright_star_mask(ra, dec, [], [], [])[0]


def test_ngc1316_mask():
    ra = np.array([F.NGC1316[0], F.NGC1316[0]])
    dec = np.array([F.NGC1316[1], F.NGC1316[1] + 0.2])  # 12 arcmin away
    assert F.ngc1316_mask(ra, dec).tolist() == [True, False]


def test_five_sigma_limit_and_good_band():
    mag = np.array([25.0, 27.0, 27.2, 28.0])
    snr = np.array([50.0, 5.1, 4.9, 2.0])
    assert abs(F.five_sigma_limit(mag, snr) - 27.1) < 1e-9
    assert np.isnan(F.five_sigma_limit(mag, np.zeros(4)))
    m = {"detected_F158": np.array([True, True, True, False]),
         "F158_psf_flags": np.array([0, 4, 0, 0]),
         "F158_warning_flags": np.array([0, 0, 0, 0]),
         "F158_edge_px": np.array([100.0, 100.0, 10.0, 100.0])}
    assert F.good_band(m, "F158").tolist() == [True, False, False, False]


def test_no_neighbour_and_count():
    ref_ra, ref_dec = np.array([50.0, 50.0]), np.array([-37.0, -37.0 + 1 / 3600])
    ra, dec = np.array([50.0, 50.0]), np.array([-37.0, -36.9])
    assert F._no_neighbour(ra, dec, ref_ra, ref_dec, 1.5).tolist() == [False, True]
    assert F.neighbour_count(ra, dec, ref_ra, ref_dec, 1.5).tolist() == [2, 0]


def _synthetic_mosaic(path, shape=(40, 50)):
    import asdf
    from astropy import coordinates as coord
    from astropy import units as u
    from astropy.modeling import models
    from gwcs import coordinate_frames as cf
    from gwcs import wcs as gw

    rng = np.random.default_rng(3)
    transform = ((models.Shift(-25) & models.Shift(-20)) | (models.Scale(0.055 / 3600) & models.Scale(0.055 / 3600))
                 | models.Pix2Sky_TAN() | models.RotateNative2Celestial(50.5, -37.0, 180))
    detector = cf.Frame2D(name="detector", axes_order=(0, 1), unit=(u.pix, u.pix))
    sky = cf.CelestialFrame(reference_frame=coord.ICRS(), name="icrs", unit=(u.deg, u.deg))
    wcs = gw.WCS([(detector, transform), (sky, None)])
    roman = {"data": rng.normal(size=shape).astype(np.float32),
             "err": rng.random(shape).astype(np.float32),
             "weight": rng.random(shape).astype(np.float32),
             "context": rng.integers(0, 7, size=(1, *shape)).astype(np.uint32),
             "meta": {"wcs": wcs}}
    asdf.AsdfFile({"roman": roman}).write_to(path)
    return roman


def test_cutout_product_keeps_pixels_and_wcs(tmp_path):
    import asdf
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    source = tmp_path / "mosaic_coadd.asdf"
    original = _synthetic_mosaic(source)
    target = original["meta"]["wcs"].pixel_to_world(31.3, 17.8)
    ra, dec = float(target.ra.deg), float(target.dec.deg)
    out = tmp_path / "cut.asdf"
    with asdf.open(source, lazy_load=True, memmap=True) as af:
        cut, prov = F.cutout_product(af["roman"], source.name, "f" * 64, ra, dec, out, size=10,
                                     target={"panel": "test #1"}, digest_source="receipt")
    assert cut is not None
    b = prov["pixel_bounds"]
    assert (b["x0"], b["x1"], b["y0"], b["y1"]) == (26, 36, 13, 23)
    with asdf.open(out) as product:
        assert product["planes_present"] == ["data", "err", "weight", "context"]
        assert "var_poisson" in product["planes_missing"]
        for name in ("data", "err", "weight"):
            saved = np.asarray(product[name])
            expected = original[name][b["y0"]:b["y1"], b["x0"]:b["x1"]]
            assert saved.dtype == expected.dtype
            assert saved.tobytes() == expected.tobytes()
        assert np.asarray(product["context"]).tobytes() == original["context"][:, 13:23, 26:36].tobytes()
        x, y = product["wcs"].world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg))
        assert float(x) == pytest.approx(31.3 - 26, abs=1e-6)
        assert float(y) == pytest.approx(17.8 - 13, abs=1e-6)
        back = product["wcs"].pixel_to_world(float(x), float(y))
        assert back.separation(target).arcsec < 1e-6
        assert product["provenance"]["source_mosaic_sha256"] == "f" * 64
        assert product["target"]["panel"] == "test #1"
        assert product["png_stretch"]["hi"] >= product["png_stretch"]["lo"]
    # The source mosaic is opened read-only and unchanged.
    with asdf.open(source) as again:
        assert np.asarray(again["roman"]["data"]).tobytes() == original["data"].tobytes()

def test_bright_star_mask_uses_gaia_stars_that_roman_did_not_match(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from roman_psf.external import ROMAN_EPOCH_JYEAR

    # A G = 10 star with no Roman counterpart, and a faint one that must not mask anything.
    pq.write_table(pa.table({
        "ra": [50.5, 50.7], "dec": [-37.0, -37.0], "pmra": [0.0, 0.0], "pmdec": [3600.0, 0.0],
        "ref_epoch": [ROMAN_EPOCH_JYEAR - 1.0] * 2, "phot_g_mean_mag": [10.0, 19.0],
    }), tmp_path / "gaia_dr3.parquet")
    m = {"ra": np.array([50.5, 50.7]), "dec": np.array([-37.0 + 4.6 / 3600, -37.0 + 3 / 3600]),
         "detected_F158": np.array([True, True]), "F158_kron_abmag": np.array([22.0, 22.0]),
         "F158_is_extended": np.array([False, False]),
         "gaia_phot_g_mean_mag": np.array([np.nan, np.nan])}

    ra, dec, mag = F._context(m, tmp_path)
    assert mag.tolist() == [10.0]
    assert abs(dec[0] - (-37.0 + 1 / 1000)) < 1e-9  # moved 3.6 arcsec north in one year
    assert F.bright_star_mask(m["ra"], m["dec"], ra, dec, mag).tolist() == [True, False]
    assert len(F._context(m)[0]) == 0  # without the cache the unmatched star is invisible


def test_report_inputs_are_listed_with_digests(tmp_path):
    from roman_psf.catalogs import file_sha256

    catalog, external = tmp_path / "catalog", tmp_path / "external"
    catalog.mkdir(); external.mkdir()
    (catalog / "master_l3_xmatch.parquet").write_bytes(b"master")
    (external / "gaia_dr3.parquet").write_bytes(b"gaia")
    (external / "gaia_dr3.json").write_text("{}", encoding="utf-8")
    inputs = F._input_digests(catalog, external)
    assert [e["filename"] for e in inputs] == ["master_l3_xmatch.parquet", "gaia_dr3.parquet"]
    assert inputs[1]["sha256"] == file_sha256(external / "gaia_dr3.parquet")


def test_variability_fit_ignores_non_finite_magnitudes_and_needs_enough_sources():
    rng = np.random.default_rng(5)
    colour = rng.uniform(0.0, 2.0, 200)
    delta = 0.3 * colour + rng.normal(0.0, 0.02, 200)
    delta[7] += 2.0  # one source that really changed
    delta[11] = np.nan  # a missing aperture magnitude must not poison the fit
    selected = np.ones(200, dtype=bool)

    big, resid, spread = F.variability_outliers(delta, colour, selected)
    assert big.tolist() == [7]
    assert np.isfinite(spread) and abs(resid[7] - 2.0) < 0.1

    few, _, spread = F.variability_outliers(delta[:5], colour[:5], selected[:5])
    assert few.tolist() == [] and np.isnan(spread)


def test_no_leads_skips_the_contact_sheet(tmp_path):
    (tmp_path / "sheet.png").write_bytes(b"stale sheet from an earlier run")
    assert F.stamps([], tmp_path, tmp_path / "sheet.png") == (None, [])
    assert not (tmp_path / "sheet.png").exists()


def test_selection_table_is_recorded_and_drives_the_cuts(monkeypatch):
    import json

    recorded = json.loads(json.dumps(F.SELECTION))
    assert recorded["motion_or_variability"]["min_residual_sigma"] == 6.0
    assert set(F.software_versions()) >= {"python", "numpy", "astropy"}

    ra, dec = np.array([50.5]), np.array([-37.0 + 20.0 / 3600])
    assert not F.bright_star_mask(ra, dec, [50.5], [-37.0], [16.0])[0]
    monkeypatch.setitem(F.SELECTION["bright_star_mask"], "base_arcsec", 30.0)
    assert F.bright_star_mask(ra, dec, [50.5], [-37.0], [16.0])[0]


def _synthetic_master(n=200, seed=5):
    rng = np.random.default_rng(seed)
    m = {"source_id": np.arange(1, n + 1), "ra": 50.2 + rng.random(n) * 0.05,
         "dec": -37.6 + rng.random(n) * 0.05, "n_bands": np.full(n, 4)}
    for band in F.BANDS_BY_WAVELENGTH:
        m[f"detected_{band}"] = np.ones(n, dtype=bool)
        m[f"{band}_psf_flags"] = np.zeros(n, dtype=int)
        m[f"{band}_warning_flags"] = np.zeros(n, dtype=int)
        m[f"{band}_edge_px"] = np.full(n, 500.0)
        m[f"{band}_snr_kron"] = rng.uniform(3, 200, n)
        m[f"{band}_kron_abmag"] = rng.uniform(20, 28, n)
        m[f"{band}_aper04_mag"] = m[f"{band}_kron_abmag"] + 0.1
        m[f"{band}_is_extended"] = rng.random(n) < 0.5
        m[f"{band}_fwhm"] = rng.uniform(0.1, 0.4, n)
        m[f"{band}_tile"] = np.array(["t"] * n)
    for colour in ("F062_F146", "F146_F158", "F158_F213"):
        m[colour] = rng.normal(0, 0.2, n)
        m[f"{colour}_err"] = np.full(n, 0.05)
    return m


def test_leads_without_legacy_cache_reports_unavailable(tmp_path):
    m = _synthetic_master()
    external = tmp_path / "external"
    external.mkdir()  # no cached catalogues at all, Legacy included
    unavailable = {}
    results = F.leads(m, external, tmp_path / "leads", star_catalog=(np.array([]), np.array([]), np.array([])),
                      unavailable=unavailable)
    assert set(results) == {"unmatched_bright", "extreme_colours", "external_without_roman",
                            "motion_or_variability", "single_band_bright"}
    assert len(results["unmatched_bright"][0]) == 0
    assert "unmatched_bright" in unavailable and "legacy_dr10" in unavailable["unmatched_bright"]
    assert any("Legacy brightness" in key for key in unavailable)
    for name in results:
        assert (tmp_path / "leads" / f"leads_{name}.csv").exists()