import json

import numpy as np
import pytest
from astropy.table import Table

from roman_psf import external as E


def test_gaia_positions_move_with_proper_motion_to_the_roman_epoch():
    gaia = {"ra": np.array([50.0, 50.0]), "dec": np.array([-37.0, -37.0]), "ref_epoch": np.array([2016.0, 2016.0]),
            "pmra": np.array([1000.0, np.nan]), "pmdec": np.array([-500.0, np.nan])}
    ra, dec = E.propagate_gaia(gaia, epoch=2026.0)
    dra, ddec = E.offsets_arcsec(gaia["ra"], gaia["dec"], ra, dec)
    assert dra[0] == pytest.approx(10.0, rel=1e-3)
    assert ddec[0] == pytest.approx(-5.0, rel=1e-6)
    assert (dra[1], ddec[1]) == (0.0, 0.0)


def test_attach_is_one_to_one_and_keeps_the_closest_counterpart():
    arcsec = 1 / 3600
    master = {"ra": np.array([50.0, 50.0, 50.1]), "dec": np.array([-37.0, -37.0 + 3 * arcsec, -37.0])}
    ext = {"id": np.array(["a", "b"]), "mag": np.array([18.0, 19.0])}
    ext_ra, ext_dec = np.array([50.0, 50.0]), np.array([-37.0 + 0.2 * arcsec, -37.0 + 0.6 * arcsec])
    found = E.attach(master, "x", ext, ext_ra, ext_dec, 0.5, ["id", "mag"])
    assert found.tolist() == [True, False, False]
    assert master["x_id"].tolist() == ["a", "", ""]
    assert master["x_sep"][0] == pytest.approx(0.2, rel=1e-3)
    assert np.isnan(master["x_mag"][1])


def test_robust_sigma_ignores_outliers():
    values = np.r_[np.random.default_rng(1).normal(0, 0.02, 2000), [5.0, -7.0]]
    assert E.robust_sigma(values) == pytest.approx(0.02, rel=0.1)


def test_cached_query_records_provenance_and_reuses_the_cache(tmp_path):
    calls = []

    def run():
        calls.append(1)
        return Table({"ra": [50.0, 50.1], "dec": [-37.0, -37.1], "name": ["x", "y"]})

    columns, info = E.cached_query(tmp_path, "demo", "test service", "SELECT 1", run, log=None)
    assert info["rows"] == 2 and info["query"] == "SELECT 1" and info["service"] == "test service"
    assert json.loads((tmp_path / "demo.json").read_text(encoding="utf-8"))["rows"] == 2
    again, _ = E.cached_query(tmp_path, "demo", "test service", "SELECT 1", run, log=None)
    assert calls == [1]
    assert again["name"].tolist() == ["x", "y"]


def test_cone_grid_covers_every_corner_of_the_field():
    radius = 0.2
    centres = np.array(E._cone_grid(radius_deg=radius))
    corners = [(E.FIELD["ra_min"], E.FIELD["dec_min"]), (E.FIELD["ra_max"], E.FIELD["dec_max"]),
               (E.FIELD["ra_min"], E.FIELD["dec_max"]), (E.FIELD["ra_max"], E.FIELD["dec_min"])]
    for ra, dec in corners:
        d = np.hypot((centres[:, 0] - ra) * np.cos(np.radians(dec)), centres[:, 1] - dec)
        assert d.min() <= radius


def test_cached_table_digest_is_recorded_and_a_changed_cache_is_rejected(tmp_path):
    import hashlib

    def run():
        return Table({"ra": [50.0], "dec": [-37.0]})

    _, info = E.cached_query(tmp_path, "demo", "svc", "Q", run, log=None)
    digest = hashlib.sha256((tmp_path / "demo.parquet").read_bytes()).hexdigest()
    assert info["sha256"] == digest and info["filename"] == "demo.parquet"
    assert E.cached_query(tmp_path, "demo", "svc", "Q", run, log=None)[1]["sha256"] == digest

    with (tmp_path / "demo.parquet").open("ab") as stream:
        stream.write(b"\0")
    with pytest.raises(ValueError, match="no longer matches"):
        E.cached_query(tmp_path, "demo", "svc", "Q", run, log=None)


def test_cached_query_backfills_a_missing_digest(tmp_path):
    def run():
        return Table({"ra": np.array([1.0, 2.0])})

    E.cached_query(tmp_path, "old", "svc", "q", run, refresh=False, log=None)
    info_path = tmp_path / "old.json"
    legacy = json.loads(info_path.read_text(encoding="utf-8"))
    legacy.pop("sha256")
    legacy.pop("filename", None)
    info_path.write_text(json.dumps(legacy), encoding="utf-8")

    def fail():
        raise AssertionError("cache should be reused")

    _, info = E.cached_query(tmp_path, "old", "svc", "q", fail, refresh=False, log=None)
    stored = json.loads(info_path.read_text(encoding="utf-8"))
    assert stored["sha256"] == info["sha256"] == E._sha256(tmp_path / "old.parquet")
    assert "sha256_recorded_utc" in stored
    (tmp_path / "old.parquet").write_bytes((tmp_path / "old.parquet").read_bytes() + b"x")
    with pytest.raises(ValueError, match="no longer matches"):
        E.cached_query(tmp_path, "old", "svc", "q", fail, refresh=False, log=None)

def test_astrometric_calibration_falls_back_when_there_are_no_pairs():
    empty = E.astrometric_calibration([], [], [])
    assert empty["pairs"] == 0 and empty["calibrated"] is False
    assert empty["match_radius_arcsec"] == E.GAIA_FALLBACK_RADIUS_ARCSEC

    rng = np.random.default_rng(2)
    dra, ddec = rng.normal(0.01, 0.01, 300), rng.normal(0.0, 0.01, 300)
    fitted = E.astrometric_calibration(dra, ddec, np.hypot(dra, ddec))
    assert fitted["calibrated"] and fitted["pairs"] == 300
    assert 0.2 <= fitted["match_radius_arcsec"] <= 1.0
    assert abs(fitted["median_dra_arcsec"] - 0.01) < 0.005
    json.dumps(fitted), json.dumps(empty)


def test_crossmatch_manifest_software_versions():
    versions = E.software_versions()
    assert versions["numpy"] == np.__version__ and "python" in versions
