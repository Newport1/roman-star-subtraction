import numpy as np
import pytest

from roman_psf import newzone as N


def _row(lead="a", band="F158", flux=10.0, err=1.0, **kw):
    return {"lead": lead, "band": band, "status": "ok", "dq_unusable": 0, "dq_or": 0, "flux_njy": flux,
            "flux_err_njy": err, "exposure": "e1", "x": 100.0, "y": 100.0, **kw}


def test_a_source_in_one_exposure_fails_without_it_and_flagged_rows_are_ignored():
    rows = [_row(flux=60.0), _row(flux=0.1), _row(flux=-0.2), _row(flux=900.0, dq_unusable=1)]
    c = N.combine(rows)[("a", "F158")]
    assert c["n"] == 3 and c["snr"] > 30 and abs(c["snr_without_top"]) < 1
    steady = N.combine([_row(flux=20.0)] * 3)[("a", "F158")]
    assert steady["snr_without_top"] == pytest.approx(20 * np.sqrt(2)) and steady["chi2r"] == pytest.approx(0)


def test_spike_light_is_cancelled_by_the_mirror_only_on_a_spike():
    c = N.combine([_row(flux=50.0), _row("a~m", flux=40.0)])
    assert N.band_flux(c, "a", "F158", True)[0] == pytest.approx(10.0)
    assert N.band_flux(c, "a", "F158", True)[3] == "mirror"
    assert N.band_flux(c, "a", "F158", False)[0] == pytest.approx(50.0)
    assert N.band_flux({("a", "F158"): c[("a", "F158")]}, "a", "F158", True)[3] == "plain (no mirror)"
    assert N.band_flux(c, "a", "F062", True)[2] == 0


def test_confirmation_uses_the_other_bands_and_is_none_without_them():
    assert N.confirmation({"F158": 50.0, "F146": np.nan}) == (None, None, False)
    assert N.confirmation({"F158": 50.0, "F146": 3.0, "F213": 3.0}) == (pytest.approx(6 / np.sqrt(2)), 3.0, True)
    assert N.confirmation({"F062": -4.0, "F146": 5.0, "F213": -1.0})[2]  # one clear band is enough
    assert not N.confirmation({"F062": 1.0, "F146": 2.0, "F213": 1.0})[2]


def test_colour_limits_have_the_right_sign():
    v, e, kind = N.colour(100.0, 1.0, 100.0, 1.0)
    assert kind == "measured" and v == pytest.approx(0)
    red, _, kind = N.colour(0.0, 1.0, 100.0, 1.0)
    assert kind == "lower" and red == pytest.approx(-2.5 * np.log10(0.02))
    blue, _, kind = N.colour(100.0, 1.0, 0.0, 1.0)
    assert kind == "upper" and blue == pytest.approx(2.5 * np.log10(0.02))
    assert N.colour(0.0, 1.0, 0.0, 1.0)[2] == "none"


def test_locus_offset_is_matched_in_magnitude_and_limits_count_one_way():
    rng = np.random.default_rng(1)
    mag = np.r_[np.full(300, 22.0), np.full(300, 26.0)]
    col = np.r_[rng.normal(0.0, 0.1, 300), rng.normal(1.0, 0.1, 300)]
    assert N.locus_offset(1.0, 0.01, "measured", 22.0, mag, col)[0] > 7
    assert abs(N.locus_offset(1.0, 0.01, "measured", 26.0, mag, col)[0]) < 0.5
    assert N.locus_offset(0.5, 0.01, "lower", 26.0, mag, col) == (0.0, 1.0)  # consistent with the locus
    assert N.locus_offset(2.0, 0.01, "lower", 26.0, mag, col)[0] > 7
    assert np.isnan(N.locus_offset(1.0, 0.01, "measured", 22.0, mag[:10], col[:10])[0])


def _gaussian(fwhm_x, fwhm_y, n=61, flux=1000.0):
    yy, xx = np.mgrid[:n, :n] - n // 2
    sx, sy = fwhm_x / 2.3548, fwhm_y / 2.3548
    return flux / (2 * np.pi * sx * sy) * np.exp(-0.5 * ((xx / sx) ** 2 + (yy / sy) ** 2))


def test_shape_of_gaussians():
    err = np.full((61, 61), 0.1)
    m = N.measure_shape(_gaussian(4, 4) + 7.0, err, 30.3, 29.8)
    assert m["fwhm_px"] == pytest.approx(4, rel=0.03) and m["ellipticity"] < 0.02 and m["asymmetry"] < 0.02
    assert m["flux_l3"] == pytest.approx(1000, rel=0.01) and m["dx_px"] == pytest.approx(-0.3, abs=0.02)
    m = N.measure_shape(_gaussian(8, 4), err, 30, 30)
    assert m["ellipticity"] == pytest.approx(0.5, abs=0.03) and m["pa_deg"] % 180 == pytest.approx(0, abs=1)
    bad = _gaussian(4, 4)
    bad[30, 30] = np.nan
    assert np.isnan(N.measure_shape(bad, err, 30, 30)["fwhm_px"])
    assert np.isnan(N.measure_shape(_gaussian(4, 4), err, 3, 30)["fwhm_px"])


def test_parent_source_needs_the_position_inside_the_f158_light():
    master = {"ra": np.array([50.0, 50.01, 50.02]), "dec": np.full(3, -37.0), "F158_semimajor": np.array([0.8, 0.1, np.nan])}
    one = 1.0 / 3600
    ra = [50.0, 50.0, 50.02, 10.0]
    dec = [-37 + one, -37 + 2 * one, -37 + one, 10.0]
    got = N.parent_source(ra, dec, master)
    assert got[0][0] == 0 and got[0][1] == pytest.approx(1.0, abs=1e-3) and got[0][2] == pytest.approx(1.25, abs=0.01)
    assert got[1][0] == -1 and got[1][1] == pytest.approx(2.0, abs=1e-3)
    assert got[2][0] == -1 and got[3][0] == -1  # no F158 size; nothing near
    assert N.parent_source(ra, dec, master, stars=([50.0], [-37.0]))[0][0] == -1  # the modelled star itself


def test_verdict_order():
    base = {"n_f158": 4, "f158_snr": 12.0, "f158_snr_without_top": 10.0, "confirm_stat": 5.0,
            "confirmed": True, "persistence_fraction": 0.0}
    assert N.verdict(base) == "confirmed"
    assert N.verdict({**base, "f158_snr_without_top": 0.5}) == "artefact: one exposure only"
    assert N.verdict({**base, "confirm_stat": None, "confirmed": False}) == "not testable (F158 only)"
    assert N.verdict({**base, "confirm_stat": 1.0, "confirmed": False}) == "not confirmed in other bands"
    assert N.verdict({**base, "confirm_stat": 1.0, "confirmed": False, "persistence_fraction": 0.8}) == "artefact: persistence"
    assert N.verdict({**base, "persistence_fraction": 0.8}) == "confirmed"


def test_drift_needs_four_bright_exposures():
    def r(k, snr=50.0):
        return _row(flux=snr, err=1.0, mjd=61354 + k / 24, centroid_d_east_arcsec=0.1 * k, centroid_d_north_arcsec=0.0)
    d, s, n = N.drift([r(k) for k in range(5)])
    assert d == pytest.approx(0.4, abs=1e-6) and s > 5 and n == 5
    assert N.drift([r(k, 3.0) for k in range(5)])[2] == 0


def test_external_match_reads_sexagesimal_and_degree_tables(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.table({"RAJ2000": ["03 20 00.00"], "DEJ2000": ["-37 00 00.0"], "Seq": [1]}), tmp_path / "gc.parquet")
    pq.write_table(pa.table({"main_id": ["X"], "ra": [50.0], "dec": [-37.0]}), tmp_path / "simbad.parquet")
    got = N.external_matches(np.array([50.0, 51.0]), np.array([-37.0, -37.0]), tmp_path)
    assert set(got[0]) == {"gc", "simbad"} and got[0]["simbad"]["label"] == "X" and got[1] == {}


def _line(angle, n=121, brightness=1.0, width=2.5):
    yy, xx = np.mgrid[:n, :n] - n // 2
    a = np.radians(angle)
    return brightness * np.exp(-0.5 * ((xx * np.sin(a) - yy * np.cos(a)) / width) ** 2)


def test_streak_finds_a_line_but_not_a_galaxy_or_a_neighbour():
    rng = np.random.default_rng(3)
    err = np.full((121, 121), 0.2)
    noise = rng.normal(0, 0.2, err.shape)
    a, snr, b = N.streak(_line(35) + noise, err, 60, 60)
    assert a == pytest.approx(35, abs=2) and snr > 20 and b == pytest.approx(0.8, abs=0.25)
    assert N.streak(noise, err, 60, 60)[1] < 5
    round_galaxy = _gaussian(10, 10, n=121, flux=500.0)
    assert N.streak(round_galaxy + noise, err, 60, 60)[1] < 5
    one_side = np.zeros_like(noise)
    one_side[60, 60:] = 5.0  # a source on one side only
    assert N.streak(one_side + noise, err, 60, 60)[1] < 5
    assert N.streak(np.full((121, 121), np.nan), np.full((121, 121), np.nan), 60, 60)[1] == 0


def test_a_streak_belongs_to_a_distant_spike_only_when_everything_lines_up():
    assert N.on_distant_spike(0.5, 178.0, 0.5, 10.0)  # angles wrap at 180 degrees
    assert N.on_distant_spike(0.5, 178.0, -179.0, 10.0)
    assert not N.on_distant_spike(2.0, 178.0, 0.5, 10.0)  # off the spike
    assert not N.on_distant_spike(0.5, 150.0, 0.5, 10.0)  # points elsewhere
    assert not N.on_distant_spike(0.5, 178.0, 0.5, 5.0)  # too faint
    assert not N.on_distant_spike(0.5, np.nan, 0.5, 10.0)


def _vetted(k, stat, ok, parent=None, ra=50.0, star="g:1", dth=10.0):
    return {"key": f"test:{k}", "confirm_stat": stat, "confirmed": ok, "parent_id": parent, "ra": ra, "dec": -37.0,
            "star_id": star, "dtheta_spike": dth, "verdict": "confirmed" if ok else "not testable (F158 only)"}


def test_classes_follow_the_sky_position_not_the_detection_number():
    step = 1.0 / 3600
    classes = {"10": {"ra": 50.0, "dec": -37.0, "class": "spike residual"},
               "11": {"ra": 50.0 + 0.3 * step, "dec": -37.0, "class": "distinct faint source"},
               "12": {"ra": 50.1, "dec": -37.0, "class": "smooth halo"}}
    rows = [_vetted(7, 9.0, True, ra=50.0 + 0.25 * step), _vetted(8, 9.0, True, ra=50.0 + 0.02 * step)]
    assert N.assign_classes(rows, classes) == ["12"]
    assert [(r["id"], r["class"]) for r in rows] == [("11", "distinct faint source"), ("10", "spike residual")]
    assert [r["class_sep_arcsec"] for r in rows] == pytest.approx([0.04, 0.016], abs=2e-3)
    with pytest.raises(ValueError, match="1 detections have no class yet: test:9"):
        N.assign_classes([_vetted(9, 9.0, True, ra=50.2)], classes)
    with pytest.raises(ValueError, match="unknown"):
        N.assign_classes(rows, {"10": {"ra": 50.0, "dec": -37.0, "class": "alien"}})


def test_summary_counts_star_light_that_passed_the_band_test():
    rows = [_vetted(1, 9.0, True, "7"), _vetted(2, None, False, star="g:2"), _vetted(3, 9.0, True, dth=0.5)]
    for r, c in zip(rows, ("galaxy or part of one", "distinct faint source", "spike residual")):
        r["class"] = c
    s = N.summarise(rows)
    assert (s["real"], s["real_confirmed"], s["real_untested"], s["real_in_catalogued_light"]) == (2, 1, 1, 1)
    assert (s["tested"], s["passed"], s["passed_not_real"], s["star_light"]) == (2, 2, 1, 1)
    assert s["by_class"]["spike residual"] == {"all": 1, "confirmed": 1}
    # Every tested detection is confirmed in another band, but only half of them are real.
    assert s["purity"]["tested"]["share"] == 0.5 and s["purity"]["all"]["share"] == pytest.approx(2 / 3)
    assert s["purity"]["on_spike"] == {"share": 0.0, "n": 1, "stars": 1, "ci95": [0.0, 0.0]}
    assert N.share_by_star([], lambda r: True)["share"] is None


def test_shape_ignores_bad_pixels_outside_the_aperture():
    """Regression: one NaN between the aperture and the edge of the box made every moment NaN."""
    err = np.full((61, 61), 0.1)
    good = N.measure_shape(_gaussian(4, 4) + 7.0, err, 30, 30)
    bad = _gaussian(4, 4) + 7.0
    bad[30, 47] = bad[14, 30] = np.nan  # in the background ring
    bad[30 + 12, 30 + 12] = np.nan  # between the aperture and the corner
    got = N.measure_shape(bad, err, 30, 30)
    assert all(np.isfinite(v) for v in got.values())
    assert got["fwhm_px"] == pytest.approx(good["fwhm_px"], rel=1e-3)
    assert got["r50_px"] == good["r50_px"] and got["flux_l3"] == pytest.approx(good["flux_l3"], rel=1e-3)


def test_a_failed_measurement_is_measured_again(tmp_path, monkeypatch):
    """Regression: photometry left by a run that stopped before the shapes was taken as a finished run."""
    from types import SimpleNamespace
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir()
    for n in ("residual_detections", "confirmed_light_targets"):
        (work / f"{n}.parquet").write_bytes(n.encode())
    calls = []

    class Stop(Exception):
        pass

    def measure(*a, **k):
        calls.append(1)
        out.mkdir(exist_ok=True)
        (out / "forced.parquet").write_bytes(b"x")
        if len(calls) == 1:
            raise FileNotFoundError("cut-outs missing")
        for n in ("shapes.parquet", "targets.json"):
            (out / n).write_bytes(b"x")
        (out / N.MARKER).write_text(__import__("json").dumps(N.cache_stamp(tmp_path, work, tmp_path / "master.parquet", tmp_path)))

    def analyse(*a, **k):
        raise Stop

    monkeypatch.setattr(N, "measure", measure)
    monkeypatch.setattr(N, "analyse", analyse)
    (tmp_path / "master.parquet").write_bytes(b"one")
    args = SimpleNamespace(raw=tmp_path, master=tmp_path / "master.parquet", external=tmp_path, work=work, newzone_output=out, workers=1,
                           remeasure=False)
    with pytest.raises(FileNotFoundError):
        N.run(args, log=lambda *a: None)
    for expected in (2, 2):  # measured again after the failure, then reused
        with pytest.raises(Stop):
            N.run(args, log=lambda *a: None)
        assert len(calls) == expected
    (work / "residual_detections.parquet").write_bytes(b"remade products")
    with pytest.raises(Stop):
        N.run(args, log=lambda *a: None)
    assert len(calls) == 3
    (tmp_path / "r1_f213_cal.asdf").touch()  # a downloaded exposure
    with pytest.raises(Stop):
        N.run(args, log=lambda *a: None)
    assert len(calls) == 4
    (tmp_path / "master.parquet").write_bytes(b"two")  # another master catalogue
    with pytest.raises(Stop):
        N.run(args, log=lambda *a: None)
    assert len(calls) == 5


def test_missing_cutouts_stop_the_measurement_before_the_photometry(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / N.MARKER).write_text("{}")
    det = {k: np.array([v]) for k, v in (("mosaic", "m_coadd.asdf"), ("star_id", "g:1"), ("x", 5.0), ("y", 5.0))}
    target = {"key": "test:0", "set": "test", "ra": 50.0, "dec": -37.0}
    monkeypatch.setattr(N.S, "load_master", lambda *a: {})
    monkeypatch.setattr(N.S, "_table_read", lambda p: {})
    monkeypatch.setattr(N, "build_targets", lambda *a: (det, np.array([0]), None, [target]))
    monkeypatch.setattr(N.l2vet, "read_exposures", lambda raw: pytest.fail("photometry started"))
    with pytest.raises(FileNotFoundError, match="1 cut-outs missing"):
        N.measure(tmp_path, None, None, work, tmp_path / "out", log=lambda *a: None)
    assert not (tmp_path / "out" / N.MARKER).exists()


def test_controlled_flux_removes_light_that_is_the_same_around_the_star():
    half, step = 8.0, 0.1
    g = np.arange(-half, half + step / 2, step)
    east, north = np.meshgrid(g[::-1], g)
    rng = np.random.default_rng(5)
    halo = 2000 / (1 + np.hypot(east - 3, north) ** 2)
    source = np.where(np.hypot(east, north) < 0.2, 500.0, 0.0)
    im = halo + source + rng.normal(0, 5, east.shape)
    flux, sigma, n = N.controlled_flux(im, half, step, star=(3.0, 0.0))
    assert flux == pytest.approx(500 * np.pi * 0.04, rel=0.05) and n > 20 and flux > 20 * sigma
    empty = N.controlled_flux(halo + rng.normal(0, 5, east.shape), half, step, star=(3.0, 0.0))
    assert abs(empty[0]) < 5 * empty[1]
    assert np.isnan(N.controlled_flux(im, 1.2, step)[0]) or N.controlled_flux(im, half, step)[2] > 50


def test_the_class_file_is_complete_and_its_shortlist_is_classified():
    import json
    from collections import Counter
    from pathlib import Path
    d = json.loads((Path(__file__).parents[1] / "configs" / "fornax-a-newzone-classes.json").read_text(encoding="utf-8"))
    kinds = {k: c["class"] for k, c in d["classes"].items()}
    assert len(kinds) >= 397 and set(kinds.values()) == set(d["definitions"]) == set(N.REAL + N.STARLIGHT + N.OTHER)
    assert all(kinds[k] in N.REAL for k in d["shortlist"])
    assert Counter(kinds.values())["distinct faint source"] >= 158


def test_odd_flags_name_the_reason():
    r = {"confirmed": True, "F062_n": 4, "F062_snr": 0.5, "F062_F158_frac": 0.01, "on_spike": False, "f158_chi2r": 9.0,
         "chi2_rank": 1.0, "drift_sigma": np.nan, "drift_arcsec": np.nan, "verdict": "confirmed", "f158_snr": 20.0,
         "f158_mag_seg": 22.0, "parent_id": None, "external": {}, "F158_F213_sigma": 7.5}
    flags = N.odd_flags(r)
    assert flags[0] == "F158-F213 red 7.5 sigma" and "F062 dropout" in flags and "bright, no counterpart" in flags
    assert any("varies" in f for f in flags)
    assert N.odd_flags({**r, "confirmed": False, "on_spike": True, "parent_id": "1", "F158_F213_sigma": 0.0}) == []
