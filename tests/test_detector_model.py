"""Detector-dependent star model on synthetic PSFs with known answers (no archive data, no STPSF run)."""

import numpy as np
import pytest

from roman_psf import detector_model as D
from roman_psf import spikes as S


def _grid(radius, oversample, angles, spike_amp=0.02, halo=1.0):
    n = 2 * radius * oversample + 1
    u = (np.arange(n) - (n - 1) / 2) / oversample
    x, y = np.meshgrid(u, u)
    r = np.hypot(x, y)
    img = np.exp(-0.5 * r ** 2 / 1.5 ** 2) / (2 * np.pi * 1.5 ** 2) + halo * 2e-4 / (1 + (r / 3.0) ** 3)
    for a in angles:
        t = np.radians(a)
        img += spike_amp * np.exp(-0.5 * (-x * np.sin(t) + y * np.cos(t)) ** 2) / (1 + (r / 2.0) ** 2)
    img[r > radius] = 0.0
    return img


def _psf(angles=(20.0, 110.0), **kw):
    psf = D.star_psf(_grid(30, 2, angles, **kw), _grid(120, 1, angles, **kw))
    psf.blend = (20, 26)
    return psf


def _offsets(radius):
    u = np.arange(2 * radius + 1) - radius
    return np.meshgrid(u, u)


def test_star_grids_put_each_exposure_in_the_reference_roll_frame(tmp_path, monkeypatch):
    """One stamp with a spike along detector +x, seen by two exposures: in the frame that the mosaic's offsets
    use (sky offsets turned by -roll), each spike lies at its sky angle minus the roll, weighted by time."""
    monkeypatch.setitem(S.SPIKES["stpsf"], "inner", {"oversample": 2, "out_oversample": 2, "radius_mosaic_px": 30})
    monkeypatch.setitem(S.SPIKES["stpsf"], "outer", {"oversample": 2, "out_oversample": 1, "radius_mosaic_px": 40})
    n = 202
    u = (np.arange(n) - (n - 1) / 2) / 2
    x, y = np.meshgrid(u, u)
    stamp = np.exp(-0.5 * y ** 2) * np.where(x > 0, 1.0, 0.0) * np.exp(-np.abs(x) / 20)
    np.save(tmp_path / "s.npy", stamp / stamp.sum())
    members = [{"inner": str(tmp_path / "s.npy"), "outer": str(tmp_path / "s.npy"), "weight": w,
                "det_to_can": S.rotation(a).tolist()} for a, w in ((30.0, 3.0), (90.0, 1.0))]
    inner, outer = D.star_grids(members, 10.0, outer_radius_px=35)
    assert outer.shape == (71, 71)
    psf = S.SkyPSF(inner.astype(float), 2, outer.astype(float), 1, (20, 26))
    t = np.radians(np.arange(0, 360, 0.5))
    for r in (12.0, 30.0):
        v = psf.physical(r * np.cos(t), r * np.sin(t))
        near = {a: v[np.abs((np.degrees(t) - a + 180) % 360 - 180) < 4].max() for a in (20.0, 80.0, 40.0, 100.0)}
        assert abs(np.degrees(t[np.argmax(v)]) - 20.0) <= 0.5
        assert near[20.0] / near[80.0] == pytest.approx(3.0, rel=0.05)
        assert max(near[40.0], near[100.0]) < 0.05 * near[20.0]


def test_residual_stack_keeps_detectors_that_differ_as_their_models_predict():
    ux, uy = _offsets(60)
    models = [_psf((20.0, 110.0))(ux, uy)] * 4 + [_psf((23.0, 113.0))(ux, uy)] * 2
    images = [m * 1.1 for m in models]
    images[0] = images[0].copy()
    images[0][60, 100] += 1.0  # an unmasked source on one star
    images[1] = images[1].copy()
    images[1][:5] = np.nan
    amp, sig = np.full(6, 1e5), np.ones(6)
    res, mod, cnt, sem = D.residual_stack(images, models, amp, sig)
    assert cnt[60, 100] == 5 and cnt[2, 60] == 5
    good = cnt == 6
    assert good.mean() > 0.95
    # Same pixels, same weights: mean image = mean model + mean residual, here exactly 1.1 x the mean model.
    np.testing.assert_allclose(res[good], 0.1 * mod[good], atol=1e-12)
    # Stacking against a single model would throw away the two other detectors' spikes.
    other = S.weighted_stack(np.stack(images).astype(np.float32), amp, sig)[1]
    assert other.min() < 6 and (other[good] < 5).sum() > 50


def test_residual_stack_without_data_keeps_the_mean_model():
    m = [np.full((3, 3), 1.0), np.full((3, 3), 4.0)]
    im = [np.full((3, 3), np.nan), np.full((3, 3), np.nan)]
    res, mod, cnt, sem = D.residual_stack(im, m, [1.0, 1.0], [1.0, 1.0])
    assert np.isnan(res).all() and np.isnan(sem).all() and (cnt == 0).all()
    np.testing.assert_allclose(mod, 2.5)


def test_core_merge_gives_residual_and_model_the_same_weights():
    n, k = 41, 11
    rng = np.random.default_rng(1)
    wing = [np.full((n, n), 0.2), np.full((n, n), 1.0), np.full((n, n), 5), np.full((n, n), 0.1)]
    wing[0][18:23, 18:23] = np.nan  # saturated centre
    wing[2][18:23, 18:23] = 0
    wing[3][18:23, 18:23] = np.nan
    core = [np.full((k, k), 0.4), np.full((k, k), 3.0) + rng.normal(0, 1e-3, (k, k)), np.full((k, k), 5), np.full((k, k), 0.1)]
    (res, mod, cnt, sem), info = D.merge_core(tuple(wing), tuple(core))
    assert info["core_only_px"] == 25
    assert res[20, 20] == pytest.approx(0.4) and mod[20, 20] == pytest.approx(3.0, abs=0.01)
    assert res[16, 16] == pytest.approx(0.3) and mod[16, 16] == pytest.approx(2.0, abs=0.01)
    assert res[5, 5] == pytest.approx(0.2) and mod[5, 5] == pytest.approx(1.0)


def test_detector_psf_adds_the_residual_only_inside_its_taper():
    sky = _psf()
    residual = np.full((81, 81), 1e-3)
    psf = D.DetectorPSF(sky, residual, (20, 30))
    r = np.array([0.0, 15.0, 25.0, 30.0, 60.0])
    add = psf(r, 0 * r) - sky(r, 0 * r)
    np.testing.assert_allclose(add, [1e-3, 1e-3, 5e-4, 0.0, 0.0], atol=1e-9)
    before = psf(r, r)
    np.testing.assert_array_equal(psf.set_rolls([-3.0, 3.0])(r, r), before)
    with pytest.raises(ValueError, match="taper"):
        D.DetectorPSF(sky, np.zeros((41, 41)), (20, 30))


def test_built_model_predicts_a_star_on_a_detector_outside_the_stack(tmp_path, monkeypatch):
    """Truth: each star is its own detector's PSF with 1.3x the spikes and an extra smooth core. The model
    learned from detectors with spikes at 19-21 deg must predict a star with spikes at 23 deg."""
    monkeypatch.setitem(D.DETECTOR, "residual_radius_px", 50)
    monkeypatch.setitem(S.SPIKES["stpsf"], "blend_mosaic_px", [20, 26])
    measure = S.measure_correction
    monkeypatch.setattr(S, "measure_correction", lambda *a, **k: measure(
        *a, **k, warp_edges=(15, 30, 60, 110), spike_r_range=(15, 100), between_r_max=60.0))
    ux, uy = _offsets(110)
    bump = 2e-3 * np.exp(-0.5 * (np.hypot(ux, uy) / 6.0) ** 2)

    def truth(a):
        return _psf((a, a + 90.0), spike_amp=0.026)(ux, uy) + bump

    rng = np.random.default_rng(3)
    recs = []
    for i, a in enumerate((19.0, 20.0, 21.0, 19.5, 20.5, 20.0)):
        grids = {"inner": str(tmp_path / f"{i}_i.npy"), "outer": str(tmp_path / f"{i}_o.npy")}
        np.save(grids["inner"], _grid(30, 2, (a, a + 90.0)))
        np.save(grids["outer"], _grid(120, 1, (a, a + 90.0)))
        recs.append({"image": truth(a) + rng.normal(0, 1e-7, ux.shape), "model": _psf((a, a + 90.0))(ux, uy),
                     "amplitude": 1e7, "sky_sigma": 1.0, "grids": grids})
    out = D.build_model(recs, [])
    target = truth(23.0)
    sky = _psf((23.0, 113.0))
    new = D.DetectorPSF(sky.with_correction(out["correction"]), out["residual"], (35, 48))(ux, uy)
    old_stack = np.mean([r["image"] for r in recs], axis=0)  # one stack for all detectors
    r = np.hypot(ux, uy)
    on = (sky.spike_weight(ux, uy) > 0.5)
    for lo, hi in ((6, 25), (25, 90)):
        m = on & (r >= lo) & (r < hi)
        e_new, e_old, e_plain = (np.sqrt(np.mean((a[m] - target[m]) ** 2)) for a in (new, old_stack, sky(ux, uy)))
        assert e_new < 0.35 * e_old and e_new < 0.35 * e_plain, (lo, e_new, e_old, e_plain)


def test_star_members_reports_missing_exposures(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from roman_psf import l2vet
    monkeypatch.setattr(l2vet, "inside_polygon", lambda poly, ra, dec, pad: poly == "in")
    exps = [SimpleNamespace(name="a", polygon="in", detector="WFI01"), SimpleNamespace(name="b", polygon="out", detector="WFI02")]
    members, missing, off = D.star_members([{"star_id": "s", "ra": 1.0, "dec": 2.0}], exps, tmp_path, tmp_path)
    assert members == {"s": []} and missing == {"s": ["a"]} and off == {}
    with pytest.raises(FileNotFoundError, match="a"):
        D.check_members(members, missing, off, tmp_path)


def test_a_star_in_the_footprint_but_off_the_detector_is_reported(tmp_path, monkeypatch):
    """Regression: such an exposure was skipped silently, so the star's model averaged only the others."""
    import asdf
    from contextlib import nullcontext
    from types import SimpleNamespace
    from roman_psf import l2vet
    where = {"good": (4087.4, -0.4), "edge": (4087.7, 10.0), "far": (4100.0, 10.0), "nan": (np.nan, 10.0)}
    for k in where:
        (tmp_path / f"{k}_cal.asdf").touch()

    def opened(path, **kw):
        xy = where[path.name.removesuffix("_cal.asdf")]
        wcs = SimpleNamespace(invert=lambda ra, dec, with_bounding_box: xy)
        return nullcontext({"roman": {"meta": {"wcs": wcs, "exposure": {"effective_exposure_time": 100.0}}}})

    monkeypatch.setattr(asdf, "open", opened)
    monkeypatch.setattr(l2vet, "inside_polygon", lambda *a: True)
    monkeypatch.setattr(S, "sky_jacobian", lambda *a: np.eye(2))

    def run(*names):
        exps = [SimpleNamespace(name=n, polygon=None, detector="WFI01") for n in names]
        return D.star_members([{"star_id": "s", "ra": 1.0, "dec": 2.0}], exps, tmp_path, tmp_path)

    members, missing, off = run("good", "edge", "far", "nan")
    assert [m["exposure"] for m in members["s"]] == ["good"] and missing == {"s": []}
    assert [o["exposure"] for o in off["s"]] == ["edge", "far", "nan"]
    assert off["s"][0]["off_px"] == pytest.approx(0.2) and off["s"][2]["off_px"] is None
    for bad in ("far", "nan"):
        with pytest.raises(ValueError, match=f"s in {bad}"):
            D.check_members(*run("good", bad), tmp_path)
    members, missing, off = run("good", "edge")  # the footprint's rounding: recorded, not refused
    D.check_members(members, missing, off, tmp_path)
    said = []
    D.save_members(tmp_path, members, off, said.append)
    assert "1 star-exposure pairs left out" in said[0] and "edge" in (tmp_path / "members_off_detector.json").read_text()
    with pytest.raises(ValueError, match="no covering exposure"):
        D.check_members(*run("edge"), tmp_path)


# ---------------------------------------------------------------- caches

VERSIONS = {"stpsf": "2.3.1", "reference": "2.3.0"}


def _member(**kw):
    return {"exposure": "e1", "detector": "WFI01", "gx": 682, "gy": 2044, "weight": 100.0, "det_to_can": [[1.0, 0.0], [0.0, 1.0]]} | kw


def test_a_cache_file_is_used_only_with_the_record_of_its_inputs(tmp_path):
    f = tmp_path / "x.npy"
    inputs = {"a": (1, 2), "b": np.float64(0.1)}
    assert not D.is_cached(f, inputs)
    np.save(f, np.zeros(3))
    assert not D.is_cached(f, inputs)  # no record: made by older code or cut short
    D.mark(f, inputs)
    assert D.is_cached(f, {"b": 0.1, "a": [1, 2]}) and not D.is_cached(f, inputs | {"a": (1, 3)})
    D.forget(f)
    assert f.exists() and not D.is_cached(f, inputs)
    D.mark(f, inputs)
    f.unlink()
    assert not D.is_cached(f, inputs)


def test_grid_inputs_follow_members_roll_settings_and_versions(monkeypatch):
    base = D.digest(D.grid_inputs([_member()], 1.5, VERSIONS))
    assert base == D.digest(D.grid_inputs([_member(inner="other/path.npy")], 1.5, VERSIONS))  # a path is no input
    other = [D.grid_inputs([_member(), _member(exposure="e2")], 1.5, VERSIONS), D.grid_inputs([_member(weight=90.0)], 1.5, VERSIONS),
             D.grid_inputs([_member(gx=2044)], 1.5, VERSIONS), D.grid_inputs([_member(det_to_can=[[1.0, 0.1], [0.0, 1.0]])], 1.5, VERSIONS),
             D.grid_inputs([_member()], 1.6, VERSIONS), D.grid_inputs([_member()], 1.5, VERSIONS | {"reference": "2.4.0"})]
    monkeypatch.setitem(S.SPIKES["stpsf"], "jitter_sigma_arcsec", 0.012)  # a stamp setting reaches the grids
    other.append(D.grid_inputs([_member()], 1.5, VERSIONS))
    digests = [D.digest(o) for o in other]
    assert base not in digests and len(set(digests)) == len(digests)


def test_stamps_from_other_settings_or_versions_are_made_again(tmp_path, monkeypatch):
    (tmp_path / "version.txt").write_text("2.3.0\n")
    monkeypatch.setattr(S, "stpsf_optical", lambda cfg, part, ref: (np.ones((4, 4)), {"part": part}))
    members = {"s": [_member(**{p: str(tmp_path / f"{p}_WFI01_682_2044.npy") for p in ("inner", "outer")})]}
    versions = D.stpsf_versions(tmp_path)
    assert versions["reference"] == "2.3.0"
    todo, n = D.stale_stamps(members, tmp_path, versions)
    assert len(todo) == n == 2
    for j in todo:
        D._stamp_job(j)
    assert D.stale_stamps(members, tmp_path, versions) == ([], 2)
    assert len(D.stale_stamps(members, tmp_path, versions | {"reference": "2.4.0"})[0]) == 2
    monkeypatch.setitem(S.SPIKES["stpsf"], "nlambda", 20)
    assert len(D.stale_stamps(members, tmp_path, versions)[0]) == 2


def test_star_grids_from_other_inputs_are_made_again(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "star_grids", lambda members, roll, radius: (np.ones((5, 5)), np.ones((2 * radius + 1,) * 2)))
    entry = {p: str(tmp_path / f"{p}.npy") for p in ("inner", "outer")}
    inputs = D.grid_inputs([_member()], 1.0, VERSIONS)
    D._grid_job(([_member()], 1.0, 50, entry, inputs))
    assert D.grid_is_current(entry, 50, inputs) and not D.grid_is_current(entry, 51, inputs)
    assert not D.grid_is_current(entry, 50, D.grid_inputs([_member()], 2.0, VERSIONS))


def test_image_inputs_follow_stars_neighbours_grids_and_catalogue(tmp_path):
    (tmp_path / "m.asdf").write_bytes(b"123")
    star = {"star_id": "s", "mag": 12.0, "ra": 1.0, "dec": 2.0, "x": 3.0, "y": 4.0}

    def inputs(star=star, others=(star,), radius=1024, roll=1.0, master="abc", folder="a"):
        job = (str(tmp_path / "m.asdf"), [star], list(others), {"s": folder}, radius, 700, folder, 60.0, folder)
        return D.digest(D.image_inputs([job], {"s": D.grid_inputs([_member()], roll, VERSIONS)}, master))

    base = inputs()
    assert inputs(folder="b") == base
    changed = [inputs(star=star | {"x": 3.5}), inputs(others=()), inputs(radius=512), inputs(roll=2.0), inputs(master="def")]
    assert base not in changed and len(set(changed)) == 5


def test_hold_out_verdict_counts_only_for_the_settings_it_was_reached_with():
    hold = {"verdict": {"adopt": True}, "settings": S._jsonable(D.DETECTOR) | {"cache_bytes": 1}}
    D.check_verdict(hold)
    with pytest.raises(ValueError, match="clip_sigma"):
        D.check_verdict(hold | {"settings": hold["settings"] | {"clip_sigma": 5.0}})
    with pytest.raises(ValueError, match="did not pass"):
        D.check_verdict(hold | {"verdict": {"adopt": False}})


def test_the_source_run_is_not_changed_through_the_new_work_directory(tmp_path):
    """Regression: prepare.pkl was a hard link, and prepare() rewrites it in place."""
    src, work = tmp_path / "src", tmp_path / "work"
    src.mkdir()
    work.mkdir()
    (src / "prepare.pkl").write_bytes(b"old")
    (src / "stpsf_f158_wfi07.npz").write_bytes(b"psf")
    D.link_source_files(src, work)
    assert (work / "prepare.pkl").read_bytes() == b"old" and (work / "stpsf_f158_wfi07.npz").read_bytes() == b"psf"
    with open(work / "prepare.pkl", "wb") as f:
        f.write(b"new")
    assert (src / "prepare.pkl").read_bytes() == b"old"
    D.link_source_files(src, work)
    assert (work / "prepare.pkl").read_bytes() == b"new"  # a rewritten one is kept


def _per_star(ratios, n=40):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        ref = {f"{c}_{lo}_{hi}": [float(rng.uniform(1, 5)), 0.0, 100] for lo, hi in S.HOLDOUT_BINS for c in ("spike", "between")}
        new = {k: [v[0] * ratios.get(k, 1.0) * float(np.exp(rng.normal(0, 0.05))), 0.0, 100] for k, v in ref.items()}
        out.append({"hybrid": {"stats": ref}, "det_hybrid": {"stats": new}})
    return out


def test_adoption_rule():
    win = {"spike_30_100": 0.7, "spike_100_300": 0.9}
    good = D.compare(_per_star(win))
    assert good["adopt"] and good["ratios"]["spike_30_100"]["median_ratio"] == pytest.approx(0.7, abs=0.03)
    assert not D.compare(_per_star(win | {"between_8_30": 1.1}))["adopt"]  # worse in the core
    assert not D.compare(_per_star({"spike_30_100": 0.7}))["adopt"]  # no gain at 100-300 px
    assert not D.compare(_per_star(win, n=2))["adopt"]  # nothing measured is not a win


def test_saved_model_round_trips(tmp_path):
    import json
    D.save_model(tmp_path / "m.npz", {"correction": {"theta": [1.0], "r_min": np.float64(3)}, "residual": np.ones((3, 3))})
    with np.load(tmp_path / "m.npz") as z:
        assert json.loads(str(z["correction"])) == {"theta": [1.0], "r_min": 3.0}
        np.testing.assert_array_equal(z["residual"], np.ones((3, 3)))


# ---------------------------------------------------------------- production models, one per star

def _star_models(tmp_path, monkeypatch, angles, outer_radius=120):
    monkeypatch.setitem(S.SPIKES["stpsf"], "blend_mosaic_px", [20, 26])
    index = {}
    for sid, a in angles.items():
        entry = {p: str(tmp_path / f"{sid}_{p}.npy") for p in ("inner", "outer")}
        np.save(entry["inner"], _grid(30, 2, (a, a + 90.0)).astype(np.float32))
        np.save(entry["outer"], _grid(outer_radius, 1, (a, a + 90.0)).astype(np.float32))
        index[f"m.asdf|{sid}"] = entry
    corr = {"theta": [20.0, 110.0, 200.0, 290.0]}
    monkeypatch.setitem(D.DETECTOR, "taper_px", (20, 30))
    return D.StarModels(_psf(), corr, np.zeros((381, 381)), index, "m.asdf")


class _Mosaic:
    def __init__(self, data, err):
        from pathlib import Path
        self.data, self.err, self.usable = data, np.full(data.shape, err), np.ones(data.shape, bool)
        self.path, self.skycell = Path("m.asdf"), "toy"

    def sky_sigma(self):
        return float(self.err[0, 0])

    def to_canonical(self, reference_pa_v3=None):
        return np.eye(2)


NO_SOURCES = {"x": np.zeros(0), "y": np.zeros(0), "r": np.zeros(0)}


def test_each_star_is_fitted_and_rendered_with_its_own_model(tmp_path, monkeypatch):
    monkeypatch.setitem(S.SPIKES["subtract"], "stop_fraction_of_sky_sigma", 3.0)
    models = _star_models(tmp_path, monkeypatch, {"a": 15.0, "b": 35.0})
    stars = [{"star_id": "a", "mag": 16.0, "x": 130.0, "y": 150.0}, {"star_id": "b", "mag": 16.2, "x": 370.0, "y": 160.0}]
    data = np.random.default_rng(0).normal(0, 1.0, (320, 500))
    for st, a in zip(stars, (15.0, 35.0)):
        img, b = S.render(_psf((a, a + 90.0)), data.shape, st["x"], st["y"], 2e4, np.eye(2), 119)
        data[b[0]:b[1], b[2]:b[3]] += img
    md = _Mosaic(data, 1.0)
    fits, model, unc, flags = S.fit_mosaic(md, stars, models, NO_SOURCES, sky_sigma=1.0)
    assert [f["fit"]["amplitude"] for f in fits] == pytest.approx([2e4, 2e4], rel=0.01)
    assert (data - model).std() == pytest.approx(1.0, abs=0.03)
    again, _, _ = S.render_fits(md, fits, models, np.eye(2), 1.0)
    np.testing.assert_allclose(again, model, atol=1e-9)
    (tmp_path / "swapped").mkdir()
    swapped = _star_models(tmp_path / "swapped", monkeypatch, {"a": 35.0, "b": 15.0})
    assert (data - S.fit_mosaic(md, stars, swapped, NO_SOURCES, sky_sigma=1.0)[1]).std() > 1.5


def test_a_star_without_its_own_model_is_an_error_not_a_fallback(tmp_path, monkeypatch):
    models = _star_models(tmp_path, monkeypatch, {"a": 15.0})
    with pytest.raises(KeyError, match="no detector model for b in m.asdf"):
        models.for_star({"star_id": "b"})
    with pytest.raises(KeyError, match="in other.asdf"):
        models.bind("other.asdf").for_star({"star_id": "a"})
    assert models.for_star({"star_id": "blank:1", "blank": True}) is models.reference


def test_a_star_brighter_than_its_grid_allows_is_an_error(tmp_path, monkeypatch):
    models = _star_models(tmp_path, monkeypatch, {"a": 20.0}, outer_radius=60)
    star = {"star_id": "a", "mag": 14.0, "x": 150.0, "y": 150.0}
    data = np.random.default_rng(0).normal(0, 1.0, (300, 300))
    img, b = S.render(_psf(), data.shape, 150.0, 150.0, 1e6, np.eye(2), 119)
    data[b[0]:b[1], b[2]:b[3]] += img
    with pytest.raises(ValueError, match="model grid"):
        S.fit_mosaic(_Mosaic(data, 1.0), [star], models, NO_SOURCES, sky_sigma=1.0)


def test_model_cache_stays_within_its_size(tmp_path, monkeypatch):
    models = _star_models(tmp_path, monkeypatch, {"a": 10.0, "b": 20.0, "c": 30.0})
    size = models.for_star({"star_id": "a"}).nbytes
    monkeypatch.setitem(D.DETECTOR, "cache_bytes", 2.2 * size)
    for sid in "bca":
        models.for_star({"star_id": sid})
    assert list(models._cache) == ["c", "a"]


def test_single_precision_star_model_matches_the_double_one(tmp_path, monkeypatch):
    models = _star_models(tmp_path, monkeypatch, {"a": 15.0})
    x, y = np.random.default_rng(2).uniform(-70, 70, (2, 500))
    want = D.load_star_psf(models.index["m.asdf|a"]).physical(x, y)
    np.testing.assert_allclose(D.fast_star_psf(models.index["m.asdf|a"]).physical(x, y), want, rtol=1e-3, atol=1e-8)


def test_changed_model_files_are_refused(tmp_path, monkeypatch):
    import json
    _psf().save(tmp_path / "base.npz")
    D.save_model(tmp_path / "model.npz", {"correction": {}, "residual": np.zeros((381, 381))})
    (tmp_path / "index.json").write_text("{}")
    d = {"model": str(tmp_path / "model.npz"), "index": str(tmp_path / "index.json")}
    d |= {f"{k}_sha256": S.sha256(v) for k, v in list(d.items())}
    corr = {"theta": [20.0], "detector": d}
    assert isinstance(S.load_model(tmp_path / "base.npz", corr), D.StarModels)
    (tmp_path / "index.json").write_text(json.dumps({"x": 1}))
    with pytest.raises(ValueError, match="index.json"):
        S.load_model(tmp_path / "base.npz", corr)


def test_edge_distance_and_grid_radius():
    square = np.array([[10.0, 0.0], [10.01, 0.0], [10.01, 0.01], [10.0, 0.01]])
    assert D.edge_distance_arcsec(square, 10.015, 0.005) == pytest.approx(18.0, rel=1e-3)
    assert D.edge_distance_arcsec(square, 10.005, 0.004) == pytest.approx(14.4, rel=1e-3)
    assert D.grid_radius(16.5, 50.0) == 300
    assert D.grid_radius(16.5, None) == 1560  # never fitted: no estimate, so no cut
    assert D.grid_radius(16.5, 500.0) == 700
    assert D.grid_radius(9.0, 1560.0) == 1560


def test_small_grids_from_an_earlier_run_are_rebuilt(tmp_path):
    entry = {p: str(tmp_path / f"{p}.npy") for p in ("inner", "outer")}
    assert not D.grid_is_large_enough(entry, 100)
    for p in entry.values():
        np.save(p, np.zeros((601, 601), np.float32))
    assert D.grid_is_large_enough(entry, 300) and not D.grid_is_large_enough(entry, 301)


def test_stars_in_detector_gaps_keep_the_old_mask(tmp_path, monkeypatch):
    models = _star_models(tmp_path, monkeypatch, {"a": 20.0, "b": 20.0})
    models.index["m.asdf|b"]["edge_arcsec"] = 12.0
    stars = [{"star_id": "a", "mag": 16.0, "x": 130.0, "y": 150.0}, {"star_id": "b", "mag": 16.0, "x": 370.0, "y": 160.0}]
    data = np.random.default_rng(0).normal(0, 1.0, (320, 500))
    for st in stars:
        img, b = S.render(_psf(), data.shape, st["x"], st["y"], 500.0, np.eye(2), 119)
        data[b[0]:b[1], b[2]:b[3]] += img
    fits = S.fit_mosaic(_Mosaic(data, 1.0), stars, models, NO_SOURCES, sky_sigma=1.0)[0]
    fits = {f["star_id"]: f for f in S._jsonable(fits)}
    assert all(f["fit"] for f in fits.values())
    rule = {"mag": [10.0, 18.0], "fraction": [0.3, 0.3], "min_px": 10.0, "core_pad_px": 4.0}
    r_old = S.old_mask_radius_arcsec(16.0) / S.MOSAIC_SCALE_ARCSEC
    assert S.star_trust_px(stars[0], fits["a"], rule) == pytest.approx(0.3 * r_old)
    assert S.star_trust_px(stars[1], fits["b"], rule) == pytest.approx(r_old)
    assert S.star_trust_px(stars[0], {"fit": None}, rule) == S.star_trust_px(stars[0], None, rule) == pytest.approx(r_old)


def test_a_cut_grid_may_end_only_where_the_crest_is_negligible():
    psf = D.DetectorPSF(_psf(), truncated=True)
    edge = psf.max_profile(np.array([psf.radius]), n_angles=1440)[0]
    assert S.subtraction_radius(psf, 0.15 / edge, 1.0) == (pytest.approx(psf.radius), False)  # 0.15 sigma left
    assert S.subtraction_radius(psf, 0.25 / edge, 1.0)[1]
    assert S.subtraction_radius(D.DetectorPSF(_psf()), 0.15 / edge, 1.0)[1]  # the full model's edge is still flagged
    r, beyond = S.subtraction_radius(psf, 0.05 / edge, 1.0)
    assert r < psf.radius and not beyond


def _turned(angles, turn, radius=400.0):
    """A model with Gaussian spikes whose angle is the nominal one plus turn(r)."""
    class Model:
        correction = {"theta": list(angles)}

        def __call__(self, x, y):
            r, t = np.hypot(x, y), np.degrees(np.arctan2(y, x))
            off = np.min([np.abs((t - a - turn(r) + 180) % 360 - 180) for a in angles], axis=0)
            return np.exp(-0.5 * (np.radians(off) * r / 2.0) ** 2) / np.maximum(r, 1.0)
    m = Model()
    m.radius = radius
    return m


def test_a_stars_own_spikes_are_followed_outwards():
    angles = [20.0, 110.0, 200.0, 290.0]
    r, d = S.own_spike_offsets(_turned(angles, lambda r: 0.5 + r / 200.0))
    assert d.shape == (4, len(r)) and r[-1] * 1.08 <= 399.0 + 1e-9
    assert np.allclose(d, 0.5 + r / 200.0, atol=0.06)  # 0.8 deg at 60 px, 2.3 deg at 370 px
    r, d = S.own_spike_offsets(_turned(angles, lambda r: -1.0, radius=50.0))  # a faint star's small model
    assert r[0] < 25 and np.allclose(d, -1.0, atol=0.06)


def test_on_spike_positions_follow_the_stars_model_and_between_ones_do_not():
    angles = [20.0, 110.0, 200.0, 290.0]

    class Field:  # like StarModels: common directions, one model per star
        correction, radius = {"theta": angles}, 400.0
        models = {"g:1": _turned(angles, lambda r: 1.5), "g:2": _turned(angles, lambda r: -1.0)}

        def for_star(self, star):
            return self.models[star["star_id"]]
    psf = Field()
    cfg = S.INJECT | {"radius_fractions": [1.0], "avoid_existing_px": 0.0}
    for star_id, turn in (("g:1", 1.5), ("g:2", -1.0)):
        star = {"star_id": star_id, "x": 400.0, "y": 400.0}
        slots = S.injection_slots(psf, star, np.eye(2), 200.0, 0.0, (800, 800), np.random.default_rng(1), [], cfg)
        on = sorted(s["angle"] for s in slots if s["spike"] == "on")
        assert np.allclose(on, np.array(angles) + turn, atol=0.06)
        assert sorted(s["angle"] for s in slots if s["spike"] == "between") == pytest.approx([65.0, 155.0, 245.0, 335.0])
        t = np.radians(20.0 + turn)
        x, y = np.array([200 * np.cos(t)]), np.array([200 * np.sin(t)])
        assert S.angle_to_spike(psf, x, y, star)[0] < 0.06
        assert S.angle_to_spike(psf, x, y)[0] == pytest.approx(abs(turn))
    assert np.allclose(S.star_spike_directions(psf.models["g:1"], {"star_id": "g:1"}, 200.0), angles)  # one model for all
