"""Bright-star subtraction on small synthetic images (no archive data, no STPSF run)."""

import numpy as np
import pytest

from roman_psf import spikes as S


def _toy_grid(radius, oversample, spike_angles=(20.0, 110.0), sigma=1.2, spike_amp=0.02, spike_width=0.7):
    n = 2 * radius * oversample + 1
    u = (np.arange(n) - (n - 1) / 2) / oversample
    x, y = np.meshgrid(u, u)
    r = np.hypot(x, y)
    img = np.exp(-0.5 * r ** 2 / sigma ** 2) / (2 * np.pi * sigma ** 2)
    img += 2e-4 / (1 + (r / 3.0) ** 3)  # halo
    for a in spike_angles:
        t = np.radians(a)
        lateral = -x * np.sin(t) + y * np.cos(t)
        img += spike_amp * np.exp(-0.5 * lateral ** 2 / spike_width ** 2) / (1 + (r / 2.0) ** 2)
    img[r > radius] = 0.0
    return img


def toy_psf(spike_angles=(20.0, 110.0), **kw):
    inner = _toy_grid(30, 2, spike_angles, **kw)
    outer = _toy_grid(120, 1, spike_angles, **kw)
    psf = S.SkyPSF(inner, 2, outer, 1, (20, 26), {"reference_pa_v3": 0.0})
    psf.provenance["azimuthal_median"] = S._azimuthal_median(psf)
    return psf


def test_magnitudes_and_old_mask_rule_match_firstlook():
    from roman_psf.firstlook import SELECTION
    assert S.data_flux_to_mag(S.mag_to_data_flux(23.7)) == pytest.approx(23.7)
    cfg = SELECTION["bright_star_mask"]
    assert S.SPIKES["old_mask"]["base_arcsec"] == cfg["base_arcsec"]
    assert S.SPIKES["old_mask"]["ref_mag"] == cfg["ref_mag"]
    assert S.SPIKES["old_mask"]["max_arcsec"] == cfg["max_arcsec"]
    assert S.old_mask_radius_arcsec(16.0) == pytest.approx(6.0)
    assert S.old_mask_radius_arcsec(14.0) == pytest.approx(15.0)
    assert S.old_mask_radius_arcsec(5.0) == pytest.approx(90.0)


def test_optical_to_canonical_conserves_flux_centre_and_orientation():
    os_ = 4
    n = 81 * os_
    u = (np.arange(n) - (n - 1) / 2) / os_  # detector pixels
    x, y = np.meshgrid(u, u)
    # Elongated along detector +x; flux per (1/os)^2 cell, total 1.
    g = np.exp(-0.5 * (x ** 2 / 4.0 ** 2 + y ** 2 / 1.0 ** 2))
    over = g / g.sum()
    # Detector pixels twice the mosaic pixel, detector +x pointing to canonical +y.
    det_to_can = np.array([[0.0, -2.0], [2.0, 0.0]])
    epsf = S.optical_to_canonical(over, os_, det_to_can, 1, 60)
    assert epsf.sum() == pytest.approx(1.0, rel=2e-3)
    c = (epsf.shape[0] - 1) / 2
    yy, xx = np.indices(epsf.shape)
    assert (epsf * xx).sum() / epsf.sum() == pytest.approx(c, abs=1e-3)
    assert (epsf * yy).sum() / epsf.sum() == pytest.approx(c, abs=1e-3)
    var_x = (epsf * (xx - c) ** 2).sum() / epsf.sum()
    var_y = (epsf * (yy - c) ** 2).sum() / epsf.sum()
    assert var_y > 8 * var_x  # the long axis now runs along canonical y


def test_sky_jacobian_and_roll_direction():
    class Wcs:
        def forward_transform(self, x, y):  # north-up, east to the left, 0.055"/px, near dec 0
            return (10.0 - np.asarray(x) * 0.055 / 3600.0, np.asarray(y) * 0.055 / 3600.0)

    j = S.sky_jacobian(Wcs(), 100.0, 100.0)
    np.testing.assert_allclose(j, [[-0.055, 0.0], [0.0, 0.055]], atol=1e-9)
    np.testing.assert_allclose(S.mosaic_to_canonical(Wcs(), 100, 100), np.eye(2), atol=1e-6)
    # A +90 deg roll turns north (+y) to east (-x); evaluating the reference PSF needs the inverse.
    m = S.mosaic_to_canonical(Wcs(), 100, 100, roll_offset_deg=90.0)
    np.testing.assert_allclose(m @ [-1.0, 0.0], [0.0, 1.0], atol=1e-9)


def test_roll_summary_groups_rolls():
    exps = [{"detector": "WFI01", "pa_aperture": 0, "pa_v3": 182.6, "exptime": 100.0},
            {"detector": "WFI02", "pa_aperture": 0, "pa_v3": 182.7, "exptime": 100.0},
            {"detector": "WFI02", "pa_aperture": 0, "pa_v3": 190.0, "exptime": 200.0}]
    r = S.roll_summary(exps)
    assert r["n_exposures"] == 3 and len(r["distinct_rolls"]) == 2
    assert r["pa_v3_mean"] == pytest.approx((182.6 + 182.7 + 2 * 190.0) / 4)
    assert r["detectors"] == ["WFI01", "WFI02"]


def test_skypsf_blend_roundtrip_and_spike_weight(tmp_path):
    psf = toy_psf()
    yy, xx = np.mgrid[-40:41, -40:41]
    v = psf(xx, yy)
    assert v.sum() == pytest.approx(psf.outer[80:161, 80:161].sum(), rel=0.02)
    on = psf.spike_weight(np.array([60 * np.cos(np.radians(20))]), np.array([60 * np.sin(np.radians(20))]))
    off = psf.spike_weight(np.array([60 * np.cos(np.radians(65))]), np.array([60 * np.sin(np.radians(65))]))
    assert on[0] == pytest.approx(1.0) and off[0] == 0.0
    path = tmp_path / "psf.npz"
    psf.save(path)
    back = S.SkyPSF.load(path)
    np.testing.assert_allclose(back(xx, yy), v)
    angles = np.sort(psf.spike_angles(r_range=(20, 100)))
    np.testing.assert_allclose(angles, [20.0, 110.0, 200.0, 290.0], atol=0.3)


def test_warp_moves_spikes_and_correction_recovers_it():
    psf = toy_psf()
    data_psf = toy_psf(spike_angles=(21.0, 110.0))
    stack = data_psf.outer.copy()
    warp = {"theta": psf.spike_angles(r_range=(20, 100)).tolist()}
    corr = S.measure_correction(psf, stack, np.full(stack.shape, 10), warp_edges=(30, 60, 110),
                                flux_edges=np.geomspace(20, 110, 5), between_r_max=110,
                                spike_r_range=(20, 100))
    theta = np.asarray(corr["warp"]["theta"])
    delta = np.asarray(corr["warp"]["delta"])
    k = np.argmin(np.abs(theta - 20.0))
    assert delta[k].mean() == pytest.approx(1.0, abs=0.15)
    j = np.argmin(np.abs(theta - 110.0))
    assert abs(delta[j].mean()) < 0.15
    fixed = psf.with_correction(corr)
    t = np.radians(21.0)
    r = np.arange(40, 100)
    lateral = np.linspace(-4, 4, 33)
    R, L = np.meshgrid(r, lateral, indexing="ij")
    prof = fixed(R * np.cos(t) - L * np.sin(t), R * np.sin(t) + L * np.cos(t)).mean(axis=0)
    assert abs(lateral[np.argmax(prof)]) <= 0.5
    _ = warp


def _star_image(psf, shape, x, y, amp, plane=(0.3, 0.02, -0.01), noise=0.002, seed=1, sat_radius=0.0):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(shape)
    img = amp * psf(xx - x, yy - y) + plane[0] + plane[1] * (xx - x) / 100 + plane[2] * (yy - y) / 100
    img = img + rng.normal(0, noise, shape)
    if sat_radius:
        img[np.hypot(xx - x, yy - y) < sat_radius] = np.nan
    return img, np.full(shape, noise)


def test_fit_star_recovers_saturated_star_with_plane_background():
    psf = toy_psf()
    shape = (161, 161)
    x, y, amp = 80.3, 79.6, 500.0
    img, err = _star_image(psf, shape, x, y, amp, sat_radius=4.0)
    usable = np.isfinite(img)
    fit = S.fit_star(img, err, usable, psf, np.eye(2), 80.0, 80.0, r_in=6.0, r_out=75.0)
    assert fit.converged
    assert fit.amplitude == pytest.approx(amp, rel=0.01)
    assert fit.x == pytest.approx(x, abs=0.05) and fit.y == pytest.approx(y, abs=0.05)
    assert fit.background[0] == pytest.approx(0.3, abs=0.005)


def test_subtraction_keeps_a_faint_neighbour_and_invents_nothing():
    psf = toy_psf()
    shape = (161, 161)
    x, y, amp = 80.0, 80.0, 800.0
    img, err = _star_image(psf, shape, x, y, amp, sat_radius=4.0, noise=0.003, seed=3)
    # A faint compact source 30 px away, between the spikes.
    t = np.radians(65.0)
    sx, sy = x + 30 * np.cos(t), y + 30 * np.sin(t)
    flux = 2.0
    yy, xx = np.indices(shape)
    src = flux * np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / 1.5 ** 2) / (2 * np.pi * 1.5 ** 2)
    data = img + src
    usable = np.isfinite(data)
    fit = S.fit_star(data, err, usable, psf, np.eye(2), x, y, r_in=6.0, r_out=75.0)
    model, b = S.render(psf, shape, fit.x, fit.y, fit.amplitude, np.eye(2), 75.0)
    full = np.zeros(shape)
    full[b[0]:b[1], b[2]:b[3]] = model
    b0, bx, by = fit.background
    resid = data - full - (b0 + bx * (xx - x) / 100 + by * (yy - y) / 100)
    measured = S.local_flux(resid, usable, [sx], [sy], 5.0, (9.0, 14.0))[0]
    truth = S.local_flux(src, np.ones(shape, bool), [sx], [sy], 5.0, (9.0, 14.0))[0]
    assert measured == pytest.approx(truth, rel=0.1)
    det = S.detect(np.where(usable, resid, np.nan), usable, rms=np.full(shape, 0.003))
    assert len(det["x"]) >= 1
    idx, _ = S.match([sx], [sy], det["x"], det["y"], 3.0)
    assert idx[0] >= 0
    # Nothing else is detected outside the masked core: the subtraction leaves only noise.
    far = np.hypot(det["x"] - x, det["y"] - y) > 10
    assert np.count_nonzero(far) == 1


def test_detect_finds_sources_and_not_noise():
    rng = np.random.default_rng(7)
    shape = (200, 200)
    img = rng.normal(0, 1.0, shape)
    usable = np.ones(shape, bool)
    assert len(S.detect(img, usable)["x"]) == 0
    yy, xx = np.indices(shape)
    pos = [(50.3, 60.7), (140.0, 120.2), (90.5, 170.1)]
    for px, py in pos:
        img += 400 * np.exp(-0.5 * ((xx - px) ** 2 + (yy - py) ** 2) / 1.6 ** 2) / (2 * np.pi * 1.6 ** 2)
    det = S.detect(img, usable)
    idx, sep = S.match([p[0] for p in pos], [p[1] for p in pos], det["x"], det["y"], 1.0)
    assert np.all(idx >= 0)


def test_weighted_stack_prefers_bright_stars_and_clips_outliers():
    rng = np.random.default_rng(2)
    truth = np.full((5, 5), 1.0)
    cube = np.stack([truth + rng.normal(0, s, truth.shape) for s in (0.01, 0.5, 0.5, 0.5)]).astype(np.float32)
    cube[3, 2, 2] = 50.0  # an unmasked neighbour in one star
    amps = np.array([100.0, 2.0, 2.0, 2.0])
    mean, cnt, sem = S.weighted_stack(cube, amps, np.ones(4))
    assert np.abs(mean - 1.0).max() < 0.05
    assert cnt[2, 2] == 3


def test_sersic_and_point_stamps_add_the_requested_flux_at_subpixel_positions():
    psf = toy_psf()
    kernel = S.point_stamp(psf, 1.0, np.eye(2), size=31)
    assert kernel.sum() == pytest.approx(1.0)
    gal = S.sersic_stamp(5.0, 3.0, 1.0, 0.3, 0.4, kernel)
    assert gal.sum() == pytest.approx(5.0)
    img = np.zeros((100, 100))
    S.add_stamp(img, gal, 40.25, 60.75)
    assert img.sum() == pytest.approx(5.0, rel=1e-3)
    yy, xx = np.indices(img.shape)
    assert (img * xx).sum() / img.sum() == pytest.approx(40.25, abs=0.02)
    assert (img * yy).sum() / img.sum() == pytest.approx(60.75, abs=0.02)


def test_subtraction_radius_grows_with_brightness():
    psf = toy_psf()
    r1, _ = S.subtraction_radius(psf, 10.0, 0.01)
    r2, _ = S.subtraction_radius(psf, 1000.0, 0.01)
    assert r2 > r1


def test_cli_has_spikes_subcommands():
    from roman_psf.__main__ import _parser
    parser = _parser()
    args = parser.parse_args(["spikes", "fit", "--workers", "2"])
    assert args.command == "spikes" and args.spikes_command == "fit"


def test_stack_worker_records_feed_the_stack(monkeypatch):
    """Regression: each stack record carries its mosaic's sky sigma, which stack_records needs.

    Without it a fresh `spikes model` (no cached stack) failed with KeyError.
    """
    from types import SimpleNamespace

    class FakeMosaic:
        def __init__(self, path):
            self.data = np.zeros((200, 200))
            self.usable = np.ones((200, 200), bool)

        def to_canonical(self, reference_pa_v3=None):
            return np.eye(2)

        def sky_sigma(self):
            return 0.25

    fake_psf = SimpleNamespace(with_correction=lambda c: fake_psf)
    fit = SimpleNamespace(x=100.0, y=100.0, amplitude=50.0, background=(0.0, 0.0, 0.0), converged=True,
                          chi2_reduced=1.0)
    monkeypatch.setattr(S, "MosaicData", FakeMosaic)
    monkeypatch.setattr(S.SkyPSF, "load", staticmethod(lambda p: fake_psf))
    monkeypatch.setattr(S, "load_master", lambda p: None)
    monkeypatch.setattr(S, "catalogue_sources", lambda m, md: None)
    monkeypatch.setattr(S, "fit_single", lambda *a, **k: (fit, (0, 0), 3.0, 8.0))
    monkeypatch.setattr(S, "off_spike_source_mask", lambda shape, *a, **k: np.zeros(shape, bool))
    monkeypatch.setattr(S, "neighbour_mask", lambda shape, *a, **k: np.zeros(shape, bool))
    monkeypatch.setattr(S, "normalised_star", lambda *a, **k: np.ones((11, 11), np.float32))
    stars = [{"star_id": f"gaia:{k}", "mag": 12.0 + k, "ra": 0.0, "dec": 0.0, "x": 100.0, "y": 100.0}
             for k in range(3)]
    recs = S._stack_worker(("m.asdf", stars, [], "psf.npz", None, 5, "master.parquet", 0.0))
    assert len(recs) == 3 and all(r["sky_sigma"] == 0.25 for r in recs)
    mean, cnt, sem = S.stack_records(recs)
    assert mean.shape == (11, 11) and np.allclose(mean, 1.0) and np.all(cnt == 3)


def test_merge_core_fills_saturated_centre_and_averages_the_overlap():
    n, k = 21, 7
    wing_mean = np.full((n, n), 2.0)
    wing_cnt = np.full((n, n), 10.0)
    wing_sem = np.full((n, n), 0.1)
    c = n // 2
    wing_mean[c - 1:c + 2, c - 1:c + 2] = np.nan  # saturated in every wing star
    wing_cnt[c - 1:c + 2, c - 1:c + 2] = 0
    core = (np.full((k, k), 4.0), np.full((k, k), 5.0), np.full((k, k), 0.1))
    (mean, cnt, sem), info = S.merge_core((wing_mean, wing_cnt, wing_sem), core)
    assert info == {"core_only_px": 9, "combined_px": k * k - 9}
    assert mean[c, c] == 4.0 and cnt[c, c] == 5  # centre from the core stars alone
    assert np.isclose(mean[c, c + 3], 3.0) and cnt[c, c + 3] == 15  # equal errors: plain mean
    assert np.isclose(sem[c, c + 3], 0.1 / np.sqrt(2))
    assert mean[0, 0] == 2.0 and cnt[0, 0] == 10  # outside the core stack: unchanged


def test_injection_seed_is_stable_across_processes():
    """Regression: the per-star seed must not depend on Python's salted str hash."""
    import os
    import subprocess
    import sys

    code = "from roman_psf.spikes import injection_seed; print(injection_seed('gaia:4854560307279582464', 7))"
    out = set()
    for salt in ("1", "2", "3"):
        env = dict(os.environ, PYTHONHASHSEED=salt)
        out.add(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                               check=True).stdout.strip())
    assert out == {str(S.injection_seed("gaia:4854560307279582464", 7))}
    assert S.injection_seed("gaia:1", 7) != S.injection_seed("gaia:2", 7)


def _trust_rows(star_id, counts):
    """Injection rows: {r_frac: (n_on, n_between)}, every source found with its true flux."""
    rows = []
    for f, (n_on, n_between) in counts.items():
        for sp, n in (("on", n_on), ("between", n_between)):
            rows += [{"star_id": star_id, "star_mag": 12.0, "r_frac": f, "mag": 21.0, "spike": sp,
                      "found_sub": True, "flux_sub": 100.0, "true_flux": 100.0}] * n
    return rows


def test_trust_radius_needs_samples_on_and_between_spikes():
    """Regression: a radius must not pass on between-spike injections alone."""
    blank = [{"mag": 21.0, "found_sub": True}] * 20
    rows = _trust_rows("gaia:1", {0.6: (1, 6), 1.0: (3, 3)}) + _trust_rows("gaia:2", {0.6: (2, 6), 1.0: (3, 3)})
    rule, per_star = S.derive_trust_rule(rows, [], {}, blank, 1e-5)
    trust = {p["star_id"]: p for p in per_star}
    assert trust["gaia:1"]["trust_fraction"] == 1.0  # one on-spike sample at 0.6: inconclusive, mask kept
    assert trust["gaia:1"]["tests"]["0.6"][1]["inconclusive_on"] == 1
    assert trust["gaia:2"]["trust_fraction"] == 0.6
    assert rule["criteria"]["min_sector_samples"] == 2


def test_ownership_mask_partitions_overlapping_mosaics():
    """Union areas: overlapping mosaics split the shared sky by nearest centre, once each."""
    world = lambda x, y: (np.asarray(x) * 0.001, np.asarray(y) * 0.001)  # noqa: E731 (degrees, near the equator)
    everywhere = lambda ra, dec: np.ones(len(ra), bool)  # noqa: E731
    nowhere = lambda ra, dec: np.zeros(len(ra), bool)  # noqa: E731
    shape = (100, 200)
    a = S.ownership_mask(world, shape, (0.05, 0.05), [{"centre": (0.15, 0.05), "covers": everywhere}])
    b_world = lambda x, y: (np.asarray(x) * 0.001 + 0.1, np.asarray(y) * 0.001)  # noqa: E731 (shifted 100 px)
    b = S.ownership_mask(b_world, shape, (0.15, 0.05), [{"centre": (0.05, 0.05), "covers": everywhere}])
    assert a[:, :100].all() and not a[:, 100:].any()
    # B's pixel x is A's pixel x + 100: over the shared sky (A's x 100-199) exactly one of them owns it.
    assert np.all(a[:, 100:] ^ b[:, :100])
    # A neighbour without data there takes nothing.
    assert S.ownership_mask(world, shape, (0.05, 0.05), [{"centre": (0.15, 0.05), "covers": nowhere}]).all()


def test_sparse_injection_groups_use_each_slot_once_with_few_sources():
    from roman_psf.spikes import injection_groups, INJECT, INJECT_SPARSE
    slots = [{"i": k} for k in range(7)]
    dense = injection_groups(slots, INJECT, np.random.default_rng(1))
    assert len(dense) == INJECT["realisations"] and all(len(g) == 7 for g in dense)
    sparse = injection_groups(slots, INJECT_SPARSE, np.random.default_rng(1))
    assert len(sparse) == 4 and all(1 <= len(g) <= 2 for g in sparse)
    used = [s["i"] for g in sparse for s in g]
    assert sorted(set(used)) == list(range(7))
    assert injection_groups([], INJECT_SPARSE, np.random.default_rng(1)) == []


def test_stable_split_is_deterministic_and_partitions():
    from roman_psf.spike_stats import stable_split
    ids = [f"gaia:{k}" for k in range(40)]
    a, b = stable_split(ids)
    assert sorted(a + b) == sorted(ids) and not set(a) & set(b)
    assert (a, b) == stable_split(list(ids))
    assert 8 < len(a) < 32


def test_area_for_rule_releases_cells_outside_every_trust_radius():
    from roman_psf.spike_stats import area_for_rule
    mag = 14.0
    r_old = float(S.old_mask_radius_arcsec(mag) / S.MOSAIC_SCALE_ARCSEC)
    d = (np.arange(100) + 0.5) / 100 * r_old
    n = len(d)
    # Cells 0..n-1 covered by star 0; cell 0 also by star 1 (unfitted: never released).
    geo = {"star_ids": np.array(["a", "b"]), "mag": np.array([mag, mag]), "r_old": np.array([r_old, r_old]),
           "r_in": np.array([0.0, np.inf]), "pair_cell": np.r_[0, np.arange(n)], "pair_star": np.r_[1, np.zeros(n, int)],
           "pair_dist": np.r_[r_old / 2, d].astype(np.float32), "pair_usable": np.ones(n + 1, bool),
           "pair_owned": np.ones(n + 1, bool), "step": 5}
    order = np.lexsort((geo["pair_star"], geo["pair_cell"]))
    for k in ("pair_cell", "pair_star", "pair_dist", "pair_usable", "pair_owned"):
        geo[k] = geo[k][order]
    geo["starts"] = np.flatnonzero(np.r_[True, geo["pair_cell"][1:] != geo["pair_cell"][:-1]])
    rule = {"mag": [10.0, 18.0], "fraction": [0.5, 0.5], "min_px": 10.0, "core_pad_px": 10.0}
    a = area_for_rule(geo, rule)
    expect = np.count_nonzero(d >= 0.5 * r_old)
    assert round(a["new_arcmin2"] / a["to_arcmin2"]) == expect
    assert round(a["old_masked_arcmin2"] / a["to_arcmin2"]) == n
    assert set(a["new_cells_owner"].tolist()) == {0}


def test_confirmed_light_estimate_recovers_the_real_fraction():
    from roman_psf.spike_stats import confirmed_light_estimate, combine_exposures
    rows = []
    targets = []
    rng = np.random.default_rng(3)
    # Real sources are confirmed (S/N 6 in F146 and F213), chance positions are not (S/N ~0).
    def add(key, kind, star, real):
        targets.append({"key": key, "set": kind, "star_id": star, "dtheta_spike": 10.0})
        for band in ("F146", "F213"):
            for e in range(3):
                f = (6.0 if real else 0.0) / np.sqrt(3) + rng.normal(0, 0.2)
                rows.append({"lead": key, "band": band, "status": "ok", "dq_unusable": 0, "flux_njy": f,
                             "flux_err_njy": 1.0})
    for k in range(200):
        add(f"real:{k}", "real", f"s{k % 40}", True)
        add(f"random:{k}", "random", f"s{k % 40}", False)
        add(f"test:{k}", "test", f"s{k % 40}", k < 120)  # 60% real
    est = confirmed_light_estimate(targets, combine_exposures(rows), n_boot=200)
    assert est["rates"]["real"]["rate"] == 1.0 and est["rates"]["random_off_spike"]["rate"] == 0.0
    assert abs(est["confirmed_light"]["test_off_spike"] - 0.6) < 1e-9
    lo, hi = est["confirmed_light_ci95"]["test_off_spike"]
    assert lo <= 0.6 <= hi


def test_held_out_star_with_a_thin_sector_is_inconclusive_not_passing():
    """Regression: a released ring with < 2 on-spike injections must not pass on its other sector."""
    from roman_psf.spike_stats import evaluate_released
    mag = 12.0
    r_old = float(S.old_mask_radius_arcsec(mag) / S.MOSAIC_SCALE_ARCSEC)
    rule = {"mag": [10.0, 14.0], "fraction": [0.8, 0.8], "min_px": 10.0, "core_pad_px": 10.0}
    blanks = [{"star": {"star_id": "blank:1"}, "rows": [{"mag": 21.0, "found_sub": True}] * 20}]

    def star(sid, counts):
        rows = [dict(x, r_px=x["r_frac"] * r_old) for x in _trust_rows(sid, counts)]
        return {"star": {"star_id": sid, "mag": mag}, "rows": rows,
                "area": {"r_old_px": r_old, "r_in": 0.0, "usable_px_by_frac": {"0.8-1.0": 1e5}}}

    stars = [star("gaia:thin", {0.8: (1, 6)}), star("gaia:full", {0.8: (2, 6)}), star("gaia:none", {0.8: (0, 0)})]
    ev = evaluate_released(rule, stars, blanks, [], 1e-5)
    per = {p["star_id"]: p for p in ev["per_star"]}
    assert per["gaia:thin"]["inconclusive"] and per["gaia:thin"]["passes"] is False
    assert per["gaia:thin"]["thin_sectors"] == ["0.8:on"]
    assert per["gaia:none"]["inconclusive"] and per["gaia:none"]["passes"] is False
    assert per["gaia:full"]["passes"] is True and not per["gaia:full"]["inconclusive"]
    assert (ev["n_released_passing"], ev["n_released_inconclusive"], ev["n_released_failing"]) == (1, 2, 0)


def test_transferred_model_is_turned_to_the_destination_roll():
    """Two synthetic fields: the same telescope PSF seen at PA_V3 100 and 118 (spikes 18 deg apart on
    the sky). The source model turned by the roll difference matches the destination's own."""
    from roman_psf.spike_stats import transfer_rotation
    pattern = np.array([20.0, 75.0, 110.0])
    src = toy_psf(tuple(pattern), spike_width=2.0)
    src.provenance["reference_pa_v3"] = 100.0
    dst = toy_psf(tuple(pattern + 18.0), spike_width=2.0)
    dst.provenance["reference_pa_v3"] = 118.0
    delta, check = transfer_rotation(src, dst)
    assert delta == pytest.approx(18.0)
    assert check["mismatch_turned_deg"] < 0.5
    assert check["mismatch_opposite_deg"] > 5 and check["mismatch_unturned_deg"] > 5
    turned = S.RotatedPSF(src, delta)
    t = np.radians(np.arange(0, 360, 0.5))
    for r in (8.0, 40.0, 90.0):
        a, b = turned(r * np.cos(t), r * np.sin(t)), dst(r * np.cos(t), r * np.sin(t))
        assert np.max(np.abs(a - b)) < 0.05 * np.max(b)
        assert np.max(np.abs(src(r * np.cos(t), r * np.sin(t)) - b)) > 0.3 * np.max(b)
    # A turned hybrid (stack + corrected STPSF) is turned whole: its spikes follow the destination too.
    stack = src(*np.meshgrid(np.arange(-30, 31.0), np.arange(-30, 31.0)))
    hyb = S.RotatedPSF(S.EmpiricalPSF(stack, src, (10, 20)), delta)
    a, b = hyb(25 * np.cos(t), 25 * np.sin(t)), dst(25 * np.cos(t), 25 * np.sin(t))
    assert np.max(np.abs(a - b)) < 0.05 * np.max(b)


def test_detector_model_lands_spikes_on_the_true_sky_angles():
    """The detector-dependent inner grid is at the true sky orientation; the mosaic's canonical offsets
    are sky offsets turned by -roll (roll = mosaic mean PA_V3 - reference PA_V3). The wrapped model must
    put the spikes back on the true sky angles, with no second roll turn or roll average."""
    from roman_psf.spike_stats import detector_models
    roll = 1.3
    sky_angles = np.array([20.0, 75.0, 110.0])
    base = toy_psf(tuple(sky_angles - roll))  # WFI07 model in the reference-roll frame
    truth = toy_psf(tuple(sky_angles))  # the PSF as it lies on the sky
    plain, corr = detector_models(base, truth.inner.copy(), roll, None)
    assert corr is None
    plain.set_rolls([-0.5, 0.5])  # must be ignored: the member stamps already hold their rolls
    t = np.radians(np.arange(0, 360, 0.1))
    for r in (12.0, 60.0):  # inner grid, outer grid
        s = np.vstack([r * np.cos(t), r * np.sin(t)])
        d = S.rotation(-roll) @ s  # what md.to_canonical(reference_pa_v3) hands the model
        got, want = plain(d[0], d[1]), truth(s[0], s[1])
        wrong = S.SkyPSF.__call__(base, s[0], s[1]) if r > 30 else truth(*(S.rotation(-roll) @ d))
        err, err_wrong = np.max(np.abs(got - want)), np.max(np.abs(wrong - want))
        assert err < 0.3 * err_wrong, (r, err, err_wrong)
        peaks = np.degrees(t[np.argsort(got)[-3:]])
        assert np.all(np.min(np.abs((peaks[:, None] - np.r_[sky_angles, sky_angles + 180][None]
                                     + 180) % 360 - 180), axis=1) < 0.4)


def test_rotate_correction_moves_spike_directions_only():
    c = {"r_min": 3.0, "theta": [10.0, 355.0], "warp": {"theta": [10.0, 355.0], "r": [5, 50], "delta": [[0, 0], [0, 0]]},
         "spike": {"r": [5, 50], "values": [[1, 1], [1, 1]]}, "between": {"r": [5, 50], "values": [1, 1]}}
    t = S.rotate_correction(c, 7.0)
    assert t["theta"] == [17.0, 2.0] and t["warp"]["theta"] == [17.0, 2.0]
    assert t["spike"] == c["spike"] and c["theta"] == [10.0, 355.0]


def test_light_reference_matching_handles_an_empty_pool():
    """Regression: no master_l3 sources in the new zones must not crash; the fraction is then unavailable."""
    from roman_psf.spike_stats import match_in_log_snr, confirmed_light_estimate
    assert match_in_log_snr([5.0, 8.0], []) == []
    assert match_in_log_snr([5.0, 8.0, 9.0], [7.5, 4.0]) == [1, 0]
    targets = [{"key": f"test:{k}", "set": "test", "star_id": "gaia:1", "dtheta_spike": 10.0} for k in range(5)]
    targets += [{"key": f"random:{k}", "set": "random", "star_id": "gaia:1", "dtheta_spike": 10.0} for k in range(5)]
    combined = {(t["key"], b): {"flux": 1.0, "err": 0.1, "snr": 10.0} for t in targets for b in ("F146", "F213")}
    est = confirmed_light_estimate(targets, combined, n_boot=20, differential=False)
    assert est["rates"]["real"]["n"] == 0
    assert est["confirmed_light"]["test_off_spike"] is None or not np.isfinite(est["confirmed_light"]["test_off_spike"])


def test_held_out_star_fails_when_an_inner_released_ring_fails():
    """Regression: a good outer ring must not hide a failed inner ring (as in derive_trust_rule)."""
    from roman_psf.spike_stats import evaluate_released
    mag = 12.0
    r_old = float(S.old_mask_radius_arcsec(mag) / S.MOSAIC_SCALE_ARCSEC)
    rule = {"mag": [10.0, 14.0], "fraction": [0.6, 0.6], "min_px": 10.0, "core_pad_px": 10.0}
    blanks = [{"star": {"star_id": "blank:1"}, "rows": [{"mag": 21.0, "found_sub": True}] * 20}]
    rows = [dict(x, r_px=x["r_frac"] * r_old) for x in _trust_rows("gaia:1", {0.6: (2, 2), 0.8: (8, 8)})]
    rows = [dict(x) for x in rows]
    for x in rows:
        if x["r_frac"] == 0.6 and x["spike"] == "on":
            x["found_sub"] = False
    star = {"star": {"star_id": "gaia:1", "mag": mag}, "rows": rows,
            "area": {"r_old_px": r_old, "r_in": 0.0, "usable_px_by_frac": {"0.6-0.8": 1e5, "0.8-1.0": 1e5}}}
    ev = evaluate_released(rule, [star], blanks, [], 1e-5)
    p = ev["per_star"][0]
    assert p["released_fractions"] == [0.6, 0.8]
    assert p["completeness_on"] == pytest.approx(0.8)  # pooled 8/10 would pass the 0.8 x blank test
    assert p["rings"]["0.6"]["passes"] is False and p["rings"]["0.8"]["passes"] is True
    assert p["passes"] is False and not p["inconclusive"]
    assert (ev["n_released_passing"], ev["n_released_failing"]) == (0, 1)


def test_overall_confirmed_light_is_unavailable_when_a_populated_class_is_unmeasured():
    """Regression: 100 on-spike detections with no measurement and 10 confirmed off-spike ones must not
    give the off-spike fraction as the overall one."""
    from roman_psf.spike_stats import confirmed_light_estimate
    targets = [{"key": f"test:on{k}", "set": "test", "star_id": "gaia:1", "dtheta_spike": 0.5} for k in range(100)]
    targets += [{"key": f"test:off{k}", "set": "test", "star_id": f"gaia:{k}", "dtheta_spike": 10.0} for k in range(10)]
    targets += [{"key": f"real:{k}", "set": "real", "star_id": f"gaia:{k}", "dtheta_spike": 10.0} for k in range(10)]
    targets += [{"key": f"random:{k}", "set": "random", "star_id": f"gaia:{k}", "dtheta_spike": 10.0} for k in range(10)]
    measured = [t for t in targets if not t["key"].startswith("test:on")]
    combined = {(t["key"], b): {"flux": 0.0 if t["set"] == "random" else 1.0, "err": 0.1,
                                "snr": 0.0 if t["set"] == "random" else 10.0}
                for t in measured for b in ("F146", "F213")}
    est = confirmed_light_estimate(targets, combined, n_boot=50, differential=False)
    assert est["confirmed_light"]["test_off_spike"] == pytest.approx(1.0)
    assert est["confirmed_light"]["test_on_spike"] is None
    assert est["confirmed_light"]["test_all"] is None
    assert est["confirmed_light_ci95"]["test_all"] is None and est["confirmed_light_undefined_draws"]["test_all"] == 50


def test_lead_tests_without_a_legacy_catalogue_select_nothing(tmp_path):
    """Regression: a field with Gaia but no Legacy file must not crash, and must not call anything a lead."""
    work, ext = tmp_path / "work", tmp_path / "ext"
    work.mkdir(), ext.mkdir()
    S._table_write([{"source_id": 1, "ra": 52.0, "dec": -53.0, "ref_epoch": 2016.0, "pmra": 0.0, "pmdec": 0.0,
                     "phot_g_mean_mag": 12.0}], ext / "gaia_dr3.parquet")
    S._table_write([{"source_id": 1, "ra": 52.0, "dec": -53.0, "F158_kron_abmag": 12.0}], tmp_path / "master.parquet")
    base = {"mosaic": "m", "ra": 52.01, "dec": -53.0, "flux": 1e3, "area": 30.0, "err": 1e-3, "owned": True,
            "model_dominated": False, "star_id": "gaia:1"}
    S._table_write([base | {"zone": "new"}, base | {"zone": "blank", "ra": 52.02}], work / "residual_detections.parquet")
    out = S.find_leads(work, tmp_path / "master.parquet", ext)
    cand = out["candidates"]
    assert len(cand["ra"]) == 1 and cand["no_external_1p5"][0]
    assert not cand["ls_covered"].any() and np.isnan(cand["margin_over_ls_depth"]).all()
    assert not cand["unmatched_bright"].any()


def _ridges(angles_at, heights, width=2.5):
    """Image function with ridges at angles_at(r) (deg), Gaussian of `width` px across, falling with radius."""
    def fn(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        r, t = np.hypot(x, y), np.degrees(np.arctan2(y, x))
        out = np.zeros(r.shape)
        for a, h in zip(angles_at(r), heights):
            out += h * np.exp(-0.5 * (np.radians(t - a) * r / width) ** 2)
        return out * (100.0 / r) ** 1.5
    return fn


SPLIT_EDGES = (100, 180, 320, 560, 1000)


def _split(r):
    return np.clip((r - 250.0) / 150.0, 0.0, 1.0) * 1.2  # one ridge, then two 1.2 deg apart


def test_split_spike_is_followed_when_the_other_ridge_is_higher():
    """Regression (field 1061): the stack's and the model's highest ridges differ beyond the split."""
    model = _ridges(lambda r: (60.0 - _split(r) / 2, 60.0 + _split(r) / 2), (1.0, 0.8))
    stack = _ridges(lambda r: (59.6 - _split(r) / 2, 59.6 + _split(r) / 2), (0.8, 1.0))
    delta, score = S.track_spike(stack, model, 60.0, SPLIT_EDGES)
    assert np.allclose(delta, -0.4, atol=0.1), delta
    assert (score > 0.9).all()


def test_spike_that_jumps_between_radial_bins_raises():
    model = _ridges(lambda r: (np.full(r.shape, 60.0),), (1.0,))
    jump = _ridges(lambda r: (np.where(r < 320, 59.8, 61.5),), (1.0,))
    with pytest.raises(ValueError, match="jumps"):
        S.track_spike(jump, model, 60.0, SPLIT_EDGES)
    drift = _ridges(lambda r: (59.8 + 0.4 * np.log2(np.maximum(r, 100.0) / 134.0),), (1.0,))
    delta, _ = S.track_spike(drift, model, 60.0, SPLIT_EDGES)  # a smooth drift is not a jump
    assert delta[-1] - delta[0] > 0.6


def test_bins_without_stack_data_keep_the_previous_angle():
    model = _ridges(lambda r: (np.full(r.shape, 60.0),), (1.0,))
    stack = _ridges(lambda r: (np.full(r.shape, 60.5),), (1.0,))
    delta, score = S.track_spike(lambda x, y: np.where(np.hypot(x, y) < 500, stack(x, y), np.nan), model, 60.0,
                                 SPLIT_EDGES)
    assert np.allclose(delta, 0.5, atol=0.05) and score[-1] == 0.0


def test_product_densities_use_the_products_valid_area():
    """Product counts must be divided by the products' valid area: pixels beyond the model, in fit cores
    or inside another star's trust disc are not searched."""
    from roman_psf import spike_stats as SS
    rule = {"mag": [10.0, 20.0], "fraction": [0.5, 0.5], "min_px": 1.0, "core_pad_px": 1.0}
    shape, usable = (400, 400), np.ones((400, 400), bool)
    usable[:, :20] = False
    star = {"star_id": "gaia:1", "mag": 16.0, "x": 200.0, "y": 200.0}
    r_old = float(S.old_mask_radius_arcsec(16.0) / S.MOSAIC_SCALE_ARCSEC)
    fit = {"star_id": "gaia:1", "fit": {"amplitude": 1.0}, "x_fit": 200.0, "y_fit": 200.0, "r_in": 2.0,
           "r_sub": r_old, "beyond_model": False}
    owned = np.ones(shape, bool)
    new, ring = SS.product_zones(shape, usable, owned, [star], [fit], rule, 1000.0)
    n0 = (new == 0).sum()
    assert n0 == pytest.approx(np.pi * r_old ** 2 * 0.75, rel=0.02)
    assert (ring == 0).sum() == pytest.approx(np.pi * r_old ** 2 * 0.44, rel=0.02)
    # A model that ends inside the old mask makes the outer part of the new zone invalid.
    cut, _ = SS.product_zones(shape, usable, owned, [star], [fit | {"beyond_model": True}], rule, 0.8 * r_old + 5)
    assert 0 < (cut == 0).sum() < n0
    areas = {"stars": {"gaia:1": {"new_px": int((cut == 0).sum()), "ring_px": 1000, "ring_non_master": 2}}}
    det = {"in_master": [False, False, True], "star_id": ["gaia:1"] * 3, "dtheta_spike": [0.5, 9.0, 9.0]}
    d = SS.product_densities(SS.product_density_counts(det, areas))
    scale = (S.MOSAIC_SCALE_ARCSEC / 60.0) ** 2
    assert d["density_new"] == pytest.approx(2 / ((cut == 0).sum() * scale))
    assert d["density_control_products"] == pytest.approx(2 / (1000 * scale))


def test_light_controls_use_the_corrected_spike_directions(tmp_path):
    """Regression: random controls must be placed around the production model's (warped) crest."""
    import json
    from roman_psf.spike_stats import production_model, random_angle
    bare = toy_psf()
    bare.save(tmp_path / "stpsf_f158_wfi07.npz")
    theta = [float(t) for t in bare.spike_angles(r_range=(30, 100))]
    (tmp_path / "correction.json").write_text(json.dumps(
        {"theta": theta, "warp": {"theta": theta, "r": [30.0, 100.0], "delta": [[1.5, 1.5]] * len(theta)}}))
    psf = production_model(tmp_path)
    crest = S.spike_directions(psf, 60.0)
    assert np.allclose(np.sort(crest), np.sort((np.array(theta) + 1.5) % 360.0), atol=1e-6)
    rng = np.random.default_rng(1)
    ang = np.array([random_angle(crest, 0.4, rng) for _ in range(200)])
    x, y = 60.0 * np.cos(ang), 60.0 * np.sin(ang)
    assert S.angle_to_spike(psf, x, y).max() <= 0.4 + 1e-6       # same offsets as the detections they match
    assert S.angle_to_spike(bare, x, y).min() >= 1.5 - 0.4 - 0.2  # the bare STPSF would have misplaced them


def test_field_exposures_follow_the_mosaics_program(tmp_path, monkeypatch):
    """Regression: program 1061 found nothing because the prefix defaulted to program 1060."""
    from types import SimpleNamespace
    from roman_psf import l2vet
    from roman_psf.spike_stats import field_exposures
    seen = []

    def fake(raw, program_prefix="r01060"):
        seen.append(program_prefix)
        return [SimpleNamespace(filter_name="F158")] if program_prefix == "r01061" else []

    monkeypatch.setattr(l2vet, "read_exposures", fake)
    prep = {"infos": [{"name": "r01061_p_v01001001006001_054m53x58y57_f158_coadd.asdf"}]}
    assert len(field_exposures(tmp_path, prep, ("F158",))) == 1 and seen == ["r01061"]
    with pytest.raises(FileNotFoundError, match="r01061"):
        field_exposures(tmp_path, prep, ("F146", "F213"))


def test_writes_are_retried_and_the_last_error_is_kept():
    calls = []

    def flaky(fail):
        calls.append(1)
        if len(calls) <= fail:
            raise OSError(22, "Invalid argument")
        return "written"

    assert S.retry_write(lambda: flaky(2), wait_s=0.0) == "written" and len(calls) == 3
    calls.clear()
    with pytest.raises(OSError, match="Invalid argument"):
        S.retry_write(lambda: flaky(99), wait_s=0.0)
    assert len(calls) == 4


def test_distant_spikes_are_flagged_from_the_models_edge_to_the_limit():
    psf = toy_psf()
    def at(x, y):
        return {"x": x, "y": y, "r_in_px": 100, "r_out_px": 300, "half_width_px": 5}
    turn = S.rotation(20.0)
    star = (-50.0, 150.0)  # outside the image
    m = S.distant_spike_mask((400, 500), [at(*star), at(np.nan, np.nan), at(9000.0, 0.0)], psf, turn, ring_px=60)
    # A pixel is on a spike when its distance from one of the rays is within the half width.
    y, x = np.mgrid[:400, :500]
    r = np.hypot(x - star[0], y - star[1])
    c = np.tensordot(turn, np.array([x - star[0], y - star[1]]), axes=1)
    rays = np.radians(S.spike_directions(psf, 200.0))
    along = np.array([c[0] * np.cos(t) + c[1] * np.sin(t) for t in rays])
    across = np.array([c[1] * np.cos(t) - c[0] * np.sin(t) for t in rays])
    near = np.where(along > 0, np.abs(across), np.inf).min(axis=0)
    assert m[(near < 4.9) & (r > 100.1) & (r < 299.9)].all() and m.sum() > 1000
    assert not m[(near > 5.1) | (r < 99.9) | (r > 300.1)].any()
    assert not S.distant_spike_mask((50, 50), [], psf, turn).any()


def test_sources_cut_by_a_mask_are_marked():
    rng = np.random.default_rng(3)
    y, x = np.mgrid[:200, :200]
    img = rng.normal(0, 1, (200, 200)) + sum(60 * np.exp(-((x - a) ** 2 + (y - b) ** 2) / 8) for a, b in ((50, 60), (101, 140)))
    valid = np.ones(img.shape, bool)
    valid[:, 100:] = False  # cuts the second source in half
    det = S.detect(np.where(valid, img, np.nan), valid)
    whole, cut = (int(np.argmin(np.hypot(det["x"] - a, det["y"] - b))) for a, b in ((50, 60), (99, 140)))
    assert not det["touches_edge"][whole] and det["edge_px"][whole] == pytest.approx(50, abs=1.5)
    assert det["touches_edge"][cut] and det["edge_px"][cut] < 5


def test_very_bright_stars_beyond_the_catalogue_are_included(tmp_path):
    """Regression: the field's Gaia catalogue ends at the mosaics, so a G 7.15 star 1 arcmin outside was missed."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    assert S.stars_outside(tmp_path, []) == []
    n = np.nan
    pq.write_table(pa.table({"source_id": [1, 2], "ra": [50.0, 51.3], "dec": [-37.0, -37.1], "pmra": [n, n], "pmdec": [n, n],
                             "ref_epoch": [2016.0, 2016.0], "phot_g_mean_mag": [7.1, 7.15]}), tmp_path / "gaia_bright_margin.parquet")
    known = {"star_id": "gaia:1", "mag": 7.1, "ra": 50.0, "dec": -37.0}
    out = S.stars_outside(tmp_path, [known])
    assert [(o["star_id"], o["mag"]) for o in out] == [("gaia:2", 7.15)] and out[0]["ra"] == pytest.approx(51.3)
    assert [v["star_id"] for v in S.very_bright_stars({"targets": [known], "outside": out})] == ["gaia:1", "gaia:2"]


def test_distant_spike_bands_follow_the_stars_own_angle():
    """Regression: 1 degree off the mean is 122 px at 7,000 px, so the mean directions missed the spike."""
    psf = toy_psf()
    star = {"x": 400.0, "y": 400.0, "r_in_px": 100, "r_out_px": 380, "half_width_px": 4}
    t = np.radians(S.spike_directions(psf, 350.0)[0] + 3.0)
    at = round(400 + 350 * np.sin(t)), round(400 + 350 * np.cos(t))
    mean = S.distant_spike_mask((801, 801), [star], psf, np.eye(2))
    own = S.distant_spike_mask((801, 801), [star | {"spike_offset_deg": [3.0] * len(S.spike_directions(psf, 350.0))}], psf, np.eye(2))
    assert own[at] and not mean[at]


def test_far_spike_offsets_come_from_any_mosaic_with_a_model_of_the_star(monkeypatch):
    class Models:
        index, mosaic = {"m1|a": 1, "m2|a": 1, "m1|b": 1}, "m9"

        def bind(self, name):
            self.mosaic = name
            return self

        def for_star(self, star):
            return self.mosaic

    monkeypatch.setattr(S, "own_spike_offsets", lambda m: (None, np.array([[0.0, {"m1": 1.0, "m2": 3.0}[m]]])))
    psf = Models()
    assert S.far_spike_offsets(psf, "a") == [2.0] and psf.mosaic == "m9"
    assert S.far_spike_offsets(psf, "c") is None and S.far_spike_offsets(None, "a") is None
    t = {"star_id": "a", "mag": 7.9, "ra": 50.0, "dec": -37.0}
    got = S.very_bright_stars({"targets": [t, t | {"star_id": "c"}]}, psf)
    assert got[0]["spike_offset_deg"] == [2.0] and "spike_offset_deg" not in got[1]


def test_very_bright_stars_include_those_outside_every_mosaic():
    star = {"star_id": "a", "mag": 7.9, "ra": 50.0, "dec": -37.0, "mosaics": []}
    got = S.very_bright_stars({"targets": [star, star | {"star_id": "b", "mag": 8.5}, star | {"star_id": "c", "mag": 9.0}]})
    assert [g["star_id"] for g in got] == ["a", "b"] and "mosaics" not in got[0]
    assert got[0]["r_out_px"] > got[1]["r_out_px"] > got[0]["r_in_px"] == 1560


def test_validation_leaves_out_detections_and_area_on_distant_spikes(tmp_path, monkeypatch):
    """Regression: spike light in the control ring raised the reference density, which loosened the trust rule."""
    import json
    (tmp_path / "fits").mkdir()
    (tmp_path / "fits" / "m.json").write_text(json.dumps({"to_canonical": [[1, 0], [0, 1]]}))
    mask = np.zeros((200, 200), bool)
    mask[:, 100:] = True
    monkeypatch.setattr(S, "distant_spike_mask", lambda *a: mask)
    monkeypatch.setattr(S, "star_pixels", lambda wcs, ra, dec: (np.asarray(ra, float), np.asarray(dec, float)))
    prep = {"targets": [], "infos": [{"name": "m.asdf", "wcs": None, "shape": [200, 200]}]}
    sample = [{"star_id": "g:1", "mosaic": "raw/m.asdf", "x": 100.0, "y": 100.0}]
    res = {"star": {"star_id": "g:1"}, "fp": [{"ra": 50.0, "dec": 60.0}, {"ra": 150.0, "dec": 60.0}],
           "area": {"r_old_px": 50.0, "usable_px_by_frac": {"1.0-1.2": 1000}}}
    got, = S.drop_distant_spikes([res], sample, prep, None, tmp_path)
    assert got["fp"] == [{"ra": 50.0, "dec": 60.0}] and got["fp_dropped_on_distant_spikes"] == 1
    assert got["area"]["usable_px_by_frac"]["1.0-1.2"] == pytest.approx(500, abs=10)
    assert len(res["fp"]) == 2 and res["area"]["usable_px_by_frac"]["1.0-1.2"] == 1000


def test_distant_spikes_leave_the_released_area_and_the_control_ring():
    from roman_psf import spike_stats as SS
    rule = {"mag": [10.0, 20.0], "fraction": [0.5, 0.5], "min_px": 1.0, "core_pad_px": 1.0}
    shape = (400, 400)
    star = {"star_id": "gaia:1", "mag": 16.0, "x": 200.0, "y": 200.0}
    fit = {"star_id": "gaia:1", "fit": {"amplitude": 1.0}, "x_fit": 200.0, "y_fit": 200.0, "r_in": 2.0, "r_sub": 100.0}
    distant = np.zeros(shape, bool)
    distant[:, 195:205] = True
    every = np.ones(shape, bool)
    new0, ring0 = SS.product_zones(shape, every, every, [star], [fit], rule, 1000.0)
    new, ring = SS.product_zones(shape, every, every, [star], [fit], rule, 1000.0, distant)
    assert np.array_equal(new, np.where(distant, -1, new0)) and np.array_equal(ring, np.where(distant, -1, ring0))
    assert (new0[distant] == 0).any() and (ring0[distant] == 0).any()
    geo = {"mag": np.array([16.0]), "r_old": np.array([100.0]), "r_in": np.array([2.0]), "step": 5,
           "pair_cell": np.arange(3), "pair_star": np.zeros(3, int), "pair_dist": np.array([80.0, 80.0, 10.0]),
           "pair_usable": np.ones(3, bool), "pair_owned": np.ones(3, bool), "starts": np.arange(3)}
    one = SS.area_for_rule(geo, rule)
    two = SS.area_for_rule(geo | {"pair_distant_spike": np.array([False, True, False])}, rule)
    assert len(one["new_cells_owner"]) == 2 and len(two["new_cells_owner"]) == 1
    assert one["old_masked_arcmin2"] == two["old_masked_arcmin2"]


def test_spike_light_counts_as_confirmed_light():
    """Why the fraction is not called a purity: a detection that is only spike light, brighter than its
    mirror position in every band, is confirmed."""
    from roman_psf.spike_stats import confirmed_light_estimate
    kinds = {"real": 1.0, "random": 0.0, "test": 1.0}  # the test set is all spike light
    targets = [{"key": f"{k}:{i}", "set": k, "star_id": f"g:{i}", "dtheta_spike": 0.5} for k in kinds for i in range(20)]
    combined = {(t["key"], b): {"flux": kinds[t["set"]], "err": 0.1, "snr": 10 * kinds[t["set"]]}
                for t in targets for b in ("F146", "F213")}
    est = confirmed_light_estimate(targets, combined, n_boot=20, differential=False)
    assert est["confirmed_light"]["test_on_spike"] == 1.0 and "purity" not in est


def test_edge_effect_uses_the_same_cut_for_detections_and_area():
    from roman_psf import spike_stats as SS
    det = {"zone": np.array(["new"] * 4 + ["blank"]), "owned": np.array([1, 1, 1, 0, 1], bool),
           "edge_px": np.array([2.0, 30.0, 40.0, 50.0, 1.0]), "touches_edge": np.array([1, 0, 0, 0, 1], bool),
           "star_id": np.array(["a"] * 5)}
    per = (S.MOSAIC_SCALE_ARCSEC / 60.0) ** -2  # pixels in an arcmin^2
    areas = {"stars": {"a": {"new_px": 2 * per, "ring_px": per, "ring_non_master": 1, "new_px_inner": per, "ring_px_inner": per,
                             "ring_non_master_inner": 1}}}
    e = SS.edge_effect(det, np.array([0, 0, 1, 0, 0], bool), areas)
    assert e["groups"]["within_10_px"] == {"detections": 1, "uncatalogued": 1, "share": 1.0}
    assert e["groups"]["beyond_10_px"] == {"detections": 2, "uncatalogued": 1, "share": 0.5}
    assert e["all"]["ratio"] == pytest.approx(1.0) and e["away_from_edges"]["ratio"] == pytest.approx(1.0)
    assert e["away_from_edges"]["uncatalogued"] == 1 and e["all"]["ratio_ci95"] == pytest.approx([1.0, 1.0])
