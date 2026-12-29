import numpy as np
import pytest

from roman_psf import l2vet as V

LEAD = {"key": "1", "ra": 50.5, "dec": -37.0, "F062_kron_abmag": 21.0, "F158_kron_abmag": 21.0,
        "F146_kron_abmag": np.nan, "F213_kron_abmag": np.nan, "F158_is_extended": "False"}


def _rows(n=10, *, detected=True, flux=1000.0, mags=None, east=None, pixels=None, detectors=None, dq=None,
          footprints=None, depth=26.0):
    """Synthetic per-exposure rows: n exposures alternating F062/F158 over ~4 hours."""
    rows = []
    for k in range(n):
        f = flux if np.isscalar(flux) else flux[k]
        mag = V.AB_NJY - 2.5 * np.log10(f)
        rows.append({
            "lead": "1", "exposure": f"e{k}", "filter": "F062" if k % 2 == 0 else "F158",
            "detector": (detectors or ["WFI01", "WFI02"])[k % len(detectors or ["WFI01", "WFI02"])],
            "mjd": 61354.7 + k * 0.4 / 24, "depth5_ab": depth,
            "detected": detected if np.isscalar(detected) else detected[k],
            "psf_flux_njy": f, "psf_flux_err_njy": f / 200, "snr": 200.0, "mag_ab": mag,
            "kron_mag_ab": (mags[k] if mags is not None else 21.0),
            "d_east_arcsec": (east[k] if east is not None else 0.003 * (-1) ** k), "d_north_arcsec": 0.002 * (-1) ** k,
            "x": (pixels[k][0] if pixels is not None else 100 + 40 * k), "y": (pixels[k][1] if pixels is not None else 200 + 30 * k),
            "footprint_ra": (footprints[k][0] if footprints is not None else 50.5 + 0.0005 * k),
            "footprint_dec": (footprints[k][1] if footprints is not None else -37.0),
            "sep_arcsec": 0.004, "psf_flags": 0, "image_flags": 0, "dq_or": (dq[k] if dq is not None else 0)})
    return rows


def test_steady_dithered_source_is_consistent():
    verdict, detail = V.classify(LEAD, _rows())
    assert verdict == "consistent", detail
    assert detail["n_detected"] == 10


def test_one_detection_among_deep_exposures_is_single_exposure():
    detected = [False] * 10
    detected[3] = True
    verdict, _ = V.classify(LEAD, _rows(detected=detected))
    assert verdict == "single-exposure"


def test_fixed_pixel_under_dithering_is_single_detector():
    pixels = [(512.3, 700.1)] * 10
    verdict, detail = V.classify(LEAD, _rows(pixels=pixels, detectors=["WFI05"]))
    assert verdict == "single-detector"
    assert detail["dither_spread_pixels"] > V.SETTINGS["min_dither_pixels"]


def test_fixed_pixel_without_dithering_is_not_called_a_detector_feature():
    pixels = [(512.3, 700.1)] * 10
    footprints = [(50.5, -37.0)] * 10
    verdict, _ = V.classify(LEAD, _rows(pixels=pixels, detectors=["WFI05"], footprints=footprints))
    assert verdict == "consistent"


def test_flagged_pixels_make_a_detector_defect():
    dq = [V.DQ_BAD & 2048] * 10
    verdict, detail = V.classify(LEAD, _rows(detected=False, dq=dq))
    assert verdict == "single-detector"
    assert "HOT" in detail["why"]


def test_jump_flags_alone_are_not_a_defect():
    verdict, _ = V.classify(LEAD, _rows(dq=[4] * 10))
    assert verdict == "consistent"


def test_linear_drift_is_moving():
    east = np.linspace(-0.25, 0.25, 10)
    verdict, detail = V.classify(LEAD, _rows(east=east))
    assert verdict == "moving", detail
    assert detail["motion_arcsec_over_visit"] == pytest.approx(0.5, abs=0.02)


def test_flux_changes_are_variable():
    flux = np.where(np.arange(10) < 5, 1000.0, 2500.0)
    verdict, detail = V.classify(LEAD, _rows(flux=flux))
    assert verdict == "variable within the visit", detail


def test_coadd_offset_from_exposures_is_a_coadd_artefact():
    verdict, detail = V.classify(LEAD, _rows(mags=[22.2] * 10))
    assert verdict == "coadd-photometry artefact"
    assert detail["coadd_minus_exposure_mag"]["F158"] == pytest.approx(-1.2)


def test_nothing_anywhere_without_coadd_source_is_not_detected():
    lead = {**LEAD, "F062_kron_abmag": np.nan, "F158_kron_abmag": np.nan}
    verdict, _ = V.classify(lead, _rows(detected=False))
    assert verdict == "not detected in exposures"
    assert V.classify(lead, [])[0] == "no coverage"


def test_inside_polygon_respects_edge_margin():
    square = np.array([[50.49, -37.01], [50.51, -37.01], [50.51, -36.99], [50.49, -36.99]])
    assert V.inside_polygon(square, 50.5, -37.0, margin_arcsec=2.0)
    assert not V.inside_polygon(square, 50.5099, -37.0, margin_arcsec=2.0)
    assert not V.inside_polygon(square, 50.52, -37.0)


def test_plan_downloads_keeps_whole_leads_within_budget():
    coverage = {"a": ["x", "y"], "b": ["y", "z"], "c": ["w", "v", "u"]}
    chosen, files, total = V.plan_downloads(["a", "b", "c"], coverage, 3.5, lambda n: 1, priority=lambda k: k)
    assert chosen == ["a", "b"] and files == ["x", "y", "z"] and total == 3


def _synthetic_cal(path, stars, hot=None, shape=(120, 120)):
    import asdf
    from astropy import coordinates as coord
    from astropy import units as u
    from astropy.modeling import models
    from gwcs import coordinate_frames as cf
    from gwcs import wcs as gw

    transform = ((models.Shift(-60) & models.Shift(-60)) | (models.Scale(-0.11 / 3600) & models.Scale(0.11 / 3600))
                 | models.Pix2Sky_TAN() | models.RotateNative2Celestial(50.5, -37.0, 180))
    wcs = gw.WCS([(cf.Frame2D(name="detector", axes_order=(0, 1), unit=(u.pix, u.pix)), transform),
                  (cf.CelestialFrame(reference_frame=coord.ICRS(), name="icrs", unit=(u.deg, u.deg)), None)])
    yy, xx = np.mgrid[: shape[0], : shape[1]].astype(float)
    data = np.full(shape, 0.5)
    for x, y, total in stars:
        sigma = 2.0
        data += total * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
    dq = np.zeros(shape, np.uint32)
    if hot is not None:
        dq[hot[1], hot[0]] = 2048
    roman = {"data": data.astype(np.float32), "err": np.full(shape, 0.05, np.float32), "dq": dq,
             "meta": {"wcs": wcs, "photometry": {"conversion_megajanskys": 1.0, "pixel_area": 1e-15}}}
    asdf.AsdfFile({"roman": roman}).write_to(path)
    return wcs


def test_forced_photometry_on_cal_measures_flux_and_dq(tmp_path):
    path = tmp_path / "x_cal.asdf"
    wcs = _synthetic_cal(path, [(40.0, 50.0, 1000.0)], hot=(80, 70))
    ra1, dec1 = wcs(40.0, 50.0)
    ra2, dec2 = wcs(80.0, 70.0)
    out = V.forced_photometry_cal(path, [{"key": "star", "ra": ra1, "dec": dec1}, {"key": "hot", "ra": ra2, "dec": dec2}])
    star, hot = out
    assert star["status"] == "ok" and star["x"] == pytest.approx(40.0, abs=1e-6)
    enclosed = 1 - np.exp(-(0.2 / 0.11) ** 2 / (2 * 2.0 ** 2))
    assert star["flux_njy"] == pytest.approx(1000.0 * enclosed, rel=0.03)  # to_njy = 1 * 1e-15 * 1e15
    assert star["dq_or"] == 0
    assert hot["dq_or"] & 2048 and hot["dq_flagged_pixels"] == 1
    assert abs(hot["flux_njy"]) < 5 * hot["flux_err_njy"]


def test_exposure_depth_from_faint_errors():
    errors = np.r_[np.full(80, 10.0), np.full(20, 1.0)]
    assert V.exposure_depth(errors) == pytest.approx(V.AB_NJY - 2.5 * np.log10(5 * 1.0), abs=0.2)


def test_saturated_but_detected_everywhere_is_not_a_defect():
    verdict, _ = V.classify(LEAD, _rows(dq=[2 | 2048] * 10))
    assert verdict == "consistent"


def test_rows_with_missing_numbers_do_not_crash_or_hide_variability():
    flux = np.where(np.arange(10) < 5, 1000.0, 2500.0)
    rows = _rows(flux=flux)
    for r in rows[:2]:
        r.update({"psf_flags": np.nan, "image_flags": np.nan, "d_east_arcsec": np.nan})
    verdict, _ = V.classify(LEAD, rows)
    assert verdict == "variable within the visit"

def test_saturated_core_with_do_not_use_is_not_unusable():
    assert V.unusable_dq(1 | 2 | 4) == 0
    assert V.unusable_dq(1 | 4) == 1
    assert V.unusable_dq(2048 | 2) == 2048

def test_lone_red_detection_without_sensitive_exposures_is_not_called_a_cosmic_ray():
    # An F062 dropout: no coadd magnitude in F062, detected once in F158; the F062 exposures are too
    # shallow for it and there is no other deep F158 exposure, so this is insufficient evidence.
    lead = {**LEAD, "F062_kron_abmag": np.nan, "F158_kron_abmag": np.nan}
    rows = _rows(n=6, detected=[False, True, False, False, False, False], flux=500.0)  # 24.65 mag
    for k, r in enumerate(rows):
        r["filter"] = "F158" if k == 1 else "F062"
        r["depth5_ab"] = 26.0 if k == 1 else 22.0
    verdict, detail = V.classify(lead, rows)
    assert verdict == "insufficient evidence", detail
    assert detail["n_should_have_detected"] == 0
    # The same lone detection with three other deep F158 exposures that miss it is rejected.
    for r in rows[2:5]:
        r["filter"], r["depth5_ab"] = "F158", 27.0
    verdict, detail = V.classify(lead, rows)
    assert verdict == "single-exposure" and detail["n_should_have_detected"] == 3


def test_image_stage_is_used_only_when_it_covers_every_exposure():
    catalogue = _rows()
    image = [{**r, "forced_status": "ok"} for r in catalogue]
    verdict, detail, stage = V.image_stage_verdict(LEAD, catalogue, image)
    assert (verdict, stage) == ("consistent", "image")
    # One exposure's _cal file failed to download: the catalogue verdict stands and the gap is stated.
    image[4]["forced_status"] = "missing _cal file"
    image[4]["detected"] = False
    _, detail, stage = V.image_stage_verdict(LEAD, catalogue, image)
    assert stage.startswith("catalogue (image stage incomplete: 1 of 10")
    assert detail["image_stage_missing_exposures"] == 1
    # An exposure with no image row at all is a gap too.
    complete = [{**r, "forced_status": "ok"} for r in catalogue]
    _, _, stage = V.image_stage_verdict(LEAD, catalogue, complete[:-1])
    assert stage.startswith("catalogue (image stage incomplete: 1 of 10")
    # A position off the _cal image is left out rather than counted as a non-detection.
    image = [{**r, "forced_status": "ok"} for r in catalogue]
    image[0].update(forced_status="off image", detected=False)
    verdict, detail, stage = V.image_stage_verdict(LEAD, catalogue, image)
    assert stage == "image" and detail["n_covering"] == 9 and detail["n_off_cal_image"] == 1
    # A position off every _cal image leaves the catalogue verdict in place.
    off = [{**r, "forced_status": "off image", "detected": False} for r in catalogue]
    verdict, _, stage = V.image_stage_verdict(LEAD, catalogue, off)
    assert verdict == "consistent" and stage.startswith("catalogue (image stage: position off")


def test_image_stage_magnitudes_come_from_the_forced_flux():
    r = {**_rows(n=1)[0], "mag_ab": 15.0, "zp_corr": 0.1}  # a stale catalogue magnitude
    f = {"status": "ok", "flux_njy": 2000.0, "flux_err_njy": 20.0, "snr": 100.0, "dq_or": 0, "dq_flagged_pixels": 0}
    row = V.merge_forced(r, f)
    flux = 2000.0  # the catalogue-Kron zero-point tie is not applied to calibrated pixel fluxes
    assert row["psf_flux_njy"] == pytest.approx(flux)
    assert row["mag_ab"] == pytest.approx(V.AB_NJY - 2.5 * np.log10(flux))
    assert row["catalogue_mag_ab"] == 15.0 and row["detected"] == "True"
    lost = V.merge_forced(r, {"status": "off image"})
    assert np.isnan(lost["mag_ab"]) and lost["catalogue_mag_ab"] == 15.0 and lost["detected"] == "False"


def test_saturation_exception_is_applied_per_pixel():
    # Saturated core: SATURATED|DO_NOT_USE on the same pixels is not a defect.
    assert int(np.bitwise_or.reduce(V.unusable_dq_pixels([3, 3, 0]))) == 0
    # DO_NOT_USE on an unsaturated pixel stays a defect even when another pixel is saturated; the old
    # aperture-level rule (OR first, then the exception) hid it.
    pixels = [2, 1, 0]
    assert V.unusable_dq(int(np.bitwise_or.reduce(pixels))) == 0
    assert int(np.bitwise_or.reduce(V.unusable_dq_pixels(pixels))) == 1
    # A HOT pixel next to a saturated one is kept.
    assert int(np.bitwise_or.reduce(V.unusable_dq_pixels([3, 2048]))) == 2048
    # The forced photometry reports the per-pixel aggregate and merge_forced uses it for detection.
    r = _rows(n=1)[0]
    f = {"status": "ok", "flux_njy": 2000.0, "flux_err_njy": 20.0, "snr": 100.0, "dq_or": 3,
         "dq_unusable": 1, "dq_flagged_pixels": 2}
    row = V.merge_forced(r, f)
    assert row["detected"] == "False" and row["dq_unusable"] == 1
    assert V.row_unusable(row) == 1 and V.row_unusable({"dq_or": 3}) == 0


def test_forced_detections_without_catalogue_match_count_for_variability():
    flux = [1000.0, 1000.0, 2000.0, 2000.0, 1000.0, 1000.0, 2000.0, 2000.0, 1000.0, 1000.0]
    rows = _rows(flux=flux)
    for r in rows:  # forced photometry only: no catalogue astrometry
        r["d_east_arcsec"] = r["d_north_arcsec"] = np.nan
        r["mag_ab"] = V.AB_NJY - 2.5 * np.log10(r["psf_flux_njy"])
    verdict, detail = V.classify(LEAD, rows)
    assert verdict == "variable within the visit", detail
    assert detail["n_clean_detections"] == 0 and detail["n_photometric_detections"] == 10


def test_forced_photometry_centroid_tracks_an_offset_source(tmp_path):
    path = tmp_path / "y_cal.asdf"
    wcs = _synthetic_cal(path, [(41.0, 50.0, 1000.0)])
    ra, dec = wcs(40.0, 50.0)  # target one pixel (0.11") from the star; x grows to the west here
    (star,) = V.forced_photometry_cal(path, [{"key": "s", "ra": ra, "dec": dec}])
    assert star["centroid_d_east_arcsec"] == pytest.approx(-0.11, abs=0.02)
    assert star["centroid_d_north_arcsec"] == pytest.approx(0.0, abs=0.02)
    row = V.merge_forced({**_rows(n=1)[0], "astrom_east_corr": "0.01", "astrom_north_corr": ""}, star)
    assert row["forced_d_east_arcsec"] == pytest.approx(-0.12, abs=0.02)


def test_forced_photometry_without_background_is_not_a_measurement(tmp_path):
    import asdf

    path = tmp_path / "z_cal.asdf"
    wcs = _synthetic_cal(path, [(60.0, 60.0, 1000.0)])
    with asdf.open(path) as af:
        tree = {"roman": {k: (np.array(v) if k != "meta" else v) for k, v in af["roman"].items()}}
    yy, xx = np.mgrid[:120, :120]
    r = np.hypot(xx - 60, yy - 60)
    tree["roman"]["data"][(r > 20) & (r < 27)] = np.nan  # the whole annulus is missing
    asdf.AsdfFile(tree).write_to(tmp_path / "z2_cal.asdf")
    ra, dec = wcs(60.0, 60.0)
    (out,) = V.forced_photometry_cal(tmp_path / "z2_cal.asdf", [{"key": "s", "ra": ra, "dec": dec}])
    assert out["status"] == "no background"
    row = V.merge_forced(_rows(n=1)[0], out)
    _, _, stage = V.image_stage_verdict(LEAD, _rows(n=1), [row])
    assert stage.startswith("catalogue (image stage incomplete")


def test_image_stage_uses_forced_centroids_and_needs_variation_on_two_detectors():
    # The catalogue match jumps 0.6" (a neighbour) but the forced centroid is steady: not moving.
    rows = _rows(n=12, east=[0.0, 0.6] * 6, detectors=["WFI01", "WFI02", "WFI03"])
    for r in rows:
        r.update({"forced_status": "ok", "forced_d_east_arcsec": 0.002, "forced_d_north_arcsec": -0.001})
    verdict, detail = V.classify(LEAD, rows)
    assert verdict == "consistent" and detail["motion_from"] == "forced centroid"
    # F158 doubles on one detector only: a detector effect, not variability.
    flux = [1000.0] * 12
    for k in (1, 5):  # F158 exposures on WFI01
        flux[k] = 2000.0
    rows = _rows(n=12, flux=flux, detectors=["WFI01", "WFI01", "WFI02", "WFI02"])
    for r in rows:
        r.update({"forced_status": "ok", "forced_d_east_arcsec": 0.0, "forced_d_north_arcsec": 0.0})
    verdict, detail = V.classify(LEAD, rows)
    assert verdict == "consistent" and "varies only within WFI01" in detail["why"], detail


def test_plan_subset_full_leads_and_over_budget_leads_keep_files_on_disk():
    rows = [{"lead": lead, "filter": "F213", "mjd": str(61354.7 + k / 24), "exposure": f"{lead}-{k}"}
            for lead in ("a", "b") for k in range(10)]
    have = {"b-0", "b-1"}
    planned, chosen, total = V.plan_subset(rows, ["a", "b"], 3, have, lambda n: 0 if n in have else 1, 10, full={"a"})
    assert planned == ["a", "b"] and {f"a-{k}" for k in range(10)} <= chosen and total == 10
    assert {n for n in chosen if n.startswith("b")} == have  # b's new files would exceed the budget


def test_kron_comparison_ignores_neighbours_matched_in_the_tracking_radius():
    # Forced photometry detects the lead in every exposure, but the exposure catalogues matched a 1.5"
    # neighbour 2 mag brighter: its Kron magnitude must not make the lead a coadd artefact.
    rows = _rows(mags=[19.0] * 10)
    for r in rows:
        r.update({"sep_arcsec": 1.5, "forced_status": "ok", "forced_d_east_arcsec": 0.0, "forced_d_north_arcsec": 0.0})
    verdict, detail = V.classify(LEAD, rows)
    assert verdict == "consistent" and detail["coadd_minus_exposure_mag"] == {}, detail


def test_saturated_centroids_are_left_out_of_the_motion_fit():
    from roman_psf import candidates as C

    rows = _rows(n=12, detectors=["WFI01"])
    for k, r in enumerate(rows):
        r.update({"forced_status": "ok", "forced_d_north_arcsec": 0.0, "dq_unusable": 0,
                  "forced_d_east_arcsec": 0.5 * k if k >= 8 else 0.0, "dq_or": 3 if k >= 8 else 0})
    m = C.motion(rows)
    assert m["n"] == 8 and not m["moving"]

def test_cal_cutout_product_keeps_planes_wcs_and_digest(tmp_path):
    import asdf
    from roman_psf import candidates as C
    from roman_psf.catalogs import file_sha256

    path = tmp_path / "w_cal.asdf"
    wcs = _synthetic_cal(path, [(60.0, 60.0, 1000.0)])
    ra, dec = wcs(60.0, 60.0)
    pixels, prov = C.cal_cutout(path, ra, dec, tmp_path / "cut.asdf", size=21, digests={path.name: file_sha256(path)})
    assert pixels.shape == (20, 20) and prov["source_mosaic_sha256_source"] == "receipt"
    with asdf.open(tmp_path / "cut.asdf") as af:
        assert {"data", "err", "dq"} <= set(af["planes_present"])
        x, y = af["wcs"].invert(ra, dec)
        assert abs(float(x) - prov["target_pixel_in_cutout"][0]) < 0.01


def test_unreliable_zero_point_ties_are_recorded_not_applied():
    ref_mag = np.array([20.0, 20.5, 21.0, 21.5, 22.0])
    for offsets, applied in (([0.05, 0.04, 0.06, 0.05, 0.05], True), ([-0.9, -0.95, -0.85, -0.9, -0.92], False),
                             ([0.0, 0.5, -0.4, 0.3, -0.2], False)):
        n = len(ref_mag)
        cat = {"is_extended": np.zeros(n, bool), "psf_flags": np.zeros(n, int), "image_flags": np.zeros(n, int)}
        ra = 50.5 + np.arange(n) * 3e-3
        dec = np.full(n, -37.0)
        dx, dy = (ra - 50.5) * np.cos(np.radians(37.0)) * 3600 + 2.0, np.zeros(n)
        reference = {"ra": ra, "dec": dec, "F213_kron_abmag": ref_mag}
        out = V.local_calibration(cat, ra, dec, ref_mag + np.array(offsets), dx, dy, reference, "F213")
        assert ("zp_corr" in out) is applied and ("zp_corr_rejected" in out) is (not applied), out

def test_kron_offset_is_not_judged_near_the_exposure_limit():
    # F062 at 26.3 in exposures 5-sigma deep to 26.0: only upward fluctuations are detected.
    lead = {**LEAD, "F062_kron_abmag": 26.3}
    rows = _rows(mags=[25.5, 21.0] * 5, depth=26.0)  # F062 rows biased bright, F158 rows match the coadd
    verdict, detail = V.classify(lead, rows)
    assert "F062" not in detail["coadd_minus_exposure_mag"] and verdict != "coadd-photometry artefact"


def test_pixel_spread_uses_forced_centroids_not_a_neighbours_catalogue_position():
    # forced-only detections carry the x/y of a fixed neighbour from the tracking radius
    rows = [{"detector": "WFI01", "forced_status": "ok", "x": "100.0", "y": "200.0",
             "forced_x": 300.0 + 40.0 * k, "forced_y": 500.0 - 25.0 * k} for k in range(3)]
    spread, _ = V.pixel_spread(rows)
    assert spread == pytest.approx(np.hypot(80.0, 50.0))
    # catalogue-stage rows (no forced measurement) still use the catalogue position
    cat = [{"detector": "WFI01", "x": str(100.0 + 10.0 * k), "y": "200.0"} for k in range(3)]
    assert V.pixel_spread(cat)[0] == pytest.approx(20.0)
