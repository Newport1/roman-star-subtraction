import numpy as np

from roman_psf import detpos as D


def row(exp, x, y, band, flux, err=1.0):
    return {"exposure": exp, "x": x, "y": y, "band": band, "flux_njy": flux, "flux_err_njy": err,
            "status": "ok", "dq_unusable": 0}


def test_positions_group_by_detector_and_distance():
    rows = [row("r_0001_wfi16_f158", 100, 100, "F158", 1), row("r_0002_wfi16_f158", 101, 100.5, "F158", 1),
            row("r_0003_wfi16_f146", 102.5, 101, "F146", 1),  # chained within 3 px
            row("r_0004_wfi17_f158", 100, 100, "F158", 1),  # same pixel, other detector
            row("r_0005_wfi16_f158", 300, 100, "F158", 1)]
    assert D.position_groups(rows) == [0, 0, 0, 1, 2]


def test_a_real_source_a_defect_and_a_single_position():
    real = [row(f"r_{i}_wfi16_f158", x, 10, "F158", 5.0) for i, x in enumerate((10, 11, 500, 501))]
    assert D.assess(real)["class"] == "two or more positions"
    hot = [row("r_1_wfi16_f158", 10, 10, "F158", 8.0), row("r_2_wfi16_f158", 10.5, 10, "F158", 8.0),
           row("r_3_wfi16_f158", 500, 10, "F158", 0.1), row("r_4_wfi16_f158", 501, 10, "F158", -0.2)]
    r = D.assess(hot)
    assert r["class"] == "one position, absent at others" and r["absent_at"] == [("WFI16", 500, 10, "F158")]
    assert D.assess(hot[:2])["class"] == "one position only"
    shallow = hot[:2] + [row("r_3_wfi16_f158", 500, 10, "F158", 0.1, err=20.0)]
    assert D.assess(shallow)["class"] == "one position, others too shallow"
    # Error scaling: S/N 4 becomes 2 with errors twice as large.
    faint = [row(f"r_{i}_wfi16_f158", x, 10, "F158", 4.0) for i, x in enumerate((10, 500))]
    assert D.assess(faint)["class"] == "two or more positions"
    assert D.assess(faint, scale={"F158": 2.0})["class"] == "no position reaches the signal level"
    flagged = [dict(r, dq_unusable=1) for r in real]
    assert D.assess(flagged)["class"] is None


def test_error_scale_is_the_robust_snr_scatter():
    rng = np.random.default_rng(0)
    snr = np.r_[rng.normal(0, 2, 4000), rng.normal(0, 1, 4000)]
    band = np.array(["F146"] * 4000 + ["F213"] * 4000)
    s = D.error_scale(snr, band, np.ones(8000, bool))
    assert abs(s["F146"] - 2) < 0.1 and abs(s["F213"] - 1) < 0.05
