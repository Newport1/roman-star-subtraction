import numpy as np
import pytest

from roman_psf import blindlook as B


def test_controls_are_matched_in_brightness_and_split_on_and_off_spikes():
    rng = np.random.default_rng(1)
    light = {"set": np.array(["real"] * 40 + ["random"] * 30 + ["test"] * 5),
             "dtheta_spike": np.r_[np.zeros(40), np.full(10, 1.0), np.full(10, 2.5), np.full(10, 9.0), np.zeros(5)]}
    real_mags = np.r_[np.linspace(20, 28, 40), np.full(35, np.nan)]
    picked, notes = B.draw_controls(np.linspace(22, 26, 50), real_mags, light, rng,
                                    {"catalogued": 5, "empty_off_spike": 20, "empty_on_spike": 4})
    mags = real_mags[picked["catalogued"]]
    assert len(mags) == 5 and len(set(picked["catalogued"])) == 5
    assert (np.sort(mags) == mags[np.argsort(mags)]).all() and mags.min() < 23.5 and mags.max() > 24.5
    assert set(picked["empty_on_spike"]) <= set(range(40, 50))
    assert set(picked["empty_off_spike"]) == set(range(60, 70))  # 2.5 deg is neither on nor off
    assert notes == ["empty_off_spike: only 10 candidates"]


def test_every_batch_gets_its_share_of_each_kind():
    kinds = ["test"] * 293 + ["catalogued"] * 20 + ["empty_off_spike"] * 20 + ["empty_on_spike"] * 20
    batch, n = B.batches(kinds, np.random.default_rng(2))
    assert n == 7
    for b in range(n):
        got = [k for k, q in zip(kinds, batch) if q == b]
        assert 49 <= len(got) <= 52 and sum(k == "catalogued" for k in got) in (2, 3, 4)
    c = B.codes(400, np.random.default_rng(3))
    assert len(set(c)) == 400 and all(len(x) == 6 and x.isalpha() for x in c)


def test_answers_are_read_as_written():
    text = """Here you go:
abcdef, distinct faint source, 3, round blob
`ghijkl`, Galaxy or part of one, 2, arm, faint, odd shape
mnopqr, alien, 3, ?
abcdef, unclear, 1, duplicate
zzzzzz, spike residual, 2, not in the set
stuvwx; nothing at the centre; 3"""
    got, problems = B.parse_answers(text, {"abcdef", "ghijkl", "mnopqr", "stuvwx"})
    assert got["abcdef"] == {"class": "distinct faint source", "confidence": 3, "reason": "round blob"}
    assert got["ghijkl"]["class"] == "galaxy or part of one" and got["ghijkl"]["reason"] == "arm, faint, odd shape"
    assert got["stuvwx"]["class"] == "nothing at the centre" and set(got) == {"abcdef", "ghijkl", "stuvwx"}
    assert len(problems) == 4


def test_kappa_majority_and_the_fixed_decision():
    assert B.kappa("aabb", "aabb") == 1.0 and B.kappa("aabb", "abab") == pytest.approx(0.0)
    real, spike = "galaxy or part of one", "spike residual"
    assert B.majority({"first": real, "blind": spike, "third": real})
    assert not B.majority({"first": real, "blind": spike, "third": "unclear"})
    assert B.majority({"first": real, "blind": real})
    rows = [{"star_id": s, "first": real, "blind": real} for s in "abcd"] + [{"star_id": "e", "first": real, "blind": spike}]
    r = B.by_star(rows, lambda rs: np.mean([B.is_real(x["blind"]) for x in rs]), n_boot=200)
    assert r["value"] == 0.8 and r["ci95"][0] <= 0.8 <= r["ci95"][1]
    ctrl = [{"kind": "catalogued", "blind": real}] * 9 + [{"kind": "catalogued", "blind": spike}] + \
           [{"kind": "empty_off_spike", "blind": "nothing at the centre"}] * 10 + [{"kind": "empty_on_spike", "blind": real}] * 3
    e = B.control_errors(ctrl)
    assert e["catalogued"]["share"] == 0.1 and e["empty_all"]["share"] == pytest.approx(3 / 13)
    assert B.verdict(e, {"value": 0.8}, 0.9).startswith("failed")
    e["empty_all"]["share"] = 0.1
    assert B.verdict(e, {"value": 0.8}, 0.9).startswith("keep")
    assert B.verdict(e, {"value": 0.6}, 0.9).startswith("replace") and B.verdict(e, {"value": 0.8}, 0.5).startswith("replace")


def test_instructions_name_every_class_and_nothing_about_the_item():
    text = B.instructions(50)
    assert all(k in text for k in B.CLASSES) and "50 images" in text
    assert not any(w in text.lower() for w in ("control", "first label", "catalogued", "master"))


def test_cut_keeps_its_size_and_centre_off_the_image():
    im = np.arange(100.0).reshape(10, 10)
    inside = B._cut(im, 5, 5, 2)
    assert inside.shape == (5, 5) and inside[2, 2] == 55 and np.isfinite(inside).all()
    for x, y in ((-1, 5), (5, -2), (11, 5), (5, 10), (-3, -3), (30, 30)):
        w = B._cut(im, x, y, 2)
        assert w.shape == (5, 5)
        for j in range(5):
            for i in range(5):
                yy, xx = y - 2 + j, x - 2 + i
                want = im[yy, xx] if 0 <= yy < 10 and 0 <= xx < 10 else np.nan
                assert (np.isnan(w[j, i]) and np.isnan(want)) or w[j, i] == want
    assert np.isnan(B._cut(im, 30, 30, 2)).all() and B._cut(im, -1, 5, 2)[2, 3] == 50


def test_a_disputed_detection_without_a_third_look_decides_nothing():
    real, spike = "galaxy or part of one", "spike residual"
    assert B.majority({"first": real, "blind": spike}) is None
    assert B.majority({"first": real, "blind": spike, "third": ""}) is None
    assert B.majority({"first": spike, "blind": spike}) is False


def test_score_withholds_the_share_while_a_third_look_is_missing(tmp_path):
    import argparse
    import json
    (tmp_path / "v.csv").write_text("key,id,star_id,class\nt:1,1,s1,galaxy or part of one\nt:2,2,s2,spike residual\n"
                                    "t:3,3,s3,distinct faint source\n", encoding="utf-8")
    items = {"aaaaaa": {"kind": "test", "key": "t:1", "folder": "batch_01"},
             "bbbbbb": {"kind": "test", "key": "t:2", "folder": "batch_01"},
             "cccccc": {"kind": "test", "key": "t:3", "folder": "batch_01"},
             "dddddd": {"kind": "catalogued", "key": "real:9", "folder": "batch_01"}}
    (tmp_path / "key.json").write_text(json.dumps({"items": items}))
    ans = tmp_path / "answers"
    ans.mkdir()
    (ans / "batch_01.txt").write_text("aaaaaa, spike residual, 2, x\nbbbbbb, spike residual, 2, x\n"
                                      "cccccc, distinct faint source, 3, x\ndddddd, distinct faint source, 3, x\n")
    args = argparse.Namespace(key=tmp_path / "key.json", vetting=tmp_path / "v.csv", answers=ans,
                              third_key=tmp_path / "none.json", report=tmp_path / "out.json")
    B.score(args)
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["third_look_missing"] == ["1"] and out["revised_real_share"] is None
    assert out["verdict"].startswith("incomplete")


def _score(tmp_path, answers):
    import argparse
    import json
    (tmp_path / "v.csv").write_text("key,id,star_id,class\nt:1,1,s1,galaxy or part of one\nt:2,2,s2,spike residual\n",
                                    encoding="utf-8")
    items = {"aaaaaa": {"kind": "test", "key": "t:1", "folder": "batch_01"},
             "bbbbbb": {"kind": "test", "key": "t:2", "folder": "batch_01"},
             "dddddd": {"kind": "catalogued", "key": "real:9", "folder": "batch_01"},
             "eeeeee": {"kind": "empty_off_spike", "key": "random:8", "folder": "batch_01"}}
    (tmp_path / "key.json").write_text(json.dumps({"items": items}))
    ans = tmp_path / "answers"
    ans.mkdir(exist_ok=True)
    (ans / "batch_01.txt").write_text(answers)
    B.score(argparse.Namespace(key=tmp_path / "key.json", vetting=tmp_path / "v.csv", answers=ans,
                               third_key=tmp_path / "none.json", report=tmp_path / "out.json"))
    return json.loads((tmp_path / "out.json").read_text())


def test_score_withholds_the_share_while_a_detection_has_no_blind_answer(tmp_path):
    out = _score(tmp_path, "aaaaaa, galaxy or part of one, 2, x\nbbbbbb, spike residul, 2, typo\n"
                           "dddddd, distinct faint source, 3, x\neeeeee, nothing at the centre, 3, x\n")
    assert out["blind_answer_missing"] == ["2"] and out["revised_real_share"] is None
    assert out["verdict"].startswith("incomplete") and "blind answer" in out["verdict"]


def test_a_missing_control_does_not_block_the_verdict(tmp_path):
    out = _score(tmp_path, "aaaaaa, galaxy or part of one, 2, x\nbbbbbb, spike residual, 2, x\n"
                           "dddddd, distinct faint source, 3, x\n")
    assert out["answered"]["missing"] == ["eeeeee"] and out["blind_answer_missing"] == []
    assert out["revised_real_share"]["value"] == 0.5 and not out["verdict"].startswith("incomplete")
