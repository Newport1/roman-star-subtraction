import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from roman_psf import catalogs as C

ARCSEC = 1 / 3600
OUT_OF_CORE = 1 << C.SKYCELL_OVERLAP_BIT


def write_catalog(path, ra, dec, *, x=None, core=None, flux=None, drop=()):
    n = len(ra)
    x = np.full(n, 2500.0) if x is None else np.asarray(x, dtype=float)
    core = np.ones(n, dtype=bool) if core is None else np.asarray(core)
    flux = np.full(n, 1000.0) if flux is None else np.asarray(flux, dtype=float)
    columns = {}
    for name in C.BAND_COLUMNS:
        if name in ("ra", "dec"):
            columns[name] = np.asarray(ra if name == "ra" else dec, dtype=float)
        elif name == "x_centroid":
            columns[name] = x.astype(np.float32)
        elif name == "y_centroid":
            columns[name] = np.full(n, 2500.0, dtype=np.float32)
        elif name == "flagged_spatial_id":
            columns[name] = np.where(core, 0, OUT_OF_CORE).astype(np.int64)
        elif name in ("label", "warning_flags", "image_flags", "psf_flags"):
            columns[name] = np.arange(n, dtype=np.int32) if name == "label" else np.zeros(n, dtype=np.int32)
        elif name == "is_extended":
            columns[name] = np.zeros(n, dtype=bool)
        elif name.endswith("_flux"):
            columns[name] = flux.astype(np.float32)
        elif name.endswith("_flux_err"):
            columns[name] = (flux / 100).astype(np.float32)
        else:
            columns[name] = np.ones(n, dtype=np.float32)
    for name in drop:
        columns.pop(name)
    pq.write_table(pa.table(columns), path)


def test_ab_magnitudes_from_nanojansky():
    mag, err = C.ab_mag([3631e9, 1.0, -5.0], [3631e7, 0.1, 1.0])
    assert mag[0] == pytest.approx(0.0, abs=1e-4)  # 31.4 is the AB nJy zeropoint to 4 decimals
    assert mag[1] == pytest.approx(31.4)
    assert np.isnan(mag[2]) and np.isnan(err[2])
    assert err[0] == pytest.approx(2.5 / np.log(10) * 0.01)


def test_dedupe_keeps_core_detection_and_leaves_same_tile_neighbours(tmp_path):
    ra0, dec0 = 50.7, -37.2
    # Tile A: source 1 (out of core, near edge), plus a close neighbour 0.12" away in the same tile.
    write_catalog(tmp_path / "r01060_p_a_f158_cat.parquet", [ra0, ra0], [dec0, dec0 + 0.12 * ARCSEC],
                  x=[10, 12], core=[False, False])
    # Tile B: the same source 1 again, 0.05" away, inside the core.
    write_catalog(tmp_path / "r01060_p_b_f158_cat.parquet", [ra0], [dec0 + 0.05 * ARCSEC], x=[2400], core=[True])

    catalog = C.read_band(tmp_path, "F158")
    chosen, copies = C.deduplicate(catalog, 0.1)
    table = C.band_table(catalog, chosen, copies)
    assert len(chosen) == 2
    kept = dict(zip(table["tile"], table["n_copies"]))
    assert kept == {"r01060_p_b_f158": 2, "r01060_p_a_f158": 1}
    assert table["in_core"].tolist().count(True) == 1


def test_band_merge_matches_mutually_and_appends_unmatched_sources():
    ref = {"ra": np.array([50.0, 50.01]), "dec": np.array([-37.0, -37.0]),
           "aper04_mag": np.array([20.0, 21.0]), "aper04_mag_err": np.array([0.01, 0.02])}
    other = {"ra": np.array([50.0 + 0.05 * ARCSEC, 50.02]), "dec": np.array([-37.0, -37.0]),
             "aper04_mag": np.array([19.5, 22.0]), "aper04_mag_err": np.array([0.01, 0.03])}
    master = C.merge_bands({"F158": ref, "F213": other}, 0.2)
    assert len(master["ra"]) == 3
    assert master["detected_F213"].tolist() == [True, False, True]
    assert master["detected_F158"].tolist() == [True, True, False]
    assert master["position_band"].tolist() == ["F158", "F158", "F213"]
    assert master["F213_sep"][0] == pytest.approx(0.05 * np.cos(np.radians(37)), rel=1e-3)
    assert master["n_bands"].tolist() == [2, 1, 1]
    master = C.add_colours(master, ("F158", "F213"))
    assert master["F158_F213"][0] == pytest.approx(0.5)
    assert master["F158_F213_err"][0] == pytest.approx(np.hypot(0.01, 0.01))
    assert np.isnan(master["F158_F213"][1])


def test_build_master_records_inputs_missing_columns_and_counts(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_catalog(raw / "r01060_p_a_f158_cat.parquet", [50.0, 50.001], [-37.0, -37.0])
    write_catalog(raw / "r01060_p_a_f213_cat.parquet", [50.0], [-37.0], flux=[2000.0],
                  drop=("psf_flux", "psf_flux_err", "aper04_flux", "aper04_flux_err"))
    receipt = tmp_path / "receipts.json"
    receipt.write_text(json.dumps({"schema_version": 1, "files": [
        {"filename": "r01060_p_a_f158_cat.parquet", "sha256": C.file_sha256(raw / "r01060_p_a_f158_cat.parquet")}]}),
        encoding="utf-8")

    master, manifest = C.build_master(raw, tmp_path / "out", receipts=[receipt], bands=("F158", "F213"), log=None)
    assert manifest["rows"] == 2
    assert manifest["bands"]["F158"]["unique_sources"] == 2
    by_name = {entry["filename"]: entry for entry in manifest["inputs"]}
    assert by_name["r01060_p_a_f158_cat.parquet"]["sha256"] == C.file_sha256(raw / "r01060_p_a_f158_cat.parquet")
    assert by_name["r01060_p_a_f158_cat.parquet"]["sha256_source"] == "receipt"
    assert by_name["r01060_p_a_f213_cat.parquet"]["sha256"] == C.file_sha256(raw / "r01060_p_a_f213_cat.parquet")
    assert by_name["r01060_p_a_f213_cat.parquet"]["sha256_source"] == "computed"
    assert "psf_flux" in by_name["r01060_p_a_f213_cat.parquet"]["missing_columns"]
    table = pq.read_table(tmp_path / "out" / "master_l3.parquet")
    assert table.num_rows == 2
    assert table["source_id"].to_pylist() == [1, 2]
    assert np.isnan(table["F213_psf_mag"].to_numpy()[0])
    assert table["F213_kron_flux"].to_numpy()[0] == pytest.approx(2000.0)


def _two_band_raw(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_catalog(raw / "r01060_p_a_f158_cat.parquet", [50.0, 50.001], [-37.0, -37.0])
    write_catalog(raw / "r01060_p_a_f213_cat.parquet", [50.0], [-37.0], flux=[2000.0])
    return raw


def test_default_build_records_a_digest_for_every_input(tmp_path):
    raw = _two_band_raw(tmp_path)
    _, manifest = C.build_master(raw, tmp_path / "out", bands=("F158", "F213"), log=None)
    assert len(manifest["inputs"]) == 2
    for entry in manifest["inputs"]:
        assert entry["sha256"] == C.file_sha256(raw / entry["filename"])
        assert entry["sha256_source"] == "computed"


def test_receipt_mismatch_raises_and_refresh_keeps_output(tmp_path):
    raw = _two_band_raw(tmp_path)
    receipt = tmp_path / "receipts.json"
    receipt.write_text(json.dumps({"files": [{"filename": "r01060_p_a_f158_cat.parquet", "sha256": "0" * 64}]}),
                       encoding="utf-8")
    with pytest.raises(ValueError, match="does not match receipt"):
        C.build_master(raw, tmp_path / "out", receipts=[receipt], bands=("F158", "F213"), log=None)

    _, manifest = C.build_master(raw, tmp_path / "out", bands=("F158", "F213"), log=None)
    before = C.file_sha256(tmp_path / "out" / "master_l3.parquet")
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"files": [{"filename": "r01060_p_a_f158_cat.parquet",
                                           "sha256": C.file_sha256(raw / "r01060_p_a_f158_cat.parquet")}]}),
                    encoding="utf-8")
    refreshed = C.refresh_manifest_digests(tmp_path / "out" / "master_l3.json", raw, receipts=[good])
    sources = {e["filename"]: e["sha256_source"] for e in refreshed["inputs"]}
    assert sources == {"r01060_p_a_f158_cat.parquet": "receipt", "r01060_p_a_f213_cat.parquet": "computed"}
    assert C.file_sha256(tmp_path / "out" / "master_l3.parquet") == before

def test_refresh_rejects_an_input_that_changed_since_the_build(tmp_path):
    raw = _two_band_raw(tmp_path)
    C.build_master(raw, tmp_path / "out", bands=("F158", "F213"), log=None)
    manifest_path = tmp_path / "out" / "master_l3.json"
    before = manifest_path.read_text(encoding="utf-8")

    changed = raw / "r01060_p_a_f213_cat.parquet"
    changed.write_bytes(changed.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="recorded when the catalog was built"):
        C.refresh_manifest_digests(manifest_path, raw)
    assert manifest_path.read_text(encoding="utf-8") == before


def test_verified_digest_hashes_the_file_and_rejects_a_stale_receipt(tmp_path):
    path = tmp_path / "mosaic_coadd.asdf"
    path.write_bytes(b"pixels")
    actual = C.file_sha256(path)
    assert C.verified_digest(path, {}) == (actual, "computed")
    assert C.verified_digest(path, {path.name: actual}) == (actual, "receipt")
    path.write_bytes(b"other pixels")
    with pytest.raises(ValueError, match="does not match receipt"):
        C.verified_digest(path, {path.name: actual})
