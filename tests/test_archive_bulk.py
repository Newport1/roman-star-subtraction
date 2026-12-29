import hashlib
import json
from collections import namedtuple
from pathlib import Path

import pytest

import roman_psf.archive as archive
from roman_psf.archive import Product, bulk_download, query_field, select_products


CONTENT = b"#ASDF 1.0.0\nRoman bulk test payload\n"
PARQUET = b"PAR1 catalog rows PAR1"


def exposure(i):
    return f"r0106001001001003001_{i:04d}_wfi01_f158"


class PagedMast:
    """Answers dataset searches page by page, like the MAST search API."""

    def __init__(self, detector_count, skycells=("r01060_p_v01001001003001_052m38x62y61_f158",)):
        self.detectors = [exposure(i) for i in range(1, detector_count + 1)]
        self.skycells = list(skycells)
        self.queries = []

    def query_criteria(self, *, fileSetName, limit, offset, sort_by, select_cols, skip_count):
        assert sort_by == ["fileSetName"] and skip_count
        self.queries.append((fileSetName, limit, offset))
        ids = self.detectors if "wfi" in fileSetName else self.skycells
        return [{"fileSetName": d, "access": "PUBLIC"} for d in ids[offset:offset + limit]]

    def get_product_list(self, datasets, *, batch_size):
        rows = []
        for d in datasets:
            if d == exposure(3):  # MAST lists nothing for this dataset
                continue
            rows.append({"filename": d + "_cat.parquet", "fileset": d, "size": 10})
            if "_p_" in d:
                rows.append({"filename": d + "_coadd.asdf", "fileset": d, "size": 100})
            else:
                rows.append({"filename": d + "_cal.asdf", "fileset": d, "size": 50})
        return rows


def test_listing_pages_past_one_request_and_reports_empty_datasets():
    mast = PagedMast(detector_count=7)
    field = query_field(1060, filter_name="F158", page_size=3, mission=mast)

    detector_queries = [q for q in mast.queries if "wfi" in q[0]]
    assert [q[2] for q in detector_queries] == [0, 3, 6]
    assert len(field["datasets"]) == 8
    assert field["datasets_without_products"] == [exposure(3)]
    assert len(field["products"]) == 2 * 7
    assert {p.kind for p in select_products(field["products"], kinds=["catalog"], levels=["L3"])} == {"catalog"}
    assert len(select_products(field["products"], kinds=["catalog"], levels=["L2"])) == 6
    assert len(select_products(field["products"], kinds=["mosaic"])) == 1


def test_listing_stops_at_an_exact_page_boundary_and_honours_limit():
    mast = PagedMast(detector_count=6)
    query_field(1060, filter_name="F158", page_size=3, mission=mast)
    assert [q[2] for q in mast.queries if "wfi" in q[0]] == [0, 3, 6]

    mast = PagedMast(detector_count=10)
    field = query_field(1060, filter_name="F158", page_size=3, limit=4, mission=mast)
    assert [(q[1], q[2]) for q in mast.queries if "wfi" in q[0]] == [(3, 0), (1, 3)]
    assert len([d for d in field["datasets"] if "wfi" in d]) == 4


class FlakyMast:
    def __init__(self, failures=None):
        self.failures = dict(failures or {})
        self.downloads = []

    def download_file(self, filename, *, local_path, cache, verbose):
        self.downloads.append(filename)
        if self.failures.get(filename, 0) > 0:
            self.failures[filename] -= 1
            return "ERROR", "connection reset", None
        Path(local_path).write_bytes(PARQUET if filename.endswith(".parquet") else CONTENT)
        return "COMPLETE", None, None


def products():
    return [
        Product(exposure(1), exposure(1) + "_cat.parquet", "catalog", len(PARQUET), "F158", "WFI01"),
        Product(exposure(2), exposure(2) + "_cat.parquet", "catalog", len(PARQUET), "F158", "WFI01"),
        Product("r01060_p_x_f158", "r01060_p_x_f158_coadd.asdf", "mosaic", len(CONTENT), "F158", None),
    ]


def run(tmp_path, mast, **kwargs):
    sleeps = []
    summary = bulk_download(products(), tmp_path / "raw", tmp_path / "receipts.json", workers=2,
                            retries=2, backoff_seconds=1.0, mission_factory=lambda: mast,
                            sleep=sleeps.append, log=None, **kwargs)
    receipts = json.loads((tmp_path / "receipts.json").read_text(encoding="utf-8"))
    return summary, receipts, sleeps


def test_bulk_download_retries_records_digests_and_resumes_without_network(tmp_path):
    mosaic = "r01060_p_x_f158_coadd.asdf"
    mast = FlakyMast({mosaic: 2})
    summary, receipts, sleeps = run(tmp_path, mast)

    assert summary["ok"] == 3 and summary["failed"] == []
    assert sorted(sleeps) == [1.0, 2.0]
    by_name = {entry["filename"]: entry for entry in receipts["files"]}
    assert by_name[mosaic]["attempts"] == 3
    assert by_name[mosaic]["sha256"] == hashlib.sha256(CONTENT).hexdigest()
    assert by_name[mosaic]["level"] == "L3"
    assert by_name[exposure(1) + "_cat.parquet"]["level"] == "L2"

    resumed = FlakyMast()
    summary, receipts, _ = run(tmp_path, resumed)
    assert resumed.downloads == []
    assert summary["ok"] == 3
    assert all(entry["reused"] for entry in receipts["files"])


def test_bulk_download_records_exhausted_retries_and_keeps_changed_files(tmp_path):
    summary, receipts, _ = run(tmp_path, FlakyMast({exposure(2) + "_cat.parquet": 99}))
    assert summary["failed"] == [(exposure(2) + "_cat.parquet").lower()]
    assert receipts["failures"][0]["attempts"] == 3
    assert not (tmp_path / "raw" / (exposure(2) + "_cat.parquet")).exists()

    target = tmp_path / "raw" / (exposure(1) + "_cat.parquet")
    target.write_bytes(PARQUET.replace(b"rows", b"ROWS"))  # same size, different bytes
    summary, receipts, _ = run(tmp_path, FlakyMast())
    assert (exposure(1) + "_cat.parquet").lower() in summary["failed"]
    assert "pinned archive manifest" in json.dumps(receipts["failures"])
    assert target.read_bytes() != PARQUET  # never overwritten
    changed = exposure(1) + "_cat.parquet"
    assert summary["ok"] == 2  # the stale success is no longer counted
    assert changed not in [entry["filename"] for entry in receipts["files"]]
    expected = hashlib.sha256(PARQUET).hexdigest()
    assert [e["sha256"] for e in receipts["failures"] if e["filename"] == changed] == [expected]

    # The expected digest survives in the failure record, so the next run still rejects the file.
    summary, receipts, _ = run(tmp_path, FlakyMast())
    assert changed.lower() in summary["failed"]
    assert changed not in [entry["filename"] for entry in receipts["files"]]

    target.write_bytes(PARQUET)  # restored bytes verify again
    summary, receipts, _ = run(tmp_path, FlakyMast())
    assert changed.lower() not in summary["failed"]
    assert changed in [entry["filename"] for entry in receipts["files"]]


def test_bulk_download_refuses_to_cross_the_free_space_floor(tmp_path, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr("shutil.disk_usage", lambda path: usage(1000, 900, 100))
    mast = FlakyMast()
    with pytest.raises(RuntimeError, match="floor"):
        bulk_download(products(), tmp_path / "raw", tmp_path / "r.json", min_free_bytes=60,
                      mission_factory=lambda: mast, log=None)
    assert mast.downloads == []


def test_failure_digest_survives_a_run_that_does_not_select_the_file(tmp_path):
    changed = exposure(1) + "_cat.parquet"
    run(tmp_path, FlakyMast())
    target = tmp_path / "raw" / changed
    target.write_bytes(PARQUET.replace(b"rows", b"ROWS"))
    run(tmp_path, FlakyMast())  # records the checksum failure

    others = [product for product in products() if product.filename != changed]
    summary = bulk_download(others, tmp_path / "raw", tmp_path / "receipts.json",
                            mission_factory=FlakyMast, log=None)
    assert summary["failed"] == [] and summary["ok"] == 2
    receipts = json.loads((tmp_path / "receipts.json").read_text(encoding="utf-8"))
    assert [e["sha256"] for e in receipts["failures"]] == [hashlib.sha256(PARQUET).hexdigest()]

    summary, _, _ = run(tmp_path, FlakyMast())
    assert summary["failed"] == [changed.lower()]


def test_duplicate_products_keep_their_digest_and_conflicts_are_rejected(tmp_path):
    first = products()[0]
    pinned = Product(**{**first.__dict__, "sha256": hashlib.sha256(PARQUET).hexdigest()})
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / first.filename).write_bytes(PARQUET.replace(b"rows", b"ROWS"))

    for order in ([pinned, first], [first, pinned]):
        summary = bulk_download(order, raw, tmp_path / f"r{order.index(pinned)}.json",
                                mission_factory=FlakyMast, log=None)
        assert summary["failed"] == [first.filename.lower()]

    other = Product(**{**first.__dict__, "sha256": "0" * 64})
    with pytest.raises(ValueError, match="disagree on sha256"):
        bulk_download([pinned, other], raw, tmp_path / "r.json", mission_factory=FlakyMast, log=None)
