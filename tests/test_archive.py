import hashlib
from pathlib import Path

import pytest

from roman_psf.archive import Product, companion_products, download_product, query_products, read_manifest, write_manifest


EXPOSURE = "r0106001008002013005_0005_wfi06_f158"
SECOND_EXPOSURE = "r0106001008002013005_0006_wfi05_f158"
SKYCELL = "r01060_p_v01004007001012_10m6x2y50_f158"
CONTENT = b"#ASDF 1.0.0\nRoman archive test payload\n"


class FakeMast:
    def __init__(self):
        self.queries = []
        self.downloads = []
        self.content = CONTENT
        self.status = "COMPLETE"

    def query_criteria(self, **kwargs):
        self.queries.append(kwargs)
        ids = (EXPOSURE, SECOND_EXPOSURE) if "wfi" in kwargs["fileSetName"] else (SKYCELL,)
        return [
            *({"fileSetName": dataset_id, "access": "PUBLIC"} for dataset_id in ids),
            {"fileSetName": "restricted", "access": "RESTRICTED"},
        ]

    def get_product_list(self, datasets, *, batch_size):
        assert set(datasets) == {EXPOSURE, SECOND_EXPOSURE, SKYCELL}
        assert batch_size == 50
        return [
            {"filename": EXPOSURE + "_cal.asdf", "fileset": EXPOSURE, "size": 900},
            {"filename": EXPOSURE + "_cal.asdf", "fileset": EXPOSURE, "size": 900},
            {"filename": EXPOSURE + "_cat.parquet", "fileset": EXPOSURE, "size": 15},
            {"filename": SECOND_EXPOSURE + "_cal.asdf", "fileset": SECOND_EXPOSURE, "size": 650},
            {"filename": SKYCELL + "_coadd.asdf", "fileset": SKYCELL, "size": 1100},
            {"filename": SKYCELL + "_segm.asdf", "fileset": SKYCELL, "size": 350},
            {"filename": EXPOSURE + "_uncal.asdf", "fileset": EXPOSURE, "size": 4000},
            {"filename": EXPOSURE.replace("f158", "f213") + "_cal.asdf", "fileset": EXPOSURE, "size": 640},
        ]

    def download_file(self, filename, *, local_path, cache, verbose):
        assert cache is False
        assert verbose is False
        self.downloads.append(filename)
        Path(local_path).write_bytes(self.content)
        return self.status, None, None


def test_metadata_search_ranks_within_kind_and_restricts_companions(tmp_path):
    mast = FakeMast()
    products = query_products(1060, filter_name="f158", limit=12, mission=mast)

    assert [query["fileSetName"] for query in mast.queries] == ["r01060*_wfi*_f158", "r01060_p*_f158"]
    assert all(
        query["select_cols"] == ["fileSetName", "access"] and query["skip_count"] and query["limit"] == 12
        for query in mast.queries
    )
    assert not mast.downloads
    assert [product.kind for product in products] == ["cal", "cal", "mosaic", "catalog", "segmentation"]
    assert [product.size_bytes for product in products[:2]] == [650, 900]
    assert products[0].detector == "WFI05"
    assert companion_products(products[0], products) == []
    assert companion_products(products[1], products) == [products[3]]
    assert companion_products(products[2], products) == [products[4]]

    manifest_path = tmp_path / "nested" / "products.json"
    write_manifest(reversed(products), manifest_path)
    assert read_manifest(manifest_path) == products


def test_download_reports_digest_and_keeps_existing_observation(tmp_path):
    mast = FakeMast()
    product = Product(EXPOSURE, EXPOSURE + "_cal.asdf", "cal", len(CONTENT), "F158", "WFI06")
    record = download_product(product, tmp_path, mission=mast)
    assert record["sha256"] == hashlib.sha256(CONTENT).hexdigest()
    assert record["bytes"] == len(CONTENT)
    assert record["reused"] is False

    mast.content = b"Reprocessed payload"
    reused = download_product(product, tmp_path, mission=mast)
    assert reused == {**record, "reused": True}
    assert mast.downloads == [product.filename]
    assert (tmp_path / product.filename).read_bytes() == CONTENT


def test_pinned_product_rejects_changed_content_with_same_size(tmp_path):
    mast = FakeMast()
    product = Product(
        EXPOSURE, EXPOSURE + "_cal.asdf", "cal", len(CONTENT), "F158", "WFI06",
        hashlib.sha256(CONTENT).hexdigest(),
    )
    download_product(product, tmp_path, mission=mast)
    target = tmp_path / product.filename
    target.write_bytes(CONTENT.replace(b"Roman", b"Other"))
    with pytest.raises(ValueError, match="pinned archive manifest"):
        download_product(product, tmp_path, mission=mast)
    assert mast.downloads == [product.filename]
    assert target.read_bytes() != CONTENT


@pytest.mark.parametrize(
    ("payload", "status", "error_type", "message"),
    [
        (b"short", "COMPLETE", ValueError, "expected"),
        (b"x" * len(CONTENT), "COMPLETE", ValueError, "signature"),
        (CONTENT, "ERROR", RuntimeError, "failed to download"),
    ],
)
def test_incomplete_or_invalid_transfers_leave_no_raw_file(tmp_path, payload, status, error_type, message):
    mast = FakeMast()
    mast.content = payload
    mast.status = status
    product = Product(EXPOSURE, EXPOSURE + "_cal.asdf", "cal", len(CONTENT), "F158", "WFI06")

    with pytest.raises(error_type, match=message):
        download_product(product, tmp_path, mission=mast)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("filename", ["../r01060_cal.asdf", "C:\\r01060_cal.asdf", "r01060_uncal.asdf"])
def test_archive_products_reject_paths_and_wrong_product_suffix(filename):
    with pytest.raises(ValueError, match="Invalid Roman"):
        Product(EXPOSURE, filename, "cal")
