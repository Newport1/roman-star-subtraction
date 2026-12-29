import hashlib

from roman_psf.workflows import _reference_info


def test_reference_archive_digest_follows_the_selected_release(tmp_path):
    reference = tmp_path / "stpsf-data"
    reference.mkdir()
    (reference / "version.txt").write_text("2.4.0\n", encoding="utf-8")
    (tmp_path / "stpsf-data-2.3.0.tar.gz").write_bytes(b"older release")

    assert _reference_info(reference) == {"version": "2.4.0", "archive_sha256": None}

    (tmp_path / "stpsf-data-2.4.0.tar.gz").write_bytes(b"selected release")
    assert _reference_info(reference)["archive_sha256"] == hashlib.sha256(b"selected release").hexdigest()
