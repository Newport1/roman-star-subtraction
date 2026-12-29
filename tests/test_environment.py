import hashlib
import json

from roman_psf import environment


def test_reference_probe_reports_version_and_archive_hash(tmp_path):
    reference_path = tmp_path / "stpsf-data"
    (reference_path / "WFI").mkdir(parents=True)
    (reference_path / "version.txt").write_text("2.3.0\n", encoding="utf-8")
    archive_bytes = b"example archive"
    (tmp_path / "stpsf-data-2.3.0.tar.gz").write_bytes(archive_bytes)

    assert environment._reference_status(reference_path) == {
        "status": "present",
        "version": "2.3.0",
        "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
    }


def test_cli_returns_failure_when_required_cuda_is_unavailable(tmp_path, monkeypatch):
    report = {"cuda": {"status": "unavailable"}}
    monkeypatch.setattr(environment, "inspect_environment", lambda reference_path: report)
    output = tmp_path / "nested" / "environment.json"

    assert environment.main(["--require-cuda", "--output", str(output)]) == 1
    assert json.loads(output.read_text(encoding="utf-8")) == report
