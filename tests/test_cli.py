from pathlib import Path

from roman_psf.__main__ import main
from roman_psf import workflows


def test_grid_publishes_only_a_complete_new_run(tmp_path, monkeypatch):
    target = tmp_path / "run"
    config = Path("configs/fornax-a.toml")
    command = ["grid", "--config", str(config), "--output", str(target)]

    def interrupted_grid(config, output, reference):
        output.mkdir()
        (output / "partial.fits").write_bytes(b"partial")
        raise ValueError("PSF calculation failed")

    monkeypatch.setattr(workflows, "run_grid", interrupted_grid)
    assert main(command) == 1
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []

    def finished_grid(config, output, reference):
        output.mkdir()
        (output / "grid.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(workflows, "run_grid", finished_grid)
    assert main(command) == 0
    assert (target / "grid.json").read_text(encoding="utf-8") == "{}"
    assert main(command) == 1
    assert list(target.iterdir()) == [target / "grid.json"]
