"""Record dependency versions and check real CUDA execution."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import subprocess
from typing import Any


DEPENDENCIES = (
    "asdf", "astropy", "astroquery", "gwcs", "matplotlib", "numpy", "photutils",
    "poppy", "pysiaf", "roman-datamodels", "scipy", "stpsf", "synphot", "torch",
)


def _installed_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _driver_versions() -> list[str]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            check=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted({line.strip() for line in result.stdout.splitlines() if line.strip()})


def _reference_status(reference_path: Path | None) -> dict[str, Any]:
    if reference_path is None:
        return {"status": "not_configured"}

    try:
        reference_version = (reference_path / "version.txt").read_text(encoding="utf-8").strip()
    except OSError as error:
        return {"status": "unavailable", "error": str(error)}

    report = {
        "status": "present" if (reference_path / "WFI").is_dir() else "missing_wfi",
        "version": reference_version,
    }
    archive = reference_path.parent / f"stpsf-data-{reference_version}.tar.gz"
    if archive.is_file():
        with archive.open("rb") as stream:
            report["archive_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return report


def _check_cuda() -> dict[str, Any]:
    try:
        import torch
    except (ImportError, OSError) as error:
        return {"status": "unavailable", "error": str(error)}

    report = {"runtime": torch.version.cuda}
    if not torch.cuda.is_available():
        return {**report, "status": "unavailable", "error": "PyTorch CUDA is unavailable"}

    try:
        from scipy.signal import convolve2d

        device = torch.device("cuda:0")
        properties = torch.cuda.get_device_properties(device)
        report.update(
            device=properties.name,
            compute_capability=[properties.major, properties.minor],
            supported_architectures=torch.cuda.get_arch_list(),
            memory_bytes=properties.total_memory,
        )
        image = torch.arange(221, dtype=torch.float64).reshape(13, 17) / 220
        kernel = torch.tensor([[0.1, 0.2, 0.0], [0.3, 0.4, 0.0]], dtype=torch.float64)
        shape = tuple(n + k - 1 for n, k in zip(image.shape, kernel.shape, strict=True))
        expected = torch.from_numpy(convolve2d(image.numpy(), kernel.numpy(), mode="full"))
        image_fft = torch.fft.rfft2(image.to(device), s=shape)
        kernel_fft = torch.fft.rfft2(kernel.to(device), s=shape)
        result = torch.fft.irfft2(image_fft * kernel_fft, s=shape)
        torch.cuda.synchronize(device)
        actual = result.cpu()

        report["convolution"] = {
            "dtype": "float64",
            "output_shape": shape,
            "reference": "scipy.signal.convolve2d (full linear convolution)",
        }
        if not torch.isfinite(actual).all():
            return {**report, "status": "failed", "error": "CUDA output contains nonfinite values"}

        report["convolution"]["max_absolute_error"] = float((actual - expected).abs().max())
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
    except (AssertionError, ImportError, OSError, RuntimeError) as error:
        return {**report, "status": "failed", "error": str(error)}

    return {**report, "status": "passed"}


def inspect_environment(reference_path: Path | None = None) -> dict[str, Any]:
    """Return a report without downloading dependencies or optical reference files."""
    if reference_path is None and (configured_path := os.environ.get("STPSF_PATH")):
        reference_path = Path(configured_path)

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {package: _installed_version(package) for package in DEPENDENCIES},
        "nvidia_driver_versions": _driver_versions(),
        "stpsf_reference": _reference_status(reference_path),
        "cuda": _check_cuda(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path")
    parser.add_argument("--stpsf-path", type=Path, help="Override STPSF_PATH for the reference check")
    parser.add_argument("--require-cuda", action="store_true", help="Fail if CUDA parity does not pass")
    args = parser.parse_args(argv)

    report = inspect_environment(args.stpsf_path)
    contents = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(contents, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(contents, encoding="utf-8")

    return int(args.require_cuda and report["cuda"]["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
