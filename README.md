<img width="2130" height="2190" alt="before_after" src="https://github.com/user-attachments/assets/d217d37e-2435-42f0-a32a-171cc8e19cd2" />

# Roman star and diffraction-spike subtraction

Bright stars in Roman WFI mosaics cover nearby sky with a saturated core, a
halo, and twelve diffraction spikes. A circular mask around each star throws
that sky away, including real sources that sit on or beside a spike.

This repository is the public snapshot of a subtraction method for that
problem. Each bright star is modelled with STPSF for the detectors that
observed it. Small corrections learned from other stars in the same field
are then added: a stack of the core, a spike-angle and spike-brightness
correction, and a core residual. The fitted model is subtracted so the
released sky can be searched. The Python import path is `roman_psf`. The
installable distribution is `roman-star-subtraction`
([Newport1/roman-star-subtraction](https://github.com/Newport1/roman-star-subtraction)).

The figure above is the existing before/after image for this work.

## Results

These numbers are from the Fornax A F158 run recorded in this repository.
They are not a new measurement.

In the Fornax A F158 mosaics (program 1060), subtracting each bright star's
detector-dependent PSF releases 18.4 of the 73.6 arcmin² that a circular star
mask removes. The mask-geometry bootstrap 95% range for that released area is
9.8–37.2 arcmin². At 0.3 of the mask radius, recovery of injected 20–23 mag
sources on spikes rises from 0.55 with no subtraction to 0.92 after
subtraction. On hold-out stars, the median spike residual at 30–100 px is
0.54 of the earlier hybrid model.

The released sky holds 293 F158 detections that are not in `master_l3`.
232 of those 293 (79%) were judged real by eye. A later blind second look
put the real share at 78% (95% range 71–84%). None of the 293 passes the
first-look lead criteria. The search found nothing new or anomalous.

- Method, results and limits: [reports/fornax-a-spikes.md](reports/fornax-a-spikes.md)
- Check of the recovered detections: [vetting](reports/fornax-a-newzone-vetting.md),
  [blind second look](reports/fornax-a-newzone-blind-look.md)
- Summary JSON written by the run: [reports/fornax-a-spikes/](reports/fornax-a-spikes/)

The code and reports were written by AI agents under the repository owner's direction.

**Want to help?** [CONTRIBUTING.md](CONTRIBUTING.md) shows how to run the
tests and what is still open.

This work is based on observations made with the NASA Nancy Grace Roman Space
Telescope, obtained from the Mikulski Archive for Space Telescopes at STScI,
operated by AURA under NASA contract NAS5-26555. The observations are not
included in this repository.

## Limitations

- **One field, one filter.** The detector-dependent subtraction was run on
  Fornax A (program 1060) in F158 only. Program 1061 was run with the earlier
  hybrid model and has not been redone with the detector-dependent one.
- **Not peer reviewed.** This is an unreviewed public snapshot.
- **Found nothing new.** The lead search on the released sky found no new or
  anomalous source.
- **Full reproduction needs large datasets.** Rerunning the Fornax A
  subtraction needs about 13 GB of source catalogs, 47 GB of F158 mosaics,
  and further level-2 F158 exposures. Those products are not in Git. The
  published Fornax A numbers cannot be reproduced from this repository alone.
- **No small sample workflow reproduces the Fornax A result.** The unit tests
  exercise the subtraction math on synthetic images. They do not rebuild the
  18.4 arcmin² measurement, the injection-recovery table, or the 293-detection
  list.
- **The full Fornax A workflow has not been rerun from a fresh clone** of this
  public snapshot. See [CONTRIBUTING.md](CONTRIBUTING.md).
- Inside 30 px the residuals are still several times the pixel error. Stars
  brighter than about G = 9 keep the old mask. The model ends at 1,560 px;
  longer spikes are flagged, not subtracted.

## What can be run without the archive data

The tests use small synthetic images. They need no downloads and no GPU.
With [uv](https://docs.astral.sh/uv/) and CPython 3.14, from a clone of this
repository:

```bash
uv sync --locked
uv run --locked pytest -q
```

That is the supported small workflow. It checks the code. It does not
reproduce the Fornax A science numbers.

## Environment

The checked-in `uv.lock` pins the environment. CPython 3.14 is required
(`.python-version` is 3.14.7). The CUDA extra selects the PyTorch CUDA 13.0
wheel and is only needed for the CUDA environment check. The optics
calculation uses STPSF's CPU path.

Linux or macOS, for the unit tests:

```bash
uv sync --locked
uv run --locked pytest -q
```

Windows PowerShell, including the CUDA extra and the STPSF reference data
used by the commissioning and subtraction runs:

```powershell
uv sync --locked --extra cuda
New-Item -ItemType Directory -Path data/reference -Force
curl.exe --fail --location 'https://stsci.app.box.com/shared/static/6bddlzcocmty1fsvfgpxrbo2s836z90j.gz' --output data/reference/stpsf-data-2.3.0.tar.gz
Get-FileHash data/reference/stpsf-data-2.3.0.tar.gz -Algorithm SHA256
tar.exe -xf data/reference/stpsf-data-2.3.0.tar.gz -C data/reference
$env:STPSF_PATH = (Resolve-Path data/reference/stpsf-data).Path
uv run --locked --extra cuda python -m roman_psf.environment --require-cuda --output reports/environment.json
uv run --locked --extra cuda pytest -q
```

The verified full STPSF 2.3.0 reference archive has SHA-256
`c1bcaacea472b424795ae8b202ade2a330328ee01bc2de1f8d0030a4b14e7431`.
[STPSF installation](https://stpsf.readthedocs.io/en/stable/installation.html)

The original commissioning notes below still describe the first optical
check on one L2 exposure. They are not the subtraction result.

## Commissioning run

Archive listing transfers product metadata only. A fetch writes one exact
filename, checks the signature and reported byte count, and records SHA-256
in a receipt. Each fetch leaves any existing archive file intact. Use the
smallest candidate with suitable stars and keep the companion catalog,
segmentation map, and prompt mosaic tied to the same visit and footprint.
[MAST Roman data access](https://roman-docs.stsci.edu/roman-news-hub/roman-data-access-faq)

```powershell
$romanPython = '.\.venv\Scripts\python.exe'
$romanExposure = 'r0106001001001003001_0001_wfi01_f158_cal.asdf'
& $romanPython -m roman_psf archive list --program 1060 --filter F158 --limit 50 --manifest data/processed/mast-1060-f158.json
& $romanPython -m roman_psf archive fetch --manifest configs/fornax-a-products.json --filename $romanExposure --receipt data/processed/fornax-a-l2.json
& $romanPython -m roman_psf inspect "data/raw/$romanExposure" --output reports/fornax-a-l2.json
& $romanPython -m roman_psf grid --output reports/fornax-a-grid
& $romanPython -m roman_psf compare "data/raw/$romanExposure" --source-kind commissioning --output reports/fornax-a-validation
```

Choose a new output directory for each grid or comparison run. A completed
run is published together with its manifest.

`compare` ranks candidate stars by local signal-to-noise and screens for
bright neighbors, boundary cutouts, unmasked cores, and usable pixel coverage.
Review the cutout figures to check stellar isolation. To use a known star,
pass `--center X Y` with zero-based L2 pixel coordinates. The ASDF outputs
retain the original pixel values, uncertainty, available variance and DQ
arrays, and the parent GWCS with the cutout origin. Native-detector L2 data
fix the sampling and orientation for PSF fitting. Use L3 and L4 products for
field context and source selection. [Roman WFI products](https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products)

## Interpreting fits

The fitted flux parameter scales a finite-stamp optical model in calibrated
count-rate units. The optics runs use a 5,700 K synthetic source spectrum
with the archived bandpass and detector position. The stellar fit uses
the observation's original `ERR` weights and excludes `DO_NOT_USE`,
`SATURATED`, and invalid pixels. The reported covariance describes
statistical uncertainty conditional on this PSF, local constant background,
and diagonal pixel errors. Inspect the masked coverage and core and wing
residuals when interpreting fit accuracy. [Commissioning data considerations](https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets/commissioning-data-considerations)

The grid PNG and FITS kernels carry simulated provenance. The comparison
PNG, ASDF, and JSON carry the input provenance and retain the modeled light
and residuals as distinct products. An optional same-exposure broadening
test uses distinct fit and holdout stars when enough good cores are
available. This assesses the commissioning sample under a fixed model.

## License

MIT, see [LICENSE](LICENSE).
