<img width="2130" height="2190" alt="before_after" src="https://github.com/user-attachments/assets/d217d37e-2435-42f0-a32a-171cc8e19cd2" />


# Roman PSF Reconstruction

The first milestone validates local CUDA execution and measures how a physical
Roman WFI point-spread function models commissioning stars in the Fornax A
field. [STATE.md](STATE.md) records the exposure, measurements, and open checks.

## Bright-star and diffraction-spike subtraction

In the Fornax A F158 mosaics (program 1060), subtracting each bright star's
detector-dependent PSF releases 18.4 of the 73.6 arcmin² that a circular star mask
removes (95% range 10-37). At 0.3 of the mask radius, recovery of injected
sources on spikes rises from 55% to 92%. It has been tested on one field and one
filter, is not peer reviewed, and found nothing new or anomalous.

- Method, results and limits: [reports/fornax-a-spikes.md](reports/fornax-a-spikes.md)
- Check of the recovered detections: [vetting](reports/fornax-a-newzone-vetting.md),
  [blind second look](reports/fornax-a-newzone-blind-look.md)

The code and reports were written by AI agents under the repository owner's direction.

**Want to help?** [CONTRIBUTING.md](CONTRIBUTING.md) shows how to run it and what is still open.

This work is based on observations made with the NASA Nancy Grace Roman Space
Telescope, obtained from the Mikulski Archive for Space Telescopes at STScI,
operated by AURA under NASA contract NAS5-26555. The observations are not
included in this repository.

## Environment

From this repository in PowerShell, use CPython 3.14 and the checked-in
`uv.lock`. The CUDA extra selects the PyTorch CUDA 13.0 wheel. The optics
calculation uses STPSF's CPU path.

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
