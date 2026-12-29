# Phase 0–1 results

## Environment and archive

- Windows CPython 3.14.7, NVIDIA RTX 5080 (compute capability 12.0), driver
  610.88, and PyTorch 2.14.1+cu130. The float64 CUDA FFT convolution agreed
  with SciPy's independent direct linear convolution to a maximum absolute
  error of `4.44e-16`. The doctor records the runtime and dependency versions
  in `reports/environment.json`.
- Roman WFI commissioning program 1060, visit `0106001001001003001`,
  exposure `0001`, WFI01 F158. RomanCal 1.2.0 and CRDS context
  `roman_0104.pmap`. The calibrated exposure is 4,088 × 4,088 pixels
  and 214,901,744 bytes. Its SHA-256 is
  `9dc9a114b46871a7002683773ff3deed6b7857f63d8ce567e73130bf397cdbed`.
- The selected detector catalog has 28,861 rows, its segmentation map
  shares the L2 shape, and the associated 5,000 × 5,000 prompt mosaic
  contains the detector center in its GWCS footprint. The mosaic association
  lists the selected L2 among its 42 science inputs. All four products
  are recorded with verified sizes and digests in
  [configs/fornax-a-products.json](configs/fornax-a-products.json).
- The available pixel variance component in this L2 is `var_poisson`.
  The comparison retained it alongside total `ERR`, `DQ`, and the auxiliary
  `dq2` array. The raw L2 checksum matched before and after fitting.

## Optical comparison

- STPSF 2.3.1 with reference data 2.3.0 generated eight simulated WFI01
  kernels across F062, F146, F158, and F213 at two detector positions.
  Each uses a 129 × 129 detector-pixel stamp and 4× oversampling. F213
  reached the reference grid's long-wavelength boundary and emitted
  interpolation clipping warnings. The FITS files retain wavelength and
  model provenance. A replay produced bitwise-identical pixel arrays
  in the three image HDUs of every kernel.
- Native L2 fits completed for five unsaturated F158 stars. Across the
  five fits, core residual RMS was 7.44–9.02 times the original pixel
  error and on-spike RMS was 1.65–2.13 times the original pixel error.
  The largest centroid GWCS round-trip error was 0.00038 detector pixels.
  This last figure measures numerical WCS consistency.
- Three stars selected a trial Gaussian broadening of 0.10 pixel. On two
  held-out stars in the same exposure, median on-spike residual RMS rose
  from 2.10259 to 2.10264 in original pixel-error units. The unbroadened
  model remains the baseline.
- The images show structured residuals around the stellar cores. The
  measured fit covariance is conditional on the fixed optical model,
  diagonal pixel errors, and constant local background. Color mismatch,
  off-axis aberrations, guiding, nearby sources, and detector effects
  can contribute to the residuals. The five stars share one exposure.
  [STScI exposure-level caveats](https://roman-docs.stsci.edu/roman-news-hub/known-issues/known-issues-for-wfi-exposure-level-data-products)

The 24 regression tests passed with warnings treated as errors. Saved ASDF
cutouts were reopened and checked byte-for-byte against the source exposure,
including the original uncertainty, variance, and DQ arrays.

## Local outputs

| Product | Path |
| --- | --- |
| Device and software evidence | `reports/environment.json` |
| L2 metadata, WCS, and DQ counts | `reports/fornax-a-l2.json` |
| Simulated PSF grid and per-model FITS | `reports/fornax-a-grid/grid.png` and `grid.json` |
| Real stellar fits and per-star diagnostics | `reports/fornax-a-validation/report.md` and `comparison.json` |
| Exact archive product receipts | `data/processed/` |

# Fornax A master catalog, cross-match and first look

Built 2026-12-09 from the program 1060 L3 skycell catalogs (romancal L3
`*_cat.parquet`, receipts in `data/processed/`), with
`python -m roman_psf catalog build | xmatch | report`. The code lives in
`src/roman_psf/catalogs.py`, `external.py` and `firstlook.py`. The report
text is [reports/fornax-a-firstlook.md](reports/fornax-a-firstlook.md).
Figures, lead CSVs and Parquet outputs stay local.

- Dedupe within each band: cross-tile pairs within 0.15″, at most one row
  per skycell, keeping the skycell-core row (`flagged_spatial_id` bit 59
  clear), then the row farthest from the tile edge, then the highest
  `det_significance`. Same-tile pairs essentially never fall below 0.15″,
  while cross-tile duplicates mostly fall under 0.1″. Unique sources:
  F158 1,714,209, F146 2,121,394, F213 753,846, F062 579,219. The bands
  are merged mutual-nearest within 0.2″ (the separation histogram
  minimum), giving 2,389,311 master rows. Of these, 201,456 are seen in
  all four bands.
- AB magnitudes come from nJy fluxes (zero point 31.4). Colours use 0.4″
  aperture fluxes with **no PSF matching**.
- One F062 skycell catalog (`052m38x64y52`) has a reduced 54-column schema
  with no PSF or aperture photometry. Its missing columns are NaN, and the
  manifest records this.
- Roman vs Gaia DR3 (moved to the 2026-11-10 epoch, 586 clean pairs):
  median offset ΔRA +0.013″, ΔDec −0.002″, scatter 0.013″/0.014″, p99
  separation 0.10″. Match radii: Gaia 0.2″, LS DR10 0.5″, SIMBAD 1.0″,
  NED and VizieR 1.5″, one-to-one.
- Services on 2026-12-09:
  - The ESA Gaia archive was down for maintenance, so Gaia came from the
    NOIRLab Data Lab mirror.
  - SIMBAD CDS returned 404, so SIMBAD came from the CfA mirror.
  - VizieR CDS was unreachable, so VizieR came from the CfA mirror.
  - VizieR J/A+A/608/A142 (FDS LSB 2017) returned 0 rows in this field.
  - Each raw query is cached with its text, service, date and row count
    in `data/external/fornax-a/`.
- Match fractions: point sources at F158 19–22 match LS DR10 96–98%. For
  extended sources the fraction is ~40–47%, because Roman resolves
  galaxies into several segments. Roman reaches F158 5σ ≈ 27.6 (Kron), so
  below ~24 mag almost nothing has an external counterpart. This is depth,
  not novelty.
- Lead lists after artefact cuts: unmatched_bright 4, extreme_colours 84,
  external_without_roman 14, motion_or_variability 10, single_band_bright 2.
  Per-exposure L2 catalogs show three things:
  - The brightest "extreme colour" stars are steady, with normal
    F146−F158 in L2. Their L3 F146 mosaic photometry is about 1.2 mag too
    faint.
  - Both single-band F146 leads are absent from every exposure, so they
    are mosaic artefacts.
  - Lead #34860 is a stationary point source in all bands (F062 ≈ 21.7)
    with no LS DR10 source within 10″. It is the strongest lead.
- Provenance:
  - Every master input carries a SHA-256 and a `sha256_source`
    (`receipt` when verified against a download receipt, `computed`
    otherwise). A mismatch with a receipt stops the build.
  - `catalog digests` re-verified all 513 inputs against
    `receipts-catalogs.json` without rebuilding. The master Parquet
    digest is unchanged (`67497d8d…5379668`).
  - Each of the 24 top leads has an ASDF cut-out in
    `reports/fornax-a-firstlook/leads/cutouts/` holding:
    - the F158 data, err, weight, var_poisson, var_rnoise and context
      planes, copied unchanged;
    - the shifted mosaic GWCS;
    - the mosaic name and its receipt digest;
    - the pixel bounds;
    - the PNG stretch.
  - All 24 were checked byte-for-byte against their mosaic slices, and
    each WCS round-trips the lead position.
- Pending checks:
  - PSF-matched colours.
  - Tracing the L3 coadd photometry offsets: F146 for bright stars, and
    F062 for saturated stars (about 2 mag too faint).
  - `_cal`-level checks of the catalogue-only "variable" and "moving"
    extreme-colour verdicts.
  - A closer look at the two F062-dropout sources #1944921 and #1944946.
  - Reduction of the deep archival VIRCAM Ks/J raw frames, if
    near-infrared depth beyond VHS is needed.

# Archival check, per-exposure vetting and TNS (2026-12-09)

Code: `src/roman_psf/archival.py`, `l2vet.py` and `tns.py`, run with
`python -m roman_psf catalog archival | l2vet | l2cal | tns`. Tests:
`tests/test_archival.py` and `tests/test_l2vet.py`. The report sections
are in [reports/fornax-a-firstlook.md](reports/fornax-a-firstlook.md).

- **Data downloaded, all outside Git.** About 61 GB in total, slightly
  over the ~60 GB guide. C: still has about 349 GB free.
  - 6 Roman L3 coadds (F062/F146/F213, 2.38 GB), with receipts in
    `data/processed/fornax-a/receipts-lead-mosaics.json`.
  - 270 L2 `_cal` files (57.8 GB), with receipts in
    `receipts-l2-cal.json`. These are the 20 highest-priority leads,
    chosen as whole leads in priority order within a 55 GB budget.
  - Archival cut-outs and listings (816 MB) under
    `data/external/fornax-a/archival/`.
  - TNS responses under `data/external/fornax-a/tns/`.
  - Every cached response has a sidecar with its URL, parameters, date,
    size and SHA-256.
- **Mistakes caught along the way:**
  - The NOIRLab HDU search named the wrong DECam CCD for most exposures.
    The CCD now comes from the Legacy DR10 CCD table, and the EXTNAME is
    checked. The 57 wrong files are in `_superseded-2026-12-09/`.
  - ESO product ids contain colons, which Windows file names cannot
    hold, so cache names now replace them.
  - The TNS instrument filter returns nothing without an explicit date
    range.
- **#34860** is a steady source (r ≈ 21.6, 2013–2026) seen in VHS,
  VST-ATLAS, DECam, FDS and the LS DR10 images. The LS DR10 Tractor
  catalogue lacks it, which is why it became a lead. It is probably an
  M dwarf. It is not new.
- **#449221** is a steady r = 18.75 Gaia star. Its F062 coadd magnitude
  is about 2 mag too faint because the core saturates.
- **L2 vetting (113 leads):**
  - Three of the four `unmatched_bright` leads sit on HOT/DO_NOT_USE
    pixels.
  - The two "single-band" F146 leads are real F062 dropouts (S/N ≈ 19
    and 11 per exposure in F146, also seen in F158). The L2 catalogues
    missed them.
- **TNS:** none of the 113 leads has a TNS object within 5″. RAPID
  (group 227) has 14 reports, all in other fields.
- **PR #4 review fixes (2026-12-09).**
  - **Cut-out products behind every panel tile.**
    - Roman stamps are written as ASDF cut-outs with every mosaic plane,
      the WCS, the receipt-checked SHA-256 and the pixel bounds.
    - Survey tiles are written as FITS cut-outs with their WCS, header
      and SHA-256 (see `<lead>/archival_panel.json`).
    - Survey weight and mask planes are still not downloaded: DECam
      dqmask/wtmap, ESO confidence maps, Legacy invvar, unWISE invvar.
    - #449221 still lacks the F062/F146/F213 coadds.
  - **Image-stage rules.**
    - Image-stage verdicts are used only when every covering exposure was
      measured. A missing `_cal` file is kept as an explicit row.
    - Apertures that fall off the `_cal` image are left out instead of
      counted as non-detections.
    - Image-stage magnitudes now come from the forced flux, with the
      catalogue magnitude kept separately.
  - **Lone detections.** One is rejected only when at least two other
    exposures should have seen the source. Otherwise the verdict is
    "insufficient evidence".
  - **Rerun from disk, no new downloads.** Only #298950 changed, from
    coadd artefact to consistent (all 5 apertures were off the `_cal`
    edge).
# F062 dropouts and pixel-level candidate check (2026-12-09)

Code: `src/roman_psf/dropouts.py`, `candidates.py` and `l2vet.py`, run with
`python -m roman_psf catalog dropouts | candidates | l2cal --include … | l2vet`.
Tests: `tests/test_candidates.py` and `tests/test_l2vet.py`. Report
sections: "The two F062 dropouts" and "Pixel-level check" in
[reports/fornax-a-firstlook.md](reports/fornax-a-firstlook.md).

- **Data downloaded, all outside Git.**
  - 170 more L2 `_cal` files (36.5 GB) for 15 leads, at most 6 exposures
    per band each. Receipts: `data/processed/fornax-a/receipts-l2-cal-subset.json`.
  - Archival cut-outs at the two dropouts:
    `reports/fornax-a-archival-dropouts/`, with the cache in
    `data/external/fornax-a/archival/`.
  - SkyBoT responses in `data/external/fornax-a/solar-system/`.
  - C: has about 310 GB free.
- **Review fixes.**
  - Motion and variability now use separate eligibility.
  - The saturation exception is applied per pixel (`dq_unusable`).
  - Forced photometry with no sky annulus or with missing aperture pixels
    is marked invalid.
  - Dropout photometry rejects apertures with missing pixels.
  - Context bits are read as uint32.
  - The forced population count now requires F158.
- **Image-stage rules, new.**
  - Motion comes from forced centroids, with per filter/detector zero
    points and χ²-scaled errors.
  - Variability must appear within at least two detectors.
- **Results.**
  - Both F062 dropouts are compact red galaxies (F146 25.6 and 26.2;
    F062 > 28.1 at 5σ). The same sky cell holds 367 equally red sources
    of similar brightness, so they are not unusual.
  - None of the catalogue-only variable or moving leads survives at pixel
    level.
  - SkyBoT finds no known object within 1.7° of the movers.
  - Still open: #1102825, a compact source with F062−F146 ≈ 4.6 (a late-M/L
    dwarf or a red compact galaxy) whose F213 flux is low on WFI12/WFI15.
    Measuring its other 57 `_cal` exposures (about 12 GB) would settle
    whether that follows the detector or the time.
- **Limitations.**
  - Only a subset of exposures was measured for the 15 new leads.
  - The dropout comparisons are qualitative; no template fits.
  - The mosaic flux scale is tied empirically to catalogue PSF fluxes.
  - SkyBoT is geocentric; Roman's L2 parallax is negligible at the 1.7°
    separations found.

# #1102825, the zero-point fix and review round 3 (2026-12-10)

Code: `src/roman_psf/detcal.py` (stars measured in the same exposures)
and `objectcheck.py` (catalogue look-ups), plus changes in `l2vet.py`,
`candidates.py`, `dropouts.py` and `firstlook.py`. Report section:
"#1102825: the low F213 fluxes, and what the object is".

- **Data downloaded, all outside Git.**
  - 57 more `_cal` files (12.2 GB), giving all 90 exposures of #1102825.
    Receipts: `data/processed/fornax-a/receipts-l2-cal-1102825.json`.
  - 3 L3 coadds (1.53 GB), with receipts in
    `receipts-1102825-mosaics.json`.
  - Catalogue responses in `data/external/fornax-a/objects/1102825/`.
  - Archival cut-outs in `reports/fornax-a-archival-1102825/`.
  - C: has about 300 GB free.
- **Bug found and fixed.**
  - The catalogue-stage local zero-point tie (median Kron difference of
    5–9 stars within 60″) was also applied to the forced pixel fluxes.
  - Near NGC 1316 the tie reached −0.9 mag. That produced the false F213
    "dips" of #1102825 and the variability of #1122142.
  - Forced fluxes no longer get the tie. Ties over 0.3 mag, or with star
    scatter over 0.15 mag, are recorded as `zp_corr_rejected` and not
    applied.
- **Detector calibration.** I measured the same stars in 357 exposures on
  17 detectors.
  - The F146/F158/F213 detector offsets have σ = 0.014, 0.016 and
    0.011 mag.
  - So single-exposure colours are good to about 0.03 mag.
- **Review round 3 (PR #4).** All three findings were real and are fixed
  with tests:
  - The dropout, candidate and #1102825 panels now have cut-out products
    behind them. L3 coadd cut-outs go through `archival.roman_stamps`,
    and `_cal` cut-outs through `candidates.cal_cutout`, both via
    `firstlook.cutout_product`.
  - The Kron comparison uses only catalogue matches within 0.4″, and
    only in bands at least 1 mag above the exposure depth.
  - Saturated centroids are left out of the motion fit.
  - Motion fits also drop filter/detector groups that have a single
    centroid, and need at least 4 degrees of freedom.
- **Verdicts.**
  - #1102825 is now consistent.
  - #670071, #654212 and #201534 are now consistent (catalogue stage).
  - LS-DR10:…3736 is now consistent (measured in `_cal` images).
  - No lead is variable or moving.
- **#1102825 itself.**
  - A steady point source: F062 26.61, F146 21.67, F158 21.45 and
    F213 21.33 AB.
  - Most likely an M8–L2 dwarf at about 0.4–0.9 kpc. A z ≈ 5–6 quasar is
    not excluded.
  - It is in no catalogue except as an LS DR10 halo blend.

# Bright-star and spike subtraction, F158 (2026-12-10)

Code: `src/roman_psf/spikes.py`, run as `python -m roman_psf spikes all`.
Tests: `tests/test_spikes.py` (18 tests). Report:
[reports/fornax-a-spikes.md](reports/fornax-a-spikes.md). Outputs, all outside
Git: `data/processed/fornax-a/spikes/`. That folder holds 5.5 GB of cut-outs,
the fit parameters, the validation tables and `run_manifest.json` (software
versions and settings for each step).

- **Inputs.**
  - All 128 F158 L3 mosaics (romancal 1.2.0). They come from one roll: PA_V3
    is 182.58–182.70° across all exposures.
  - 687 targets (Gaia G < 17 plus bright Roman point sources). 406 of them
    touch the F158 mosaics, giving 529 star–mosaic pairs.
- **Model.**
  - STPSF 2.3.1 (reference data 2.3.0), F158, WFI07, rotated to the sky and
    resampled to the mosaic pixel grid. The model runs out to 1560 px.
  - A measured per-spike angle warp and per-spike flux factors, plus a
    between-spike factor. The data spikes are up to about 0.5–1° from STPSF,
    and STPSF overpredicts some spikes.
  - The empirical stack (123 + 60 stars) is used inside 120 px, blended into
    STPSF plus the correction by 180 px.
- **Hold-out** (half the stack stars held out). Median on-spike residual RMS in
  `err` units at 8–30 px:
  - STPSF alone: 14.1.
  - STPSF + correction: 8.4.
  - Hybrid: 5.1 (with the core stars merged into the stack centre).
  - Beyond 100 px all models agree (0.5–1.2).
- **Fits.** 514 of 523 star–mosaic pairs fitted. The other 9 keep the old mask.
- **Injection-recovery.** 20,136 sources around 50 stars, plus 4,836 in 10
  blank fields, with per-star seeds from a SHA-256 of the star id (recorded in
  `validation.json`). At F158 20–23:
  - On spikes at 0.3 × r_old, completeness is 0.80 subtracted against 0.56
    unsubtracted. At 0.45 × r_old it is 0.90 against 0.74.
  - Median flux bias is −0.8% to −0.1%; median position error is 0.026″.
  - Outside the trust radius, completeness is 98.0% (blank sky: 98.1%).
- **Trust radius.**
  - trust/r_old = 1.00, 0.80, 1.00, 0.84, 0.80, 1.00 at G 7.3, 11.2, 12.2,
    13.8, 15.5, 16.7: the 90th percentile of the per-star values,
    interpolated in magnitude.
  - It never goes below max(10 px, r_in + 10 px).
  - A ring with fewer than 2 test injections on or between spikes fails
    (inconclusive), which keeps the faintest bin's mask.
  - Spike-residual false detections set the limit.
- **Area (union).** 12.3 of the 73.6 arcmin² of sky inside the old masks
  becomes usable (17%). Overlapping skycells count once: each sky position
  belongs to the covering mosaic with the nearest centre. Summed per mosaic it
  would be 13.6 of 85.7 arcmin².
- **New detections** (counted on the same union basis).
  - 4,931 detections in the newly usable zones; 350 of them are not in
    master_l3.
  - Of those 350, 55% lie within 2° of a spike axis, so they are likely
    artefacts. The rest give 14.8 per arcmin², against 18.3 in the control
    ring.
  - 22 are in Legacy DR10 and none is in Gaia.
- **Leads.** None pass the F158 `unmatched_bright` or `external_without_roman`
  analogues.
- **Limitations.**
  - F158 only.
  - Spike dipole residuals remain; a per-detector or L2-level correction is
    next.
  - G ≲ 9 stars keep the old mask, because ghosts and scattered light
    dominate their residuals.
  - The dense injection grid raises the fitted star amplitude by a median of
    9%. Recovered fluxes stay unbiased.
  - Figures (contact sheets, injection plot) are generated products and stay
    outside Git, in `data/processed/fornax-a/spikes/figures/`.
  - Numbers here come from a from-scratch rerun after the PR #5 review fixes
    (stack sky sigma, core stars merged, stable injection seeds). The earlier
    outputs are kept in `data/processed/fornax-a/spikes/_superseded-2026-12-10/`.
  - The trust rule and area/density figures were then redone after review
    round 2 (inconclusive sectors fail; union areas). The ff07a41 products are
    in `_superseded-2026-12-10b/`.
  - VHS is not cached for the field, so it was not used.
  - The pass/fail reference for false positives is the 1.0–1.2 × r_old control
    ring, not blank sky. master_l3 is less complete next to bright stars than
    in blank sky, and the unsubtracted image shows the same excess.

# Spike validation follow-ups (2026-12-11)

Branch `claude/spikes-validation-20261211`. Code:
`src/roman_psf/spike_stats.py`, run as `python -m roman_psf spikes <step>`
with the steps `validate-sparse`, `geometry`, `stats`, `purity`, `baseline`
and `transfer`. Tests: `tests/test_spikes.py` (37). Details are in
[reports/fornax-a-spikes.md](reports/fornax-a-spikes.md), section
"Validation follow-ups".

Outputs are outside Git, in `data/processed/fornax-a/spikes/`:
- `validation_sparse.json`, `injections_sparse.parquet`;
- `geometry/` (mask geometry, 113 npz);
- `stats.json`;
- `purity.json`, `purity_forced_photometry.parquet`, `purity_targets.parquet`;
- `baseline.json`, plus `baseline/`, which holds the STPSF stamps and a
  per-mosaic hold-out cache.

Outputs this replaces are in `_superseded-2026-12-11/`.

- **Hold-out to 700 px.** Only the 300–700 px bin moved: hybrid 0.66 → 0.62.
  The systematic table is unchanged, so the products are unchanged.
- **Sparse injections.**
  - Settings: 2 per realisation, every slot used once, at most 30 realisations
    per star, mags 20–23, seeds as before.
  - Star amplitude change: median +0.07%, against +8.6% dense.
  - Completeness is the same within the noise. On-spike flux bias at
    0.1 r_old: −0.8%, against −8.4% dense.
- **Independent trust test.**
  - A 25/25 stable-hash split of the stars, salt `trust-split-v1`.
  - Out of sample, completeness is ≥ 0.88 × blank.
  - Non-master detection density in the released zones is 2.1–3.8 × the
    control ring.
  - 16–28% of held-out stars fail their own tests; another 4–8% are
    inconclusive. Tests are applied ring by ring; every released ring must
    pass.
  - A sector with fewer than 2 injections makes a star inconclusive, as in
    the derivation.
- **Bootstrap** (500 resamples, seed 20261211). Usable area, union:
  - dense rule: 12.8 [3.0, 29.0] arcmin²;
  - sparse rule: 7.1 [1.3, 13.4].
  - Trust fraction CIs reach 0.45–0.94 at the low end, and 1 at the high end
    in every bin.
- **Purity.**
  - Method: mirror-differential F146/F213 L2 forced photometry, with chance
    rates from same-spike-class random positions.
  - Off spike: ≥ 0.97 (1.06 [0.97, 1.24]).
  - On spike: 0.58 [0.43, 0.74]. Controls now follow the production model's
    spike directions.
  - 191 of the 350 detections are covered.
- **Detector-dependent STPSF.** All 61 hold-out stars, after downloading
  191 F158 cal files (41.0 GB; receipts in
  `data/processed/fornax-a/receipts-l2-cal-holdout.json`).
  - It is evaluated in the sky frame. Mosaic roll minus reference is
    0.02–0.09°.
  - It beats the hybrid on spikes at 30–100 px (median ratio 0.62, 58 of 61
    stars) and at 100–300 px (0.87, 47 of 61).
  - Combinations with the empirical core do not dominate the hybrid.
  - L2 coverage: 388 of 514 fitted pairs are fully covered; 26 F158 cal
    files (5.6 GB) are still missing.
- **Product densities** use the products' own valid area (`product_areas.json`,
  equal to `products.json` pixel for pixel). Fornax A new zones: 28.6
  [21.7, 38.4] per arcmin²; control ring 21.0 [12.2, 29.2].
- **Spike-angle step fixed** (`track_spike`): whole-profile match, at most 0.7°
  change between radial bins, error on a jump. It had put one split spike of
  field 1061 1–1.4° off.
  - Fornax A hold-out changes by ≤ 1% per star (median). Its products and
    correction still use the old step; the test run is in
    `data/processed/fornax-a/spikes-warpfix/`.
- **Second field (program 1061, PA_V3 164.16°).** 111 mosaics, rerun with the
  fixed step. Outputs are in `data/processed/field-1061/spikes/`, the first run
  in `_superseded-2026-12-11-spikewarp/` there.
  - Fornax hybrid turned by −18.41°, against the field's own hybrid (89
    hold-out stars): median ratio 0.92 on spikes at 8–30 px, 1.09 at
    30–100 px, 1.07 at 100–300 px.
  - Rule releases 20.1 of 126.8 arcmin² (16%), CI 9.6–46.0.
  - 4–22% of held-out stars fail their own tests.
  - Lead search with Legacy DR10: no unmatched bright source. Two Legacy
    sources without a Roman match are the outskirts of bright galaxies.
- **Not done.**
  - The products still use the dense rule.
  - Field 2: sparse injections, and purity of its 583 non-master detections
    (no F146/F213 L2 on disk).
- **Model rebuilt on the detector-dependent STPSF (2026-12-12).** Code:
  `src/roman_psf/detector_model.py`, step `detector-holdout`, tests
  `tests/test_detector_model.py`. Hold-out outputs: `detector/` in the same folder.
  - Download: 26 F158 cal files, 5.6 GB, manifest
    `mast-1060-f158-stack-cal.json`, receipts `receipts-l2-cal-stack.json`.
    Every fitted star now has all its covering exposures.
  - Same 61 hold-out stars, per-star RMS ratio to the hybrid: 0.76 / 0.86 (on /
    between spikes, 8–30 px), 0.54 (spikes, 30–100 px), 0.73 (spikes,
    100–300 px). It passes the adoption rule set before the run.
  - Saved files (stamps, grids, stack images) carry a record of their inputs and
    are refused or remade when it differs. 2 of 4,324 star–exposure pairs were
    left out because the star lies 0.07 and 0.23 px past the detector's edge; no
    rerun needed. Details: "Saved intermediate files" in the report.
- **Fornax A remade with that model.** Outputs:
  `data/processed/fornax-a/spikes-detector/` (the hybrid's stay in `spikes/`).
  Numbers: `reports/fornax-a-spikes/summary_detector.json`.
  - Released sky 18.4 of 73.6 arcmin² (12.2 with the hybrid), bootstrap CI
    10.3–37.3. The sparse-injection rule gives 19.8 [4.5, 34.2]. It was 21.4 before the long
    spikes of G < 9 stars were flagged (2026-12-12; settings in
    `SPIKES["distant_spike"]`). Earlier outputs: `_superseded-2026-12-12-*` in the
    same folder.
  - Completeness on spikes at 0.3 of the old radius: 0.92 (0.80 before).
  - 293 detections not in master_l3 (397 before the flag), 1.75 times the density of
    the control ring, or 1.25 [1.00, 1.66] away from mask edges, which cut sources. No lead candidates. "Purity" is renamed "light confirmed in
    another band", because star light passes that test.
  - Validation repeated with test sources on each star's own spikes
    (`own_spike_offsets`), in `data/processed/fornax-a/spikes-detector-own-spikes/`.
    Trust rule, area, detections and classes are unchanged. Only the angle to the
    nearest spike differs.
  - **Current run: `data/processed/fornax-a/spikes-detector-long-spikes/`.** Long-spike
    flags follow each star's own spikes and include a G 7.15 star outside the field
    (`data/external/fornax-a/gaia_bright_margin.parquet`, 9 rows, receipt beside it).
    The `summary_*.json` files are from this run. The `cutouts/` of both later runs are
    hard links to those in `spikes-detector/`. Their images are valid, but their
    long-spike flag bits are the old ones.
  - The saved stamps, grids and stack images were made again and all match. Their
    input records are written.
  - Stars in detector gaps (7 fitted pairs) keep the full old mask.
  - Corrected: the over-subtraction of 1–1.6 pixel errors first reported on the
    spikes of G = 9–13 stars (330–640 px) was a measurement error. The median
    crest is +0.07 pixel errors.
  - Not done: field 1061 with this model (only one of its F158 L2 exposures is on disk).
- **The uncatalogued detections vetted (2026-12-12).** Code:
  `src/roman_psf/newzone.py`, step `spikes newzone`, tests `tests/test_newzone.py`.
  Report: [reports/fornax-a-newzone-vetting.md](reports/fornax-a-newzone-vetting.md).
  Numbers, settings (seed 20261212) and input hashes:
  `reports/fornax-a-spikes/summary_newzone.json`. Classes:
  `configs/fornax-a-newzone-classes.json`. Outputs:
  `data/processed/fornax-a/newzone-vetting/_long-spikes/`.
  - 232 of 293 real (217 also seen in other bands, 11 untested, 4 not confirmed), 41
    artefacts, 11 smooth galaxy light, 9 unclear. Nothing new or anomalous. Of the
    eight objects for a closer look, four are in the released sky. 26077, a very red
    galaxy pair (51.08963, −36.94779), was added after the download.
  - First list (397, before the flag): 292 real.
  - Download: 21 F062/F146/F213 cal files, 4.5 GB, manifest
    `mast-1060-newzone-cal.json`, receipts `receipts-l2-cal-newzone.json`.
  - 96 of the 293 are cut by a mask edge (`cut_by_mask_edge` in `vetting.csv`).
  - Blind second look done (2026-12-28, below).

# Blind second look at the 293 detections (2026-12-28)

- Code: `src/roman_psf/blindlook.py`, steps `build`, `third` and `score`; tests in
  `tests/test_blindlook.py`.
- Protocol and results: [reports/fornax-a-newzone-blind-look.md](reports/fornax-a-newzone-blind-look.md).
  The protocol was committed before the set existed (fd0f4ef), and the key's SHA-256
  before any review (8fb649c).
- Numbers: `reports/fornax-a-spikes/summary_blind_look.json`. Seed 20261229; the third
  look uses 20261232.
- Outside Git, in `data/processed/fornax-a/newzone-blind/`:
  - `set/`: 353 panels in 7 batches, 83 MB
  - `third/`: 40 panels
  - `key/`: `key.json` and `third_key.json`, never given to reviewers
  - `answers/`: as returned
  - `reviewer_prompt.txt`
  - `_failed-build-2026-12-28/`: 28 panels of a first build that stopped. Nobody saw
    them, and they can be deleted.
- Results:
  - Real against not real: 89.8% agreement, kappa 0.70 [0.57, 0.80].
  - Full classes: 76.8%, kappa 0.66.
  - Controls: 0 of 20 catalogued sources called not real; 3 of 39 empty positions
    called real.
  - Majority real share with the third look: 78.2% [70.9, 84.2]; 73.4–83.6% between
    the two looks. By the fixed rule, the 79% stays.
  - The shortlist does not change side.
- 206865 is a flagged bad pixel: one detector pixel, every band. 336716 is real, with
  a hot pixel beside it. The first push (75de741) called 336716 a hot pixel, which was
  wrong. Both are corrected in the report, and the corrected count is also 229.
- Review fixes: `_cut` now keeps its window for centres off the cut-out (4 empty
  controls were affected, all answered right). `score` reports "incomplete" when a
  disputed detection lacks a third answer.
- Follow-up 2026-12-29, light at more than one detector position (`src/roman_psf/detpos.py`):
  - Numbers in `reports/fornax-a-spikes/summary_detector_positions.json`.
  - Table in `newzone-vetting/_long-spikes/positions/`.
  - Errors are scaled per band by the S/N scatter at empty positions near the stars
    (1.2–2.0). That scatter holds sky-annulus noise, faint sources and star light; it
    is not shown to be a fault of the L2 error arrays.
  - Sensitivity: with no scaling, or the off-spike scale, none of the 217 is flagged
    either.
  - Of the 217 band-confirmed real detections, 211 are at two or more positions,
    6 cannot be tested and 0 are defects. Off spikes, 2.5% of empty positions pass.
  - To settle the 6: 21 cal files, about 4.5 GB, would cover only one of them.
    Nothing was downloaded.
