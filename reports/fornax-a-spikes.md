# Fornax A: subtracting bright stars and their diffraction spikes (F158)

Code: `src/roman_psf/spikes.py`, run as `python -m roman_psf spikes all`
(steps `model`, `fit`, `validate`, `products`, `report`). Tests:
`tests/test_spikes.py`, which uses small synthetic images. Numbers below come
from `reports/fornax-a-spikes/summary.json`, which the `report` step writes.
Large outputs stay outside Git, in `data/processed/fornax-a/spikes/`.

**Goal.** Subtract the bright-star PSF, including its 12 diffraction spikes,
from the 128 F158 L3 mosaics. The aim is to search the sky that
`firstlook.bright_star_mask` currently discards (radius 6″·2.5^((16−mag)/2),
capped at 90″), without inventing or erasing real sources.

**Short answer.**
- **Current model (2026-12-12):** each star gets its own STPSF from the
  detectors that observed it, plus a small correction and core residual learned
  from other stars. See "Products with the detector-dependent model". Against
  the first (hybrid) model in Fornax A:

| | hybrid | detector-dependent |
|---|---|---|
| spike residual, 30–100 px, median hold-out star | 1 | 0.54 |
| completeness on spikes, 20–23 mag, 0.3 of the old radius | 0.80 | 0.92 |
| sky released, of 73.6 arcmin² the old mask removed | 12.2 (17%) | 18.4 (25%) |
| detections not in master_l3, per arcmin² released | 28.6 | 16.0 |
| those judged real by eye | not checked | 232 of 293 (79%) |

- 293 detections in the released sky are not in master_l3. **None passes the
  firstlook lead criteria.** They were checked one by one:
  [fornax-a-newzone-vetting.md](fornax-a-newzone-vetting.md).
- **Changed on 2026-12-12:** the long spikes of the brightest stars are now
  flagged. Before that, 21.4 arcmin² and 397 detections were released. The flags were
  later moved onto each star's own spikes (299 → 293 detections). See "Long spikes
  of very bright stars".
- **Mask edges add detections.** Sources cut by a mask miss their catalogue entry.
  Away from edges the released sky holds 1.25 [1.00, 1.66] times the control ring's
  density of uncatalogued detections, not 1.75. See "Sources cut by a mask edge".
- **The "purity" of earlier versions was not a purity.** It is the share of
  detections with light in another band, and spike light passes that test. It is
  now called "light confirmed in another band".
- The released area is uncertain (95% CI 10.3–37.3 arcmin² from the mask geometry).
  The sparse test supports it: 19.8 [4.5, 34.2] arcmin². It gave 5.5 before its test
  sources were moved onto each star's own spikes.
- **The sections from "PSF model" to "Split spike" describe the hybrid**, unless
  they say otherwise. The second field still uses it.
- **Hybrid follow-ups (2026-12-11), see "Validation follow-ups":**
  - Sparse injections remove the dense grid's +9% star-amplitude bias.
    Completeness does not change; close-in flux bias does.
  - On stars it was not derived from, the trust rule keeps completeness
    (≥ 0.88 × blank) but lets through 2–4 × the control ring's density of
    detections.
  - The usable area has a bootstrap 95% CI of 3–29 arcmin².
  - Light confirmed in another band: ≥ 0.97 of the off-spike residual detections
    and 0.58 of the on-spike ones. This is not a share of real sources.
  - A model rebuilt on the detector-dependent STPSF beats the hybrid on the
    61 hold-out stars: spike residuals fall by 46% at 30–100 px and 27% at
    100–300 px (median star).
  - The method holds in a second field at another roll (program 1061). The
    Fornax hybrid, turned to that roll, matches the field's own inside 30 px
    and is 7–9% worse on spikes at 30–300 px.

## Data and targets

- **Targets.** 687 targets, built as in `firstlook._context`: 575 Gaia stars
  with G < 17, plus 325 bright Roman point sources, of which 213 were merged
  into their Gaia counterpart. 406 of them touch at least one F158 mosaic,
  giving 529 star–mosaic pairs.
- **Recorded per pair.** The target's magnitude and its source (Gaia G or
  F158 Kron), whether the core is saturated, the core radius, and the skycell
  of every mosaic it touches.
- **Saturated cores.** The mosaics have no DQ plane. Saturated cores are NaN
  in `data`, so the fit masks the NaN core plus a 4 px margin.
- **Roll.** All 128 mosaics come from a single roll:
  - PA_V3 is 182.58–182.70° over every exposure, with at most 0.12° spread
    within one mosaic.
  - Each mosaic is a coadd of 2–56 exposures from 1–8 detectors.
  - Detector orientations differ by about 2°, but they map to the same sky
    spike angles.
  - The model still averages over each mosaic's exposure rolls, in 0.04°
    groups, weighted by exposure count.

## PSF model

1. **STPSF 2.3.1.** F158 on WFI07, with reference data 2.3.0 and a 5000 K
   source.
   - An inner grid (257 px field, oversampled ×4) and an outer grid
     (1601 px field, oversampled ×2) are blended between 200 and 240 px.
   - Each grid is convolved with the detector pixel, then mapped to the sky
     through the exposure's GWCS Jacobian and resampled onto the 0.055″
     mosaic grid.
   - The model runs out to 1560 px (86″).
   - STPSF spike angles are 14.5, 51.1, 76.6, 109.4, 135.2 and 170.5°, plus
     180°.
2. **Empirical stack.**
   - 123 isolated Gaia stars with G 8–15.5 supply the wings and spikes, out to
     1024 px. 60 unsaturated F158 16–19 point sources supply the core.
   - Each star is normalised by its STPSF fit amplitude. Other sources are
     masked.
   - Each group is combined with an inverse-variance weighted, 3σ-clipped mean.
   - The core-star stack (81 × 81 px) is merged into the centre of the
     wing stack: inverse-variance mean where both have at least 3 stars,
     core stars alone where the wing stack has none. In this run both
     covered all 6,561 central pixels.
3. **Correction to STPSF**, measured from the stack:
   - The data spikes sit up to about 0.5–1° away from the STPSF angles, so a
     per-spike angular warp δ(r) corrects that.
   - Per-spike crest flux factors correct the spike brightness. STPSF
     overpredicts some spikes, most of all the 170°/350° pair.
   - A between-spike radial factor (about 1.2–1.5 at 50–450 px) corrects the
     sky between spikes. It is held constant beyond 450 px, where it becomes
     degenerate with the background plane.
4. **Hybrid (final) model.** The stack alone inside 120 px, a linear taper
   from 120 to 180 px, and STPSF plus the correction beyond 180 px.

### Hold-out comparison

The correction and the stack were built from half A (alternate stars in G
order: 62 wing stars, plus 30 of the core stars) and tested on half B (61
stars). The table gives the median
robust residual RMS in units of the pixel `err`.

| model | spike 8–30 px | between 8–30 | spike 30–100 | between 30–100 | spike 100–300 | between 100–300 | spike 300–700 | between 300–700 |
|---|---|---|---|---|---|---|---|---|
| STPSF | 14.08 | 14.24 | 8.44 | 1.60 | 1.49 | 0.56 | 0.68 | 0.49 |
| STPSF + correction | 8.56 | 15.62 | 6.22 | 1.55 | 1.20 | 0.54 | 0.66 | 0.50 |
| empirical stack | 4.92 | 9.15 | 4.47 | 1.32 | 1.19 | 0.55 | 0.66 | 0.50 |
| **hybrid (chosen)** | 5.11 | 9.17 | 4.59 | 1.33 | 1.23 | 0.54 | 0.66 | 0.49 |

- Inside 100 px, the correction removes about 40% of the STPSF spike
  residual (14.1 → 8.6) and the empirical core removes about 65% (→ 4.9–5.1).
  Merging the core stars brought the 8–30 px spike value down from 5.9 to
  5.1 (hybrid).
- Beyond 100 px all models agree to within 0.1. The between-spike RMS of
  about 0.5 means the L3 `err` plane overestimates the noise there by about 2×.
- The hybrid matches the empirical stack within the stack's footprint. Beyond
  the stack (1024 px) it falls back to STPSF plus the correction.
- **Model-uncertainty plane.** It is err² + (f·model)², with f calibrated on
  the hold-out:
  - On spikes, f = 0.1, 0.5, 1.0 and 1.0 in the four radial bins.
  - Between spikes, f = 0.2, 0.2, 0 and 0.
  - f = 1 on spikes beyond 100 px means the spike residual there is
    comparable to the spike itself. Those pixels are flagged
    `model_dominated`.

## Fitting and subtraction

- **Fit.** Each star is fitted for amplitude, subpixel centre and a plane
  background:
  - The fitter searches the centre (Nelder–Mead on a 30k-pixel subset) and
    solves amplitude plus plane by linear least squares on up to 120k pixels.
  - Pixel weights are σ² = err² + (0.1·A·P)².
  - Masked pixels: the NaN core plus 4 px, off-spike catalogue sources, and
    other target stars.
  - Outliers are clipped at 4σ, grown by 2 px, for up to 3 iterations.
- **Subtraction radius.** The model is subtracted out to where its spike crest
  falls below 0.1 × the sky σ, capped at 1560 px.
- **Result.** 514 of 523 star–mosaic pairs in 113 mosaics fitted. The 9
  failures keep the old mask.
- **Products** (5.5 GB in `data/processed/fornax-a/spikes/cutouts/`): 523
  ASDF cut-outs. Each carries:
  - Arrays: data, residual, model and model_uncertainty, plus the original
    err, weight and context.
  - A flags plane with bits 1 = no data, 2 = inside the trust radius,
    4 = model dominated, 8 = beyond the model and 16 = core margin.
  - Metadata: the GWCS of the cut-out, the star's fit parameters, and
    provenance (the mosaic SHA-256 from the download receipts, plus
    settings).
- **Other outputs.** Fit parameters are in `fits/*.json`. Software versions
  and settings for every step are in `run_manifest.json`.

## Validation

### (a) Injection-recovery

- **What was injected.** 20,136 sources around 50 stars, before the fit:
  - The stars are every target brighter than G 12.5 that falls on a mosaic,
    plus a magnitude-stratified random set of fainter ones.
  - Sources are point sources or small Sérsic n = 1 galaxies (r_e 0.1–0.3″),
    at F158 20–27.
  - They are placed at 0.1–1.0 × the old mask radius, both on spikes and
    between them, in 4 realisations per star.
  - The random generator of each star is seeded with 20261210 plus a
    SHA-256 digest of its id, so a rerun reproduces it exactly. The seeds
    are recorded in `validation.json`.
  - 4,836 more were injected into 10 blank fields.
- **Detection.** The same photutils setup throughout: kernel FWHM 0.2″, 5σ,
  9 px, deblended.
- **Matching and photometry.** A detection matches an injected source within
  3 px. Photometry is a 5 px aperture with a 9–14 px annulus.
- **Blank-field completeness** is 100%, 100%, 99%, 93%, 79%, 64%, 30% and 1%
  at mag 20–27. The tests below use mag 20–23, where blank completeness is
  ≥ 90% (98.1% on average).

Completeness at 20–23 mag, by radius as a fraction of the old mask radius:

| r / r_old | 0.1 | 0.2 | 0.3 | 0.45 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|
| on spike, subtracted | 0.55 | 0.76 | 0.80 | 0.90 | 0.88 | 0.94 | 0.96 |
| on spike, no subtraction | 0.25 | 0.50 | 0.56 | 0.74 | 0.82 | 0.91 | 0.95 |
| between, subtracted | 0.71 | 0.93 | 0.96 | 0.97 | 0.97 | 0.97 | 0.98 |
| between, no subtraction | 0.47 | 0.85 | 0.93 | 0.95 | 0.97 | 0.96 | 0.98 |

- **Flux bias** of recovered sources (median): −0.8% to −0.1% after
  subtraction.
- **Position error** (median, subtracted): 0.025–0.027″ at mag 20–26;
  0.08″ at mag 27.
- **Outside the per-star trust radius:**
  - Completeness at mag 20–23 is 98.0% after subtraction: 97.2% on spikes
    and 98.7% between.
  - Without subtraction it is 96.4%.
  - Blank sky is 98.1%.
  - Median flux bias is −0.1%.
- See `data/processed/fornax-a/spikes/figures/injection_recovery.png`
  (generated, kept outside Git).
- **Caveat.** The injection grid is dense: dozens of sources per star, none of
  them masked. With that many sources present, the fitted star amplitude rises
  by a median of 9% (95th percentile of |change| 54%), most for the fainter
  stars. Recovered fluxes
  stay unbiased because the local-annulus photometry absorbs the change. Real
  unmasked sources near a star are far sparser, so this overstates the effect
  on the real fits. A fit that masks Roman detections iteratively would
  remove it.

### (b) False positives

- **Baseline.** Detections in the subtracted zones were compared with blank
  sky and with a control ring at 1.0–1.2 × r_old, pooled over the stars.
  firstlook already treats that ring as usable.
- **Detections missing from master_l3**, per arcmin²:

  | where | per arcmin² |
  |---|---|
  | blank fields (validation) | 6.0 |
  | blank sky in the full products | 6.5 |
  | control ring | 18.3 |
  | newly usable zones, all (union) | 28.6 |
  | newly usable zones, more than 2° off a spike axis | 14.8 |

  The excess next to stars is present in the *unsubtracted* image too:
  576 detections without subtraction, against 443 with it, between the trust
  radius and r_old. So it reflects how complete master_l3 is next to bright
  stars, not something the subtraction creates. The trust test therefore uses
  the control ring as its reference.
- **Angular histogram.** Detections not in master_l3 in the newly usable zones
  cluster on the spike axes:
  - 193 of 350 (55%) lie within 2° of a spike, where a uniform spread would
    put 13%.
  - The remaining 157 give 14.8 per arcmin² (in the 87% of the area more than
    2° off a spike), below the control ring's 18.3.
  - So the spike residuals still produce spurious detections. Treat any
    detection within 2° of a spike axis in these zones as a likely artefact.

### (c) Hold-out residual RMS

See the table above.

### (d) Cross-check against external catalogues

- **Validation zones** (between the trust radius and r_old, subtracted
  image): 443 detections are not in master_l3. 17 of them are in Legacy DR10
  and none is in Gaia DR3.
- **Full products, newly usable zones:** 350 detections are not in master_l3.
  22 of them (6.3%) are in Legacy and none is in Gaia. For comparison, 7.8% of
  blank-sky non-master detections are in Legacy.
- **Other direction:** 618 Legacy/Gaia entries fall inside the new zones
  (counted per mosaic), and all but 8 have a Roman master source within 1.5″.
- **VHS** is cached for only one object (#1102825), so it was not used.

## Trust radius

- **Per-star rule.** For each star, the trust fraction is the smallest tested
  r/r_old from which every larger fraction passes three tests:
  1. On and between spikes, completeness at mag 20–23 is ≥ 0.8 × blank.
     Each sector needs at least 2 test injections in the ring; with fewer the
     test is inconclusive and the radius fails, so the mask stays (21 of the
     per-star tests were inconclusive).
  2. The median flux bias is ≤ 10%.
  3. In the ring that becomes usable, the density of detections missing from
     master_l3 is ≤ 3 × the control ring. The ring fails only if it also
     holds at least 3 excess detections.
- **Rule in magnitude.** The 90th percentile of the per-star fractions in
  magnitude bins, interpolated in magnitude:

  | G (median of bin) | 7.3 | 11.2 | 12.2 | 13.8 | 15.5 | 16.7 |
  |---|---|---|---|---|---|---|
  | trust radius / r_old | 1.00 | 0.80 | 1.00 | 0.84 | 0.80 | 1.00 |

  The faintest bin went from 0.45 to 1.00 once inconclusive sectors stopped
  passing: these stars have small masks, so their rings hold few on-spike
  injections.

- **Final radius.** trust_px = clip(fraction(mag) × r_old,
  max(10 px, r_in + 10 px), r_old).
- **Why it is conservative.** The individual fractions spread from 0.2 to 1.0
  at every magnitude, and the 90th percentile keeps the old mask wherever any
  tenth of the stars needs it.
- **Main failure modes.** In order:
  1. Spike-residual detections (point (3) above).
  2. Ghosts and the halo of the G ≈ 7 stars. The G = 7.3 star shows a ghost
     arc; see `figures/contact_bright.png`.
  3. Neighbouring bright stars.

## Usable area and new detections

- **Area (union).** Skycells overlap in their margins. Each sky position is
  counted once, in the covering mosaic whose centre is nearest
  (`ownership_mask`, decided on a 10 px grid). Detections are counted the same
  way, so densities use matching areas and counts.
  - The old mask removed 73.6 arcmin² of sky.
  - The trust rule makes 12.3 arcmin² of that usable again (17%), and
    61.3 arcmin² stays masked.
  - Summed per mosaic instead, the figures would be 13.6 of 85.7 arcmin².
- **Detections.** The newly usable zones hold 4,931 detections; 4,581 of them
  are in master_l3.
  - Overall density is 403 per arcmin², against 377 in blank sky.
  - Of the 350 that are not in master_l3, 55% lie on spike axes; see (b).
- **firstlook lead criteria, F158 analogues:**
  - `unmatched_bright` requires all of: compact, S/N > 20, at least 2 mag
    brighter than the local Legacy r depth, no external source within 1.5″,
    inside Legacy coverage, outside resolved galaxies and the NGC 1316 mask,
    and not model dominated. **0 candidates pass.**
  - `external_without_roman` covers Legacy (r < 22, S/N > 10, maskbits 0)
    and Gaia (18 < G < 20.5) sources in the new zones with no Roman source
    within 1.5″. **0 pass**: the 8 external sources without a master match
    are all Legacy sources fainter than r = 22 (the brightest, r = 22.17, has
    maskbits set).
- **No new leads.** The candidate tables are in `data/processed/fornax-a/spikes/`
  (outside Git): `new_zone_candidates.csv` (350 rows) and the two (empty)
  lead lists.

## Validation follow-ups (2026-12-11)

These checks answer the PR #5 review table. Code: `src/roman_psf/spike_stats.py`.
Steps: `spikes validate-sparse`, `geometry`, `stats`, `confirmed-light` (then
called `purity`), `baseline`,
`transfer`. Outputs are outside Git, in `data/processed/fornax-a/spikes/`.
Superseded outputs are in `_superseded-2026-12-11/`.

### Hold-out radius

- **Change.** The hold-out diagnostic now cuts out 704 px and renders the
  model over the whole cut-out, corners included.
- **Effect.** Only the 300–700 px bin changes:
  - hybrid/empirical/combined: 0.66 → 0.62;
  - STPSF: 0.68 → 0.66.
- **Unchanged.** The systematic table that sets the model uncertainty planes
  is identical, so the products do not change.

### Sparse injections

- **Setup.** Two sources per realisation; every slot is used once, with at
  most 30 realisations per star. Mags 20–23.
- **Size.** 1,380 realisations, 5,250 injections near stars, plus the same
  2,430 blank-field injections.
- **Star amplitude.** The fitted star amplitude changes by a median of
  +0.07% (95th percentile of |change|: 2.0%). The dense grid gave +8.6%
  (54%).
- **Completeness.** Unchanged within the noise:

  | r/r_old | 0.1 | 0.2 | 0.3 | 0.45 | 0.6 | 0.8 |
  |---|---|---|---|---|---|---|
  | on spike, sparse | 0.52 | 0.74 | 0.77 | 0.92 | 0.90 | 0.98 |
  | on spike, dense | 0.55 | 0.76 | 0.80 | 0.90 | 0.88 | 0.94 |
  | between, sparse | 0.78 | 0.94 | 0.97 | 0.97 | 0.98 | 0.98 |
  | between, dense | 0.71 | 0.93 | 0.96 | 0.97 | 0.97 | 0.97 |

- **On-spike flux bias close in.** This is what the dense grid got wrong:

  | r/r_old | sparse | dense |
  |---|---|---|
  | 0.1 | −0.8% | −8.4% |
  | 0.2 | −1.8% | −3.4% |

  From 0.3 outwards both are within 1.5%.
- **Trust rule from sparse injections.** Fractions 1.00, 1.00, 1.00, 0.84,
  0.80, 0.88 at G 7.3, 11.2, 12.2, 13.8, 15.5, 16.7. The dense rule was 1.00,
  0.80, 1.00, 0.84, 0.80, 1.00.
- **Products** still use the dense rule.

### Independent trust test

- **Split.** The 50 validation stars are split 25/25 by a SHA-256 hash of
  the star id (salt `trust-split-v1`).
- **Method.** The rule is derived on one half and scored on the other.
- **Rings.** Injections sit only at the ring fractions. A star whose trust
  fraction falls inside a ring is scored on the whole ring, which is slightly
  stricter than the zone actually released.
- **Thin sectors.** As in the derivation, every released ring needs at least
  2 test injections on spikes and 2 between them. A star with a thinner
  sector, or with no recovered source for the flux bias, is inconclusive and
  is not counted as passing. The first version let such a star pass on the
  sectors it had (`_superseded-2026-12-11/stats_before_minsector.json`).
- **Per ring.** As in the derivation, completeness on and between spikes,
  flux bias and false detections are tested in each released ring
  separately. A star passes only if every released ring passes; a failing
  ring makes it fail even if other rings are thin. The pooled values in the
  table are diagnostics.
  - The first version pooled the rings, so a good outer ring could hide a
    failed inner one (`_superseded-2026-12-11/stats_before_perring.json`).
- **Results.** "Pass / inconclusive / fail" counts the stars by whether they
  meet their own tests at the released radius. "FP / control" is the density
  of detections missing from master_l3, against the control ring.

| injections | direction | on-spike compl. (× blank) | between (× blank) | stars pass / inconclusive / fail | FP / control |
|---|---|---|---|---|---|
| dense | A → B | 0.86 (0.88), n=634 | 0.94 (0.96) | 17 / 1 / 7 of 25 | 2.4 |
| dense | B → A | 0.96 (0.98), n=416 | 0.99 (1.00) | 20 / 1 / 4 of 25 | 2.1 |
| dense | in-sample | 0.95 (0.97) | 0.97 (0.99) | 36 / 1 / 7 of 44 | 1.9 |
| sparse | A → B | 0.95 (0.97), n=99 | 0.96 (0.98) | 19 / 2 / 4 of 25 | 2.4 |
| sparse | B → A | 0.99 (1.01), n=120 | 0.98 (1.00) | 16 / 1 / 4 of 21 | 3.8 |
| sparse | in-sample | 0.97 (0.99) | 0.97 (0.98) | 28 / 2 / 5 of 35 | 2.5 |

- **What holds.** Completeness and flux hold out of sample: ≥ 0.88 × blank,
  with a median flux bias below 0.5%.
- **What does not.** Released zones hold 2–4 × the control ring's density of
  detections missing from master_l3.
  - 16–28% of held-out stars fail their own tests at the released radius.
  - Another 4–8% are inconclusive.

### Bootstrap by star

- **Method.** 500 resamples of stars and blank fields, seed 20261211.
- **Areas.** The rule's usable area comes from the mask geometry, at 5 px
  cells: 12.83 arcmin² for the dense rule. The products give 12.25, because
  they also drop fit cores and pixels beyond the model.
- **Product densities** divide the products' detections by the products' own
  valid area, per star. The rebuilt masks equal the recorded areas pixel for
  pixel in all 113 mosaics. The first version used the geometry area, which
  made the new-zone densities 4.5% low (27.3 and 14.1).

| quantity | dense rule | sparse rule |
|---|---|---|
| trust fraction, G 7.3 | 1.00 [0.60, 1] | 1.00 [0.94, 1] |
| trust fraction, G 11.2 | 0.80 [0.56, 1] | 1.00 [0.81, 1] |
| trust fraction, G 12.2 | 1.00 [0.87, 1] | 1.00 [0.95, 1] |
| trust fraction, G 13.8 | 0.84 [0.68, 1] | 0.84 [0.69, 1] |
| trust fraction, G 15.5 | 0.80 [0.60, 1] | 0.80 [0.62, 1] |
| trust fraction, G 16.7 | 1.00 [0.45, 1] | 0.88 [0.66, 1] |
| usable area (arcmin², of 73.6) | 12.8 [3.0, 29.0] | 7.1 [1.3, 13.4] |
| on-spike completeness, 0.3 r_old | 0.80 [0.66, 0.88] | 0.77 [0.65, 0.89] |
| on-spike completeness, 0.45 r_old | 0.90 [0.79, 0.95] | 0.92 [0.87, 0.99] |
| non-master detections per arcmin², new zones | 28.6 [21.7, 38.4] | — |
| same, > 2° off a spike | 14.8 [11.0, 20.4] | — |
| control ring, in the products | 21.0 [12.2, 29.2] | — |
| new zones / product control ring | 1.36 [0.94, 2.28] | — |
| control ring, validation crops | 18.3 [12.1, 25.4] | 18.3 [12.1, 25.4] |

- **Product densities.** These come from the products, which were made with
  the dense rule; that rule's new zones differ from the sparse rule's, so the
  sparse column gives none.
- **Uncertainty.** The usable area is uncertain by a factor of about 4 either
  way. The rule is a 90th percentile per magnitude bin, resting on about 8
  stars per bin.

### Light confirmed in another band

This was called "purity". It is not the share of real sources, because star light
also appears in other bands.

- **Method.**
  - Forced photometry on the F146 and F213 L2 `_cal` exposures, which are
    independent of the F158 mosaics. A detection counts as confirmed at S/N ≥ 3.
  - The photometry is a point-mirror difference through the star, which
    cancels the halo and spike light in the unsubtracted L2 images.
  - Random positions at the same star, radius and spike class give the chance
    rate. S/N-matched master_l3 sources give the rate for real sources.
  - The spike class and the random positions use the production model's spike
    directions. The first version used the uncorrected STPSF's; redoing the
    controls changed on-spike chance from 0.110 to 0.100 and the on-spike share
    from 0.57 to 0.58.
  - Share = (c_test − c_chance) / (c_real − c_chance), bootstrapped by star.
- **Coverage.** 191 of the 350 new-zone non-master detections are covered by
  local L2 (321 exposures).

| set | confirmed | corrected for chance [95% CI] |
|---|---|---|
| off spike (> 3°), n = 87 | 0.92 | 1.06 [0.97, 1.24] (read as ≥ 0.97) |
| on spike, n = 104 | 0.55 | 0.58 [0.43, 0.74] |
| all | 0.72 | 0.79 [0.70, 0.94] |
| master_l3, S/N matched | 0.87 | (reference) |
| random, off spike | 0.09 | (chance) |
| random, on spike | 0.10 | (chance) |

- **Overall share.** It is defined only when both the on-spike and the
  off-spike class have a calibrated share. Here both do, in every bootstrap
  draw (0 of 1000 undefined).
- **Off-spike detections** have light in another band as often as real sources.
- **On-spike detections:** 58% have such light. At least the rest are spike
  residuals, as the angular histogram suggested.

### Detector-dependent STPSF baseline

- **Model.** For each covering F158 cal exposure, an STPSF stamp is made for
  its detector, at the nearest point of a 3×3 grid across the detector. Each
  stamp is placed with that exposure's own GWCS Jacobian at the star, and the
  stamps are averaged with exposure-time weights.
  - The result is at the true sky orientation and already averages the
    exposure rolls. It is therefore evaluated in the sky frame, with no
    further roll averaging.
  - The WFI07 outer grid and the smooth correction are turned from the
    reference roll to the mosaic's roll.
  - The stack, the base STPSF and the hybrid are handled as before.
  - Mosaic mean PA_V3 minus the reference is 0.02–0.09°, and the PA_V3
    spread within one mosaic is at most 0.12°. So the earlier double roll
    turn changed little in this field.
- **Star set.** All 61 hold-out stars. Every covering F158 cal file is now on
  disk: 191 files (41.0 GB) were added, with receipts in
  `data/processed/fornax-a/receipts-l2-cal-holdout.json`. Every model is
  compared on the same stars.
- **Earlier versions,** kept in `_superseded-2026-12-11/`:
  - A first version used the 44 stars with any coverage, so 35 of them got a
    model averaged over only some of their exposures.
  - A second used the 9 fully covered stars, with the double roll turn.
- **Results.** Median residual RMS (err units), 61 stars:

| bin (px) | STPSF WFI07 | detector STPSF | hybrid | stack core + det. STPSF | same + correction | stack < 30 px + det. STPSF | same + correction |
|---|---|---|---|---|---|---|---|
| spike 8–30 | 14.08 | 5.42 | 5.11 | 4.87 | 5.49 | 6.53 | 6.65 |
| between 8–30 | 14.24 | 9.88 | 9.17 | 9.34 | 9.26 | 10.47 | 11.06 |
| spike 30–100 | 8.44 | 2.62 | 4.59 | 4.38 | 4.76 | 2.74 | 4.06 |
| between 30–100 | 1.60 | 1.31 | 1.33 | 1.32 | 1.33 | 1.26 | 1.33 |
| spike 100–300 | 1.49 | 0.99 | 1.23 | 1.14 | 1.22 | 1.00 | 1.19 |
| spike 300–700 | 0.66 | 0.66 | 0.62 | 0.66 | 0.62 | 0.66 | 0.62 |

- **Per-star ratios to the hybrid** (median; stars where the model is better):
  - Detector STPSF on spikes: 0.62 at 30–100 px (58 of 61), 0.87 at
    100–300 px (47 of 61), 1.01 at 8–30 px (18 of 37), 1.04 beyond 300 px.
  - Stack core + detector STPSF (120–180 px taper): 0.99 (41 of 61) and
    0.96 (43 of 61).
  - Stack < 30 px + detector STPSF: 0.61 (59 of 61) and 0.87 (46 of 61),
    but 1.25 at 8–30 px (8 of 37) and 1.16 between spikes at 8–30 px.
- **Reading.**
  - The detector-dependent STPSF is clearly better on the spikes from 30 to
    300 px.
  - With the hybrid's taper the stack hides most of that gain.
  - Moving the taper in keeps the gain but costs about 25% at 8–30 px.
  - The Fornax smooth correction, measured against the WFI07 STPSF, undoes
    most of the gain.
- **Next step.** Remeasure the stack and the correction as residuals from the
  detector-dependent model, then blend. Done, see the next section.
- **Coverage.** The 26 cal files still missing then (5.6 GB) are now on disk,
  so every fitted star–mosaic pair has all its covering F158 exposures.

### Model rebuilt on the detector-dependent STPSF

Code: `src/roman_psf/detector_model.py`, step `detector-holdout`. Outputs:
`data/processed/fornax-a/spikes/detector/`.

- **Per-star STPSF.** As in the baseline above, but the outer stamp (beyond
  200–240 px) is now per detector too. The grids are built directly in the
  reference-roll frame, with no interpolation between frames.
- **Stack.** Each half-A star (62 wing, 30 core) is fitted with its own STPSF.
  Clipping and averaging work on star − model, so a detector whose spikes
  differ is not rejected as an outlier.
- **Correction.** Spike warp and factors are measured on that stack against the
  mean of the same stars' models, with the same weights per pixel.
- **Core residual.** The mean of star − corrected model, tapered out at
  120–180 px as in the hybrid.
- **Adoption rule, fixed in the code before the first run.** Per-star ratios to
  the hybrid, 95% interval from a bootstrap over stars:
  - at 8–30 px, on and between spikes: median ≤ 1.02 and interval reaching 1 or
    less;
  - on spikes at 30–100 and 100–300 px: the whole interval below 1.

Median residual RMS (err units) on the same 61 half-B stars. The hybrid here
uses the fixed spike-angle step:

| bin (px) | STPSF WFI07 | detector STPSF | hybrid | det. STPSF + correction | **det. STPSF + correction + core** |
|---|---|---|---|---|---|
| spike 8–30 | 14.08 | 5.35 | 4.93 | 5.45 | **4.33** |
| between 8–30 | 14.24 | 9.90 | 9.07 | 9.61 | **7.16** |
| spike 30–100 | 8.44 | 2.73 | 4.61 | 2.44 | **2.63** |
| between 30–100 | 1.60 | 1.30 | 1.33 | 1.28 | **1.21** |
| spike 100–300 | 1.49 | 0.72 | 1.21 | 0.73 | **0.73** |
| spike 300–700 | 0.66 | 0.57 | 0.64 | 0.58 | **0.58** |

New model (last column) per star, with the number of stars where it is better:

| bin (px) | ratio to hybrid [95% CI] | better | ratio to detector STPSF [95% CI] |
|---|---|---|---|
| spike 8–30 | 0.76 [0.68, 0.96] | 28 of 37 | 0.70 [0.65, 0.88] |
| between 8–30 | 0.86 [0.79, 0.91] | 45 of 51 | 0.79 [0.73, 0.84] |
| spike 30–100 | 0.54 [0.50, 0.60] | 60 of 61 | 0.93 [0.90, 0.95] |
| between 30–100 | 0.95 [0.92, 0.97] | 51 of 61 | 0.97 [0.95, 0.99] |
| spike 100–300 | 0.73 [0.66, 0.76] | 61 of 61 | 1.00 [0.99, 1.01] |
| spike 300–700 | 0.96 [0.94, 0.98] | 56 of 61 | 1.00 [1.00, 1.00] |

- **It passes every check of the rule**, so it replaces the hybrid.
- **Where the gain comes from.** Beyond 100 px it is the detector-dependent
  STPSF; the learned parts add nothing measurable there. Inside 100 px the
  learned parts also help.
- **Spike angles.** The learned warp is at most 0.22° in any bin. Most of the
  misalignment the old correction fitted was detector differences.
- **Still above the noise.** Inside 30 px the residuals are 4–7 times the pixel
  errors.
- **Products.** Remade with this model, see the next section.

### Products with the detector-dependent model

Steps `detector-model`, `fit`, `validate`, `products`, `report`, `geometry`,
`validate-sparse`, `stats` and `confirmed-light`. Outputs:
`data/processed/fornax-a/spikes-detector/`; numbers:
`reports/fornax-a-spikes/summary_detector.json`. The hybrid's products stay in
`spikes/`.

- **Model.** Correction and core residual from all 123 wing and 60 core stars.
  Each of the 529 star–mosaic pairs has its own STPSF grid.
- **Stars in detector gaps.** 14 pairs (7 fitted) have no exposure covering the
  star's centre. They use the nearest detector edges. No hold-out star tests
  this, and the brightest (G = 8.6) fits worse than before. **The products keep
  the full old mask around all of them.**
- **Fits.** 517 of 523 pairs (514 before; none lost). Reduced χ² falls by 4–11%
  in the median of every magnitude bin. Against the catalogue positions
  (G > 13), the median offset falls from 0.54 to 0.03 px in y, and the scatter
  from 0.28 / 0.26 to 0.15 / 0.13 px (x / y).

**Injections** (completeness, 20–23 mag, 50 stars):

| r / r_old | on spikes: raw | hybrid | detector model | between: hybrid | detector model |
|---|---|---|---|---|---|
| 0.1 | 0.25 | 0.55 | 0.62 | 0.71 | 0.81 |
| 0.2 | 0.47 | 0.76 | 0.86 | 0.93 | 0.92 |
| 0.3 | 0.55 | 0.80 | 0.92 | 0.96 | 0.97 |
| 0.45 | 0.76 | 0.90 | 0.96 | 0.97 | 0.97 |
| 0.6 | 0.83 | 0.88 | 0.96 | 0.97 | 0.98 |

- Sparse injections agree: 0.77 → 0.94 on spikes at 0.3, and 0.92 → 0.97 at
  0.45.

**Trust rule and area** (brackets: 95% bootstrap over stars):

| quantity | hybrid | detector model, first | detector model, long spikes flagged |
|---|---|---|---|
| rule at G 7.3 / 11.2 / 12.2 / 13.8 / 15.5 / 16.7 | 1.00 / 0.80 / 1.00 / 0.84 / 0.80 / 1.00 | 1.00 / 0.60 / 1.00 / 0.68 / 0.78 / 0.88 | 1.00 / 0.60 / 1.00 / 0.84 / 0.78 / 0.88 |
| area released by the products (arcmin²) | 12.2 | 21.4 | 18.4 |
| area from the mask geometry, dense rule | 12.8 [3.0, 29.0] | 22.4 [15.5, 38.6] | 19.1 [9.8, 37.2] |
| area from the mask geometry, sparse rule | 7.1 [0.8, 18.1] | 5.5 [2.2, 29.4] | 5.5 [2.1, 27.9] |
| held-out stars failing, dense A→B / B→A | 7 of 25 / 4 of 25 | 5 of 25 / 4 of 25 | 5 of 25 / 6 of 25 |
| held-out density / control ring, dense | 2.4 / 2.1 | 1.4 / 1.6 | 1.9 / 1.6 |
| held-out completeness / blank on spikes, dense | 0.88 / 0.98 | 0.94 / 1.00 | 0.93 / 1.00 |
| held-out stars failing, sparse | 4 of 25 / 4 of 21 | 5 of 25 / 3 of 25 | 5 of 25 / 4 of 25 |
| held-out completeness / blank on spikes, sparse | 0.97 / 1.01 | 0.91 / 1.02 | 0.91 / 1.02 |

- **The products use the dense rule.** In these runs the sparse rule released less
  (no longer so, see "Spike angles of single stars"), because it
  kept the full old mask at G ≈ 11 and 0.98 of it at G ≈ 15.5. Its area did not
  improve with the new model. Each rule is a 90th percentile of about 8 stars
  per bin, so one or two stars decide it.
- So the gain in area is less certain than the gains in residuals and
  completeness.

**Detections.**

| quantity | hybrid | detector model, first | detector model, long spikes flagged |
|---|---|---|---|
| detections in the released zones | 4,931 | 8,767 | 7,551 |
| in master_l3 | 4,581 | 8,370 | 7,252 |
| not in master_l3 | 350 | 397 | 299 |
| those per arcmin² | 28.6 [21.7, 38.4] | 18.5 [14.7, 24.1] | 16.3 [12.8, 21.8] |
| control ring in the products, per arcmin² | 21.0 [12.2, 29.2] | 18.5 [9.9, 27.3] | 9.0 [7.2, 11.1] |
| new zones / control ring | 1.36 [0.94, 2.28] | 1.00 [0.68, 1.87] | 1.80 [1.45, 2.40] |
| judged real by eye | not checked | 292 (74%) | 238 (80%) |
| light confirmed in another band, on spikes | 0.58 [0.43, 0.74], n = 104 | 0.88 [0.78, 0.97], n = 61 | 0.87 [0.74, 0.97], n = 82 |
| the same, off spikes | 1.06 [0.97, 1.24], n = 87 | 0.96 [0.91, 1.01], n = 172 | 0.94 [0.87, 0.99], n = 188 |
| the same, all | 0.79 [0.70, 0.94] | 0.94 [0.89, 0.99] | 0.92 [0.85, 0.97], n = 270 |

- **Correction.** The first run seemed to hold no more uncatalogued detections in
  the released sky than in the control ring just outside the old masks (ratio
  1.00). That ring contained pieces of long spikes. Without them the released sky
  holds 1.8 times as many (1.25 away from mask edges, see below). The hybrid's ring was not cleaned, so its ratio is not
  comparable.
- The last column includes 21 more F062, F146 and F213 exposures. It is the run before
  the flags were moved. The current run gives 293 detections, 16.0 [12.7, 21.5] per
  arcmin², a control ring of 9.1 [7.3, 11.0] and a ratio of 1.75 [1.41, 2.27].

**Lead search.** No `unmatched_bright` candidate, and no Legacy or Gaia source
without a Roman match, in 50% more released sky than with the hybrid.

**Long spikes of very bright stars.** The model ends at 1,560 px, but the spikes
of the brightest stars go on. That light was left in the released sky around
other stars, and in the control ring.
- **Flag.** Pixels on a spike direction beyond 1,560 px are now flagged: G < 8 out
  to 7,000 px and 100 px to each side, G < 9 out to 4,000 px and 64 px. The light
  is not subtracted. Flagged sky is neither released nor searched.
- **Two effects.** The flag itself takes 0.35 arcmin² from the released sky. The
  larger loss comes from the rule: the control ring held 262 detections and now
  holds 146, which makes the test stricter at G ≈ 13.8 (0.68 → 0.84 of the old
  radius).
- **Detections.** 147 of the 397 are gone, among them all 26 pieces of long spikes,
  and 49 are new. Most of the other 121 are real sources in sky that is no longer
  released.
- **Moved onto each star's own spikes.** The first flags followed the mean spike
  directions. The brightness ridge of the long spikes was then measured in the mosaics
  at 1,560–7,000 px. It lies up to about 116 px from the mean directions, more than the
  half width. Each star's own offsets, measured in its model and held further out,
  mostly match it within 20 px. They are now used in every mosaic the spikes reach.
- **Stars outside the field.** The Gaia catalogue of the field ends at the mosaics. A
  query of a wider box (G < 9.5, 0.13° or more beyond them, ESA Gaia archive, 9 rows)
  found one more star that matters: Gaia 4854540344271657216 (G 7.15; 51.3036,
  −37.1527). The nearest image data is 4,205 px away, and faint spikes are visible there.
  It has no model, so its flags follow the mean directions. Two others (G 8.2 and 9.0)
  are too far away.
- **Result.** The trust rule is unchanged, and the released area is 18.35 arcmin² (18.36
  before). 8 of the 299 detections are gone and 2 are new, so 293 remain. Seven of the 8
  were judged to be galaxies or faint sources.
- **Light beside the flags.** Within about 10 px of a flag's edge, 12–20% of detections
  are uncatalogued. That moves with the edge, so it comes from sources cut by it, not
  from spike light. Beyond about 20 px the share is back to normal.
- **Limits.** The sizes were chosen on these same stars (3 with G < 9), so they
  are not tested independently. A first, narrower flag missed light out to about
  6,500 px.

**Sources cut by a mask edge.** A catalogued source cut by a mask gets a shifted
centre. It can then miss its entry in `master_l3` and count as uncatalogued. Every
detection now records its distance to the nearest unusable pixel and whether its
segment touches one. Numbers: `fornax-a-spikes/summary_edge_effect.json`.

| released sky | detections | uncatalogued | share |
|---|---|---|---|
| centre within 10 px of an edge | 1,106 | 127 | 11.5% |
| further in | 6,435 | 166 | 2.6% |
| segment touches an edge | 544 | 96 | 17.6% |
| does not touch | 6,997 | 197 | 2.8% |

| uncatalogued per arcmin² | released sky | control ring | ratio |
|---|---|---|---|
| all | 16.0 | 9.1 | 1.75 [1.41, 2.27] |
| without the sky within 10 px of an edge | 10.8 | 8.6 | 1.25 [1.00, 1.66] |

- So most of the excess over the control ring comes from mask edges. The rest is at
  the limit of significance.
- The detections near edges stay in the list, marked `cut_by_mask_edge` when their
  segment touches one. Most are real: they are parts of sources, not additions.

**Spike angles of single stars.** The first validation put its on-spike test sources
on the mean spike directions of all stars. Each star's own spikes were measured for
403 stars:

| distance from the star | stars | angle to the mean: median / 90% / largest | in pixels | brightness at the mean direction, relative to the crest: median / lowest 10% |
|---|---|---|---|---|
| 100 px | 403 | 0.41° / 0.96° / 1.71° | 0.7 / 1.7 / 3.0 | 0.97 / 0.82 |
| 300 px | 403 | 0.42° / 0.94° / 1.96° | 2.2 / 4.9 / 10.3 | 0.84 / 0.33 |
| 600 px | 207 | 0.33° / 1.19° / 2.00° | 3.5 / 12.4 / 20.9 | 0.56 / 0.10 |

| test position (of the old radius) | 0.1 | 0.2 | 0.3 | 0.45 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|
| offset from the crest, median / 90% (px) | 0.7 / 1.9 | 0.8 / 2.4 | 1.1 / 3.0 | 1.1 / 4.2 | 1.7 / 5.9 | 1.8 / 8.0 | 2.0 / 9.2 |
| more than 2 px off | 9% | 16% | 23% | 28% | 41% | 45% | 48% |

- The 90th percentile is above 1.5 px at every test position. So many outer "on
  spike" tests were not on the crest.
- The subtraction itself was never affected, because each star has its own model.
- The search was limited to ±2°, so the largest offsets at 600 px are lower limits.

**The validation repeated on each star's own spikes.** `own_spike_offsets` follows
the 12 crests of each star's model outwards. On-spike test sources, the on/off class
of detections and the random controls now use them. Between-spike positions are
unchanged. Outputs: `data/processed/fornax-a/spikes-detector-own-spikes/`.
- **Positions.** The offset from the crest falls to 0.1–0.4 px (median) and 0.2–1.4 px
  (90th percentile). Larger ones remain where a spike splits in two.
- **Dense test: the trust rule is identical.** So are the released area (18.4 arcmin²)
  and all 674,359 detections. Only their angle to the nearest spike changes.

| completeness on spikes, 20–23 mag, dense, at r / r_old | 0.1 | 0.2 | 0.3 | 0.45 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|
| mean directions | 0.62 | 0.86 | 0.92 | 0.96 | 0.96 | 0.96 | 0.98 |
| own directions | 0.66 | 0.85 | 0.93 | 0.94 | 0.96 | 0.96 | 0.97 |

- **Sparse test: its rule now nearly equals the dense one.** It no longer keeps the
  full old mask at G ≈ 11 and G ≈ 15.5.

| quantity | mean directions | own directions |
|---|---|---|
| dense rule at G 7.3 / 11.2 / 12.2 / 13.8 / 15.5 / 16.7 | 1.00 / 0.60 / 1.00 / 0.84 / 0.78 / 0.88 | the same |
| sparse rule | 1.00 / 1.00 / 1.00 / 0.84 / 0.98 / 0.80 | 1.00 / 0.60 / 1.00 / 0.84 / 0.78 / 0.80 |
| area from the mask geometry, dense (arcmin²) | 19.1 [9.8, 37.2] | 19.1 [10.2, 37.0] |
| area from the mask geometry, sparse | 5.5 [2.1, 27.9] | 19.8 [4.5, 34.2] |
| held-out stars failing, dense A→B / B→A | 5 of 25 / 6 of 25 | 5 of 25 / 6 of 25 |
| held-out stars failing, sparse | 5 of 25 / 4 of 25 | 5 of 25 / 5 of 25 |
| held-out completeness / blank on spikes, dense | 0.93 / 1.00 | 0.89 / 1.01 |
| held-out completeness / blank on spikes, sparse | 0.91 / 1.02 | 0.89 / 1.02 |

- **Limits.** The sources were also drawn anew, and the sparse test has few per star.
  One or two stars can move its rule, so part of the change may be chance. The 95%
  range of the area is still wide.
- **Detections.** The same 299 uncatalogued ones, with the same classes, the same
  verdicts in other bands and the same shortlist. 13 of them change between on
  (< 2°) and off a spike: 93 are now on one (90 before). Judged real: 69% on spikes
  and 84% off, as before. Light confirmed in another band: 0.87 [0.70, 0.99] on
  spikes, 0.94 [0.88, 0.99] off and 0.92 [0.85, 0.97] for all.
- **So the misplaced test sources did not make the trust rule too generous.**

**The dark stripe.** The hybrid left a double stripe along the split spike pair
(76° and 256° here).
- Measured in 34 cut-outs (235 spikes) with 9 < G < 13, at 330–640 px. The sky
  level beside each spike is subtracted first, then the residual is divided by
  the pixel error.
- Within 2° of those two spikes the residual profile falls from 1.30 and 1.31 to
  0.37 and 0.44 pixel errors (RMS). The other ten spikes fall from 0.80–1.45 to
  0.27–0.78.
- The stripe was first seen in field 1061 (238.5°), which has not been redone.

**Correction (2026-12-12): no common over-subtraction.** This section first said
that all twelve spikes of these stars are over-subtracted by 1.0–1.6 pixel
errors. That was a measurement error, not a flaw of the model.
- The cut-outs keep the sky, about 15 pixel errors high. The residual was divided
  by the pixel error with the sky still in it. The error is larger on a spike, so
  every spike looked too dark.
- With the sky removed, the median crest is +0.07 [−0.04, 0.12] pixel errors.
- Single spikes do scatter: 68% lie between −1.5 and +0.7, and 20% are more than
  one pixel error too low.

### Saved intermediate files and left-out exposures (2026-12-12)

Added after the review of the pull request. No product changed.

- **Saved files now carry a record of their inputs.** STPSF stamps, star grids
  and the two lists of stack images each have an `.inputs.json` beside them:
  settings, STPSF and reference-data versions, the star's exposures with their
  Jacobians and weights, the roll, the neighbours and the catalogue's SHA-256.
  `detector-holdout` remakes a file whose record is missing or different.
  `detector-model` only reads the source run, so it stops instead. It also stops
  if the hold-out test was run with other model settings.
- **The finished run matches its inputs.** It is older than these records, so all
  of its saved files were made again and compared: the exposure lists, 712 star
  grids, 183 stack images and 324 STPSF stamps. All agree (stamps and images
  exactly, grids to 10⁻⁵ of the peak). Their records were then written.
- **Two star–exposure pairs were left out.** The footprint polygon holds the
  star, but the GWCS puts it just past the last pixel. That is 2 of 4,324 pairs.
  `members_off_detector.json` now lists them. More than 1 px off, or no position
  at all, stops the step.

| star | G | exposure | off the detector | exposures used |
|---|---|---|---|---|
| roman:871279 | 16.3 | `r0106001001001003001_0004_wfi02_f158` | 0.23 px in y | 11 |
| gaia:4854740249229236992 | 15.0 | `r0106001001001003001_0010_wfi02_f158` | 0.07 px in x | 17 |

  No pixel of those exposures covers the star's centre, so leaving them out is
  right. With them, the two models would change on the spikes by 0.1% (RMS) at
  8–30 px, 0.4–0.7% at 30–100 px and 1.3% at 100–300 px. The products do not
  need a rerun for this.
- **`prepare.pkl` is now copied** into a new work directory. It was a hard link,
  and `prepare` rewrites that file in place when the mosaic list changes. The
  source file was not changed: it still dates from 9 December.

### Split spike and the spike-angle step

- **Problem.** One spike pair (76.6°/256.6° in Fornax A, 58.5°/238.5° in field
  1061) splits into two ridges about 1.2° apart beyond ~350 px. STPSF
  predicts this. The old step compared the highest peaks of the stack and the
  model in each radial bin, and these can be different ridges. In field 1061
  it put the model's spike 0.95° (330–500 px) and 1.4° (520–640 px) off the
  stack.
- **Fix.** `track_spike` matches the whole (angle, radius) profile and follows
  each spike outwards. A bin may differ by at most 0.7° from the one inside
  it. If a clearly better match lies outside that, the step raises an error.
- **Field 1061 after the fix.** That spike is 0.0° and 0.2° off in the same
  bins, and its partner 0.05° and 0.25°.
- **Hold-out RMS hardly moves** (hybrid, median new/old ratio per star):

| field | spike 8–30 | spike 30–100 | spike 100–300 | spike 300–700 |
|---|---|---|---|---|
| Fornax A, 61 stars | 1.00 | 1.00 | 0.99 | 1.00 |
| field 1061, 89 stars | 1.02 | 1.00 | 1.00 | 1.00 |

- Fornax A medians before → after: 5.11 → 4.93, 4.59 → 4.61, 1.23 → 1.21 and
  0.62 → 0.64. Its spike at 76.6° goes from 0.2° to 0.0° off at 330–500 px,
  but stays 0.55° off at 520–640 px (was 0.7°).
- **The Fornax A products were not regenerated.** They, their trust rule and
  the Fornax A tables above (including the detector-dependent comparison) use
  the old step. The test run is in `data/processed/fornax-a/spikes-warpfix/`.

### Second field (program 1061)

The whole chain was run on 111 F158 mosaics of program 1061
(RA 51.8–53.55°, Dec −53.25 to −51.92°). The mean PA_V3 is 164.16°, 18.41°
from Fornax A. Outputs are in `data/processed/field-1061/spikes/`. All numbers
here are from the rerun with the fixed spike-angle step; the first run is in
`_superseded-2026-12-11-spikewarp/`.

**Own model.** Built from 178 wing and 60 core stars; hold-out on 89 stars.
719 of 721 star–mosaic pairs were fitted. The other two are left
unsubtracted.

**Transfer.** The whole Fornax model (stack, STPSF and correction, with the
fixed step) is turned by ΔPA_V3 = −18.41° and scored on the same 89 stars. The
turned spike angles match the field's own STPSF to 0.31°; unturned they would
be 11.15° off, and turned the wrong way 7.26°. Median residual RMS in error
units:

| model | spike 8–30 | between 8–30 | spike 30–100 | spike 100–300 | spike 300–700 |
|---|---|---|---|---|---|
| own STPSF | 12.45 | 12.02 | 7.62 | 1.18 | 0.57 |
| own STPSF + correction | 7.30 | 12.11 | 4.84 | 0.88 | 0.53 |
| **own hybrid** | 4.84 | 6.96 | 3.23 | 0.84 | 0.53 |
| Fornax STPSF, turned | 9.39 | 12.73 | 8.43 | 1.21 | 0.57 |
| Fornax STPSF + correction, turned | 6.20 | 12.47 | 5.34 | 0.92 | 0.53 |
| **Fornax hybrid, turned** | 4.32 | 7.38 | 3.71 | 0.90 | 0.53 |

- Per star, the turned Fornax hybrid against the own hybrid has a median
  ratio of 0.92 on spikes at 8–30 px (better for 34 of 55 stars), 1.09 at
  30–100 px (18 of 89) and 1.07 at 100–300 px (21 of 89).
- So a new field can start from the Fornax model. Its own stack still helps
  on the spikes beyond 30 px.

**Injections** (dense grid, 63 stars and 10 blank fields, 20–23 mag):

| r / r_old | on spikes, raw → subtracted | between, raw → subtracted |
|---|---|---|
| 0.1 | 0.32 → 0.54 | 0.54 → 0.78 |
| 0.3 | 0.57 → 0.82 | 0.97 → 0.99 |
| 0.45 | 0.72 → 0.89 | 0.99 → 1.00 |
| 0.6 | 0.89 → 0.95 | 0.99 → 0.99 |

- Blank sky gives 0.99. Median flux bias is within 2% everywhere.
- The dense grid raises the star amplitude here too (median +5.7%). Sparse
  injections were not run for this field.

**Trust rule and area.**
- The rule is unchanged by the fix: 1.00 / 0.80 / 0.80 / 1.00 / 0.98 / 0.88 at
  G ≈ 9.5 / 10.8 / 12.1 / 13.9 / 15.1 / 16.7.
- It releases 20.1 of 126.8 arcmin² (16%, union; Fornax A: 17%; first run:
  19.8). The bootstrap 95% CI, on the mask geometry (22.1 arcmin² for the same
  rule), is 9.6–46.0.
- Held-out stars, pass / inconclusive / fail: A → B 27 / 1 / 8 of 36 (first
  run 25 / 1 / 10), B → A 22 / 0 / 1 of 23 (15 / 0 / 6 of 21). In-sample:
  55 / 1 / 3 of 59.
- So 4–22% of held-out stars fail their own tests. Out-of-sample completeness
  is ≥ 0.97 × blank, and the non-master density is 1.0–1.4 × the control ring.

**Detections.** 2,563 in the new zones, 1,980 of them in master_l3.
- The other 583 have a density of 29.0 [24.5, 35.4] per arcmin², against 27.3
  [21.1, 34.4] in the products' control ring (ratio 1.06 [0.83, 1.36]).
- 108 of the 583 match a Legacy source within 0.5″. The purity of the rest was
  not measured in this field.

**Lead search**, with Legacy DR10 (288,756 sources in the field):
- `unmatched_bright`: **0 candidates.**
- `external_without_roman`: 2 Legacy sources (r = 20.8 and 21.3). Both are
  **not real sources**. They lie 5.3″ and 3.4″ from r ≈ 17 galaxies, with
  fitted radii of 2–3″, and the F158 images show only the smooth outskirts of
  those galaxies there.

**Remaining flaw.** The residuals of the brightest stars still show a dark
stripe along the 238.5° spike. The angles now agree, so the remaining cause is
probably its shape. In the stars shown in `contact_bright.png` it lies inside
the radius that stays masked.

## Figures

The figures are generated products, so they are not in Git. The `report`
step writes them to `data/processed/fornax-a/spikes/figures/`:

- `contact_bright.png`: six G < 11.5 stars.
- `contact_mid.png`: six stars with G 12.5–15.5.
- Each row shows four panels: original, star model, residual, and the residual
  with the trust zone tinted (orange circle: trust radius; cyan circle: old
  mask).
- `injection_recovery.png`: completeness versus radius and magnitude, and
  flux bias.

## Limitations and next steps

- **F158 only.** The multi-band firstlook lists cannot be rebuilt until the
  other filters are subtracted. The same code runs per filter, but needs a
  new STPSF build and a new stack per filter.
- **Spike residuals.** These are dipoles along the spikes, which point to
  angle or width differences between detectors that a single sky correction
  cannot fix. The detector-dependent model removed most of them. Left over: scatter
  from star to star.
- **Second field.** Program 1061 still has to be redone with the
  detector-dependent model. That needs its F158 L2 exposures.
- **Very bright stars.** For G ≲ 9, the residual is dominated by ghosts,
  scattered light and saturation bleed. Those stars keep the old mask.
- **Spike length.** The model ends at 1,560 px. The longer spikes of G < 9 stars
  are flagged, not subtracted.
- **Stack size.** The empirical stack rests on 123 stars, and its outer part
  (> 450 px) is degenerate with the plane background.
- **Neural model.** None was trained. This is the conventional baseline that
  AGENTS.md asks for first, and these injection-recovery numbers are the
  benchmark a learned model would have to beat.
