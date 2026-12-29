# Fornax A (program 1060): first look at the master catalog

Generated 2026-12-09 by `python -m roman_psf catalog report`, run on
`data/processed/fornax-a/catalog/master_l3_xmatch.parquet`. The numbers
below come from `reports/fornax-a-firstlook/firstlook.json`. Figures and
CSVs live in `reports/fornax-a-firstlook/` and are kept out of Git. Treat
everything here as **leads, not discoveries**: single-epoch
commissioning data, L3 prompt mosaics, and colours that are not
PSF-matched.

## What was built

| Band | Unique sources | Only in this band | 5σ Kron AB | Point-like / extended |
| --- | ---: | ---: | ---: | --- |
| F062 | 579,219 | 141,463 | 28.4 | 189,745 / 389,474 |
| F146 | 2,121,394 | 408,949 | 28.2 | 1,117,183 / 1,004,211 |
| F158 | 1,714,209 | 48,659 | 27.6 | 1,086,226 / 627,983 |
| F213 | 753,846 | 55,536 | 26.5 | 448,703 / 305,143 |

The master has 2,389,311 sources. By number of bands detected:

| Bands | Sources |
| ---: | ---: |
| 1 | 654,607 |
| 2 | 891,507 |
| 3 | 641,741 |
| 4 | 201,456 |

The table above lists the unique count per band, the sources seen only in
that band, the 5σ limit (the median Kron magnitude at S/N 4.5–5.5) and
the star/galaxy split from `is_extended`. The single-band counts are
dominated by faint sources near each band's limit and by differences in
coverage between filters.

Figure: `figures/magnitude_histograms.png`.

## Astrometry

The Roman F158 catalog was compared with Gaia DR3, with Gaia moved to the
2026-11-10 epoch. The sample is 586 clean pairs.

| Quantity | Value |
| --- | --- |
| Median ΔRA | +0.013″ |
| Median ΔDec | −0.002″ |
| Scatter | 0.013″ / 0.014″ |
| Median separation | 0.020″ |
| p90 separation | 0.034″ |
| p99 separation | 0.10″ |

The L3 astrometry is tied to Gaia at the ~10 mas level, so a 0.2″ Gaia
radius is generous. Figure: `figures/gaia_separation.png`.

## Cross-match

| Catalogue | Rows in field | Radius | Matched |
| --- | ---: | ---: | ---: |
| Gaia DR3 (Data Lab mirror) | 3,308 | 0.2″ | 1,537 |
| Legacy Surveys DR10 | 188,206 | 0.5″ | 80,245 |
| SIMBAD (CfA mirror) | 2,314 | 1.0″ | 1,133 |
| NED | 34,537 | 1.5″ | 23,569 |
| FDS dwarfs (J/A+A/620/A165) | 17 | 1.5″ | 12 |
| FDS LSB (J/A+A/662/A43) | 9 | 1.5″ | 8 |
| NGC 1316 GCs (J/A+A/543/A131) | 4,657 | 1.5″ | 3,678 |
| NGC 1316 GC RVs (J/A+A/569/A41) | 183 | 1.5″ | 171 |
| NGC 1316 sources (Sesto+, J/MNRAS/461/4260) | 14,572 | 1.5″ | 14,382 |

Matching is one-to-one.

- **Point sources** at F158 19–22 match LS DR10 96–98% of the time.
- **Extended sources** match only ~40–47%, because Roman resolves
  galaxies into several segments.
- **Faint sources:** below F158 ≈ 24 almost nothing has an external
  counterpart. That reflects Roman's depth, not novelty.

Figure: `figures/match_fractions.png`. Colour plots:
`figures/colour_magnitude.png` and `figures/colour_colour.png`.

## Candidate lists

Every list excludes or flags the following:

- Sources within a magnitude-scaled radius of bright stars (Roman F158
  < 17 point sources, or Gaia G < 17).
- The NGC 1316 body (within 6′).
- Bad PSF or warning flags.
- Sources within 50 px of a skycell edge.

CSVs are in `reports/fornax-a-firstlook/leads/`.

| List | Count | Selection |
| --- | ---: | --- |
| `unmatched_bright` | 4 | Compact F062 S/N > 20 source, ≥2 mag above the local LS r 5σ depth, ≥3 Roman bands, LS coverage nearby, no external source of any kind within 1.5″, outside LS galaxy light |
| `extreme_colours` | 84 | Clean in all 4 bands, S/N > 15, fainter than 19 mag, robust z > 6 in any colour |
| `external_without_roman` | 14 | LS (r < 22, clean) or Gaia (18 < G < 20.5) source inside good F158 mosaic data with no Roman source within 1.5″ but ≥20 within 20″ |
| `motion_or_variability` | 10 | Gaia PM > 50 mas/yr, or F062 vs LS r off a colour trend by > max(1 mag, 6σ) |
| `single_band_bright` | 2 | Seen in one band only at S/N > 30, PSF-like width, nothing in any other band within 2″, other bands cover the spot |

`top_leads.csv` holds the 24 leads in the contact sheet
`figures/lead_stamps_f158.png`. Each lead also has an ASDF cut-out in
`leads/cutouts/` with the following contents:

- The unstretched F158 mosaic pixels.
- The `err`, `weight`, `var_poisson`, `var_rnoise` and `context` planes,
  copied unchanged.
- The mosaic GWCS shifted to the cut-out origin.
- The source mosaic name and its SHA-256 (from the download receipt).
- The pixel bounds in the mosaic.
- The PNG stretch parameters.

`top_leads.csv` and `firstlook.json` carry the same provenance.

## Hand vetting with the per-exposure (L2) catalogs

I looked up the top leads in the individual L2 exposure catalogs, which
span ~10 hours across the four filters.

- **#34860** (RA 51.20211, Dec −37.15183) is the best lead so far.
  - Point-like, seen in all four bands: F062 ≈ 21.7, F146 ≈ 20.4,
    F158 ≈ 20.3, F213 ≈ 20.6.
  - Steady to ±0.02 mag.
  - Stationary to 0.01″ over ~8 hours, so not a Solar System object.
  - LS DR10 has nothing within 10″, although LS reaches r ≈ 25 here.
  - A source of r ≈ 21.7 should have been obvious to DECam. Either it
    was much fainter when LS observed (a transient or large-amplitude
    variable), or LS missed it.
  - **Next step:** look at archival DECam/VST images at this position.
    *Done (see the archival section above): the source is in all of
    them and is steady. LS simply missed it in its catalogue.*
- **#735657** (50.65466, −37.74511) is probably a detector artefact.
  - It is seen in only one dither position, on WFI16.
  - Its L2 FWHM is 0.28″, sharper than stars, which measure ~0.36″ in
    F062.
- **#29040, #53876** (other `unmatched_bright`) have not been checked in
  L2 yet. Their F158 stamps are noisy, with hot-pixel-like residuals
  nearby.
- **Extreme colours #1201334, #1237457, #1121560** are bright (F158 ≈ 19)
  stars.
  - They are steady in every exposure.
  - Their L2 F146−F158 ≈ 0.1, not the +1.3 to +1.8 the L3 master gives.
  - Their L3 F146 mosaic photometry is ~1.2 mag too faint (a mosaic
    photometry issue), so the top of this list is artefacts.
  - The fainter extended entries are mostly blends in crowded fields
    near NGC 1316.
- **Single-band #1944921, #1944946** (F146 only) appear in no L2 exposure
  catalog. *Superseded below:* forced photometry on the `_cal` images
  finds both in every F146 and F158 exposure, so they are real sources
  that the L2 catalogues missed.
- **`external_without_roman`** stamps show LS sources sitting in the
  outskirts of big galaxies (LS deblending pieces) or next to a Roman
  source that LS places 1.5–3″ away. None is a clear disappearance.
- **Motion/variability:**
  - The three Gaia high-PM stars (121, 61 and 51 mas/yr) are real nearby
    stars.
  - **#449221** (50.83890, −37.01279) is steady across Roman exposures,
    but F062 is 2.7 mag off the LS r colour trend. It is a possible
    long-term variable, or a mismatch with a neighbouring LS source.
    Worth a look.

## Archival check of #34860 and #449221

`python -m roman_psf catalog archival` (code in
`src/roman_psf/archival.py`) fetches and measures cut-outs at each lead
position.

- **Cache.** Every download is cached once under
  `data/external/fornax-a/archival/<lead>/`. Each file has a sidecar with
  its URL, parameters, UTC date, byte count and SHA-256. A cached file
  whose bytes have changed is refused. This run fetched 290 MB (816 MB
  cached in total).
- **Photometry.** Forced aperture photometry at the Roman position:
  - radius 1 × FWHM, with a sigma-clipped annulus;
  - the error is the larger of the annulus scatter × √area and the
    scatter of 200 blank-sky apertures, because resampled images have
    correlated noise;
  - a 5σ limit for every image.
- **Zero points.** Where possible they come from Legacy DR10 point
  sources (16.5–21 mag) in the same cut-out, measured with the same
  aperture. Otherwise the header zero point (MAGZERO, ZPAPPROX, PHOTZP)
  is used with a Gaussian aperture correction.
- **Vega to AB.** VISTA and WISE are converted with J +0.916, H +1.366,
  Ks +1.827, W1 +2.699 and W2 +3.339.
- **Outputs, per lead in `reports/fornax-a-archival/<lead>/`:**
  `archival_photometry.csv`, `archival_panel.png` (all cut-outs
  resampled north-up, east-left, 30″ at 0.2″/pixel, next to the Roman
  F062/F146/F158/F213 coadd stamps) and `archival_lightcurve.png`. The
  run manifest is `archival.json`.
- **Cut-out products behind every panel tile** are in `<lead>/cutouts/`,
  and `archival_panel.json` lists one entry per tile.
  - **Roman stamps** are ASDF products, 45″ square, made by the same code
    as the first-look stamps. Each holds every plane the L3 mosaic has
    (data, err, weight, context, ...) copied unchanged, plus the cut-out
    GWCS, the mosaic SHA-256 checked against the download receipts, and
    the pixel bounds.
  - **Survey tiles** are FITS cut-outs (45″) of the measured HDU. Each also
    holds every other image plane of the same shape in the downloaded
    file, the shifted WCS, and the original header. The primary header
    and the JSON record the cached file, its SHA-256, the HDU and the
    pixel bounds.
  - **Ancillary planes are not all present.** The survey weight and mask
    planes are separate products that this run did not download: DECam
    dqmask/wtmap, ESO confidence maps, Legacy invvar/maskbits, unWISE
    invvar. Each tile's entry names which one is missing.
  - #449221 has only the F158 Roman stamp, because its F062/F146/F213
    coadds were never downloaded.

**DECam single CCDs.** The NOIRLab archive's HDU search finds 242
(#34860) and 212 (#449221) community-pipeline CCD images from 2012 to
2026. Of these, 192 and 162 are public.

- Its CCD centres turned out to be unreliable. The retrieved header of
  "HDU 5" was centred 0.39° away from the listed position, so the first
  57 files were the wrong CCD.
- They were moved to
  `data/external/fornax-a/archival/_superseded-2026-12-09/`.
- The CCD to fetch now comes from the Legacy DR10 CCD table (exposure
  number, CCD name, HDU index), and each file's EXTNAME is checked.
- That covers 30 and 27 exposures, 2014–2018, g r i z. The later NGFS,
  2025–26 and narrow-band exposures are listed but not fetched.

| lead | survey (years) | g | r | i | z | J (AB) | Ks (AB) |
|---|---|---|---|---|---|---|---|
| #34860 | VHS (2009, 2013–14) | – | – | – | – | 20.7–20.8 (8 of 9 detected) | 20.4–20.5 (2 of 9; 5σ 20.7) |
| | VST-ATLAS (2012–13) | 5σ > 22.7 | 21.62 ± 0.10 | 20.83 ± 0.05 | 20.85 ± 0.16 | | |
| | DECam single CCDs (2014–18) | 22.8–23.0 (4 of 8) | 21.48–21.69 (6) | 20.80–20.91 (6) | 20.51–20.63 (6) | | |
| | FDS (2015) | 23.54 ± 0.11 | 21.62 ± 0.08 | 20.94 ± 0.07 | – | | |
| | LS DR10 coadd | 23.31 | 21.64 | 20.97 | 20.62 | | |
| | Roman (2026-11-10) | F062 21.81 | | | | F146 20.51, F158 20.41 | F213 20.66 |
| #449221 | DECam (2014–18) | 19.39–19.40 | 18.75–18.76 | 18.56–18.58 | 18.48–18.50 | VHS 18.8 | VHS 19.1 |
| | Roman | F062 coadd 20.92; exposures ≈ 18.9 | | | | F146 18.42, F158 18.68 | F213 19.04 |

Other sources:

- **SkyMapper DR4** (56 and 68 epochs): too shallow for #34860 (r 5σ ≈
  21.6), with no detection. It detects #449221 in g r i z at the DECam
  level.
- **unWISE neo7:** neither lead is detected in W1/W2 (5σ ≈ 19.6–19.9
  AB).
- **NEOWISE single exposures:** for #34860 there are 6 low-quality
  ("U"/"C") rows within 3″, scattered from 11.9 to 17.1 mag (Vega), so
  noise. For #449221 there are 41 rows at W1 ≈ 16.5 (Vega), the star.
- **Deeper VISTA data.** ESO holds raw VIRCAM frames over both leads
  that are deeper than VHS:
  - 0102.A-0316(A): J 10.8 ks and Ks 34.3 ks (2018 Nov–Dec);
  - 094.B-0536(A): Ks 13.5 ks (2015 Jan);
  - 096.B-0532(A): Ks 1.8 ks;
  - 179.A-2010(I): J 1.4 ks and Ks 0.7 ks (2013);
  - 198.D-2010(F): J 0.7 ks and Ks 1.3 ks (2019).

  These are only raw frames, about 100 MB each and needing reduction,
  so they are listed in `archival.json` and not measured.
- **Not available:**
  - GALEX: the MAST catalogue service returned HTTP 500 twice.
  - Gaia alerts: gsaweb was unreachable.
  - VSA: horus.roe.ac.uk was unreachable.
  - ATLAS forced photometry: needs an account.
  - VST-ATLAS u and z with a Vega header zero point and no star
    calibration: no AB offset was applied, so those are listed as
    unmeasured.

**Verdicts:**

- **#34860: missed by the Legacy catalogue, not by the Legacy images.
  Not new, not variable.**
  - It is plainly visible at the Roman position in every optical and
    near-IR image since 2009: VHS, VST-ATLAS, DECam, FDS and the LS DR10
    coadd.
  - It is steady in r to ±0.1 mag from 2013 to 2018, and agrees with
    Roman in 2026 (DECam i−z and r−i match the F062 colour).
  - LS DR10 Tractor has no object there. The viewer's catalogue lists
    only a fainter REX (r 23.9) 10″ away. So the catalogue dropped a
    source its own images contain; the source itself is not unusual.
  - Its colours (g−r ≈ 1.7, r−i ≈ 0.7, i−z ≈ 0.3) and the fact that it
    is point-like in Roman suggest an M dwarf.
  - **To be sure:** a spectrum, or proper motion from the 2014–2026
    baseline (DECam vs Roman).
- **#449221: a coadd-photometry artefact.**
  - It is a steady r = 18.75 star, also in Gaia (pm ≈ 3.5 mas/yr), and
    steady in every survey since 2009.
  - The Roman F062 coadd Kron magnitude (20.92) is about 2 mag too
    faint, because its core saturates in most exposures. The individual
    exposures give F062 ≈ 18.9, in line with DECam r and i.

## Automated per-exposure (L2) vetting of every lead

`python -m roman_psf catalog l2vet` (code in `src/roman_psf/l2vet.py`)
checks all 113 unique leads against the 1,620 local L2 exposure
catalogues. The `catalog l2cal` step then checks the top 20 leads in the
L2 `_cal` images themselves.

**Catalogue stage (all leads, 6,385 lead × exposure rows):**

- **Coverage.** An exposure counts when its footprint covers the lead
  with at least 2″ to spare.
- **Detection.** A source within 0.4″ at S/N ≥ 5.
- **Recorded per exposure:** PSF flux, S/N, flags, detector, start time,
  pixel position and the exposure's own 5σ depth.
- **Local calibration.** Each exposure's astrometry and zero point are
  tied to the L3 master catalogue, using compact stars within 60″ of the
  lead. This stops per-detector WCS and zero-point differences from
  looking like motion, variability or a coadd offset.

**Image stage (top 20 leads, 270 `_cal` files, 57.8 GB):**

- Forced 0.2″ aperture photometry at the lead position, converted to nJy
  with each image's own conversion factor and pixel area.
- The bitwise OR of the DQ values in the aperture is recorded.
- A saturated core (SATURATED, plus the DO_NOT_USE that comes with it)
  is not treated as a defect.
- The forced flux replaces the catalogue flux, and the image-stage
  magnitude comes from the forced flux. The catalogue flux, S/N and
  magnitude are kept as `catalogue_*` columns.
- The image stage only replaces the catalogue verdict for a lead when it
  measured every exposure the catalogue stage covers. Otherwise the
  catalogue verdict stands, and `l2_stage` says what is missing. A _cal
  file that is absent stays in the table as a "missing _cal file" row.
- An exposure where the aperture falls off the _cal image is left out of
  the evidence rather than counted as a non-detection.
- The leads were picked greedily in priority order within the download
  budget: #34860 and #449221, then unmatched_bright, single_band_bright,
  motion/variability, external_without_roman, extreme_colours.

**Verdicts, applied in this order:**

1. No coverage.
2. A detector defect (unusable DQ in at least half the exposures).
3. Single-exposure: one detection while at least two other exposures
   should have seen the source, or sporadic detections in at most a
   third of the exposures deep enough to see it. An exposure "should
   have seen" the source if it is deep enough for the source's coadd
   magnitude, or is in the same band and deep enough for the flux the
   detection shows. A lone detection with fewer such exposures gets
   "insufficient evidence" instead, so non-detections in insensitive
   bands (a red source in F062) do not reject it.
4. Single-detector: the source stays on one detector, or on the same
   pixel while the pointing moves by at least 3 pixels.
5. Moving: at least 0.15″ drift at 5σ.
6. Variable within the visit: a band with flux χ²/dof ≥ 10 and a
   10–90% range ≥ 0.3 mag, using clean, unsaturated detections only.
7. Coadd-photometry artefact: the coadd Kron magnitude is ≥ 0.5 mag off
   the median per-exposure Kron magnitude, or the source is missing from
   most exposures that should see it.
8. Consistent.

The verdict columns (`l2_verdict`, `l2_n_covering`, `l2_n_detected`,
`l2_n_expected`, `l2_detail`, `l2_stage`) are in every lead CSV. The
details are in `l2vet/l2vet.json`, `per_exposure_catalogue.csv` and
`per_exposure_image.csv`.

This table is from before the pixel-level check; the current counts are
in "Pixel-level check of the remaining variable and moving candidates".

| list | consistent | coadd artefact | detector defect / single-detector | single-exposure | variable | moving | not in exposures |
|---|---|---|---|---|---|---|---|
| unmatched_bright (4) | 1 | – | 3 | – | – | – | – |
| single_band_bright (2) | 2 | – | – | – | – | – | – |
| motion_or_variability (10) | 5 | 4 | – | – | 1 | – | – |
| external_without_roman (14) | 2 | – | – | 1 | – | 1 | 10 |
| extreme_colours (84) | 55 | 16 | 1 | 6 | 5 | 1 | – |

After the PR #4 review fixes, one verdict changed. #298950
(extreme_colours) went from "coadd artefact" to "consistent".
- Its five forced apertures fall off the edge of the _cal images. They
  had been counted as five non-detections.
- The L2 catalogues detect it in all five exposures, so the catalogue
  verdict now stands.

No other lead's verdict changed, including #34860, #449221, #1944921,
#1944946, #937025 and the three hot-pixel leads. The one lone-detection
lead (an external_without_roman source) still has 15 exposures that
should have seen it.

What this changes:

- **#34860 survives.** It is detected in all 20 covering exposures
  (F062, F146, F158 and F213), with clean DQ.
  - The 20 exposures move it 1,880 pixels across WFI07, so it is on the
    sky and not a detector feature.
  - Its flux is steady (χ²/dof ≤ 0.1) and its position is stationary to
    under 0.01″.
  - The coadd and the exposures agree to 0.05–0.13 mag.
- **#735657, #29040 and #53876 are hot pixels.** They are covered by
  only one pointing, so dithering cannot test them. The `_cal` DQ settles
  it: in every exposure the aperture contains HOT and DO_NOT_USE pixels.
- **#449221 and #8757 are bright stars whose cores saturate.** In the
  exposures they are F062 ≈ 18.9 and ≈ 18.2. #449221 saturates in 35 of its 50 exposures
  and #8757 in 16 of 20.
  - Their coadd F062 Kron magnitudes are 1.7–2.0 mag fainter than the
    exposures, while the other bands agree to about 0.3 mag.
  - So the odd F062 colour of #449221 is a coadd photometry problem, not
    variability: it is steady in every band (χ²/dof ≤ 0.6).
- **#1622494 shows the same F062 coadd offset (+1.9 mag) without
  saturation flags.**
- **#2172459 is a saturated star.** Its saturated exposures made it look
  variable; it is steady once they are excluded.
- **#267713 has the opposite offset** (coadd F062 0.9 mag brighter). That
  is from the catalogue stage only.
- **The two single-band F146 leads are real sources, not mosaic
  artefacts.** This corrects the earlier hand check: they are missing
  from the L2 *catalogues*, but not from the pixels.
  - #1944921: forced photometry gives S/N ≈ 19 in every F146 exposure
    and ≈ 12 in F158, on two detectors (WFI16 and WFI17).
  - #1944946: S/N ≈ 11 in F146 and ≈ 7 in F158.
  - Both are absent in F062 (|S/N| < 2) and marginal in F213.
  - Both are faint F062 dropouts (F146 ≈ 25.7). They are worth a look
    as red background galaxies, or as something cooler.
- **Catalogue-only verdicts were unconfirmed** (now checked in `_cal`
  images; none survives, see below). The extreme_colours
  "variable" (5) and "moving" (1, #372716, 0.29″) verdicts came from the
  catalogue stage, which has no pixel DQ.

## The two F062 dropouts (#1944921, #1944946)

`python -m roman_psf catalog dropouts` (code in `src/roman_psf/dropouts.py`)
measures both sources on the L3 coadds. Results are in
`fornax-a-firstlook/dropouts/` (`dropouts.json` and one panel PNG per
source).

**Method**

- **Apertures.** Matched 0.25″-radius apertures in all four bands, with
  a local sky annulus of 0.6–1.0″. A 2–3″ annulus was tried first, but
  the bright neighbouring galaxies at 2–2.5″ contaminate it.
- **Aperture correction (to 1.0″) and flux scale (nJy per mosaic unit).**
  Both come from 17–28 isolated catalogue stars (19–23.5 mag) within
  200″. The mosaics carry no units; the scale is 69–72 nJy per unit in
  every band.
- **Errors.** The larger of the error plane and the scatter of 300
  random sky apertures. The random apertures dominate everywhere.
- **Non-detections.** These are 5σ limits.

| | F062 | F146 | F158 | F213 | F062−F146 | F146−F158 | F158−F213 |
|---|---|---|---|---|---|---|---|
| #1944921 | S/N 2.7, > 28.17 | 25.59 ± 0.03 | 25.33 ± 0.04 | 25.20 ± 0.09 | > 2.58 | 0.26 ± 0.05 | 0.13 ± 0.10 |
| #1944946 | S/N 2.3, > 28.07 | 26.16 ± 0.05 | 25.92 ± 0.07 | 25.71 ± 0.15 | > 1.91 | 0.24 ± 0.09 | 0.22 ± 0.17 |

(AB magnitudes; F062 values are 5σ limits.)

**Size.** Both are slightly resolved, so they are compact galaxies, not
point sources.

| | F146 FWHM | stars in F146 | F213 FWHM | stars in F213 |
|---|---|---|---|---|
| #1944921 | 0.215″ | 0.185″ | 0.276″ | 0.196″ |
| #1944946 | 0.246″ | 0.187″ | 0.334″ | 0.196″ |

**Context**

- **The pair.** The two are 55.7″ apart in the same sky cell.
- **Neighbours.** Each sits about 2″ from a bright galaxy:
  - #1944921 is 2.55″ from #746122 (F158 18.7);
  - #1944946 is 2.05″ from #746183 (F158 20.2).
  - The F062, F158 and F213 coadd catalogues match those galaxies
    instead of the faint source. This is why they looked like
    "single-band F146" sources.
- **No artefact explains them.**
  - Both are seen in every F146 and F158 exposure on two detectors.
  - No source brighter than 20 mag fell on the same detector pixels in
    the 12 hours before. This was checked in 1,720 and 2,136 earlier
    exposures.
  - Coverage is normal for #1944921: 12 input images per band, with
    0.93–1.05 of the median weight.
  - #1944946 is 13.8″ from the mosaic edge but has 18 input images and
    1.5× the median weight.

**Bandpasses.** F146 is a wide filter (about 0.93–2.00 µm). It overlaps
both F158 and the blue side of F213. So F146−F158 measures the slope
across 1–2 µm, not a narrow break. The informative colour is F062−F146.
F062 ends near 0.76 µm, so a break anywhere from 0.76 to about 0.95 µm
puts F062 below the detection limit.

**What they could be.** These comparisons are qualitative; no
template fits have been made.

- **A high-redshift (z ≳ 5.5–6) Lyman-break galaxy.** This would need the
  break between F062 and F146 and a flat or blue spectrum redward of it.
  The near-IR colours are flat to slightly red (F146−F158 ≈ 0.25), which
  is allowed. But a single non-detection band cannot separate this from
  the next option.
- **A dusty or old (passive) galaxy at z ≈ 1–3.** The 4000 Å/Balmer
  break redshifts to 0.8–1.6 µm, and dust reddens the optical. This
  gives F062−F146 ≳ 2 with modest near-IR colours, which is what is
  seen. It is by far the most common population with these colours at
  F146 ≈ 25.5–26.
- **A late M, L or T dwarf.** These are unlikely:
  - both sources are resolved;
  - L dwarfs would be redder in F158−F213;
  - T dwarfs would be blue in F158−F213 because of methane, and the
    measured 0.13 ± 0.10 and 0.22 ± 0.17 match neither clearly;
  - a dwarf at F146 ≈ 25.6 would be at kpc distances, in the halo.
- **An artefact.** Ruled out by the persistence, dither and detector
  checks above.

**How many similar sources?** The same matched-aperture photometry was
run on every catalogue source in the sky cell with F146 25.2–26.2:

- 1,805 sources, 1,800 measured;
- 1,646 of those have S/N ≥ 5 in both F146 and F158;
- 665 of those are undetected in F062 (S/N < 5);
- 367 of those have an F062−F146 limit ≥ 2;
- 281 of those are compact in the catalogue.

F062-detected sources in the same range have F062−F146 percentiles
(10/50/90) of 0.29, 0.77 and 1.33. About 22% of the sky cell's
sources this bright are equally red. Scaled to the whole field (408k
F146 sources in this range), that is roughly 80,000.

**Verdict.** #1944921 and #1944946 are ordinary red background galaxies,
most likely dusty or passive galaxies at z ≈ 1–3. A z ≳ 6 Lyman-break
galaxy is not excluded for either, but nothing singles them out among
hundreds of similar sources per sky cell.

**Archival coverage.** `catalog archival` was run at both positions;
results are in `reports/fornax-a-archival-dropouts/`. For #1944921, the
deepest 5σ limits are:

| survey | limits |
|---|---|
| LS DR10 | g 25.3, r 24.4, i 24.3, z 23.2 |
| FDS | g 25.1 |
| VHS | J 21.8, H 20.7, Ks 20.8 |
| unWISE | W1/W2 19.9 |

- The LS DR10 and unWISE apertures pick up S/N 7–16. That flux is the
  bright neighbour at 2.5″ blended by ≳1″ seeing (6″ for WISE), not the
  dropout.
- Every archival survey is 3–4 mag shallower than Roman F062 (28.2) and
  4 mag shallower than the source in the near-IR. So archival data can
  neither confirm nor rule out anything here.

## Pixel-level check of the remaining variable and moving candidates

**Data.** An extra 170 `_cal` files (36.5 GB, receipts in
`data/processed/fornax-a/receipts-l2-cal-subset.json`) cover 15 more
leads.

- These are #937025, the five extreme_colours "variable" leads, the
  extreme_colours "moving" lead #372716, the three external_without_roman
  leads (one "moving", two "consistent"), and the remaining catalogue-only
  single-exposure leads.
- Up to 6 exposures per band per lead were taken, spread evenly through
  the visit (`catalog l2cal --include … --per-band 6`). This is a subset,
  so the image-stage tag reads "subset: k of n exposures". The exposures
  left out count as neither evidence nor gaps.

**What the forced photometry now records per exposure**

- **An iterative flux-weighted centroid.** It is converted to east/north
  offsets with the image WCS and corrected by the local astrometric tie.
- **`dq_unusable`.** The aperture's DQ OR after the saturation exception
  is applied pixel by pixel (review fix).
- **Invalid measurements.** An exposure with no usable sky annulus or
  with missing aperture pixels is marked as such, not as a non-detection.

**Image-stage rules (new)**

- **Motion** uses the forced centroids, not the nearest-catalogue-source
  offset. The catalogue match can jump to a neighbour between exposures.
  - The fit gives each filter/detector combination its own zero point
    and fits one shared rate.
  - Its errors are scaled by the residual χ²/dof. Without this, pure
    0.06″ centroid scatter was called "moving" in 4% of simulations.
- **Variability** needs DQ-clean variation within at least two
  detectors.
  - A spread only between detectors is a calibration offset.
  - Variation on a single detector is a detector effect. It is reported
    in the reason text.
- `python -m roman_psf catalog candidates` writes per-lead light curves,
  motion fits, solar-system checks and panels to
  `fornax-a-firstlook/candidates/`.

**Solar-system check.** SkyBoT cone searches were run at each mover's
mid-visit epoch (radius 3°, geocentric; the SkyBoT service has no
Sun–Earth L2 site code).

- The only known objects lie 1.7–1.9° away. The nearest is (122382)
  2000 QT70, V = 18.1.
- At that separation, Roman's ~1.5×10⁶ km parallax from L2 (≲ 0.1° for
  main-belt distances) does not matter. No known object passes within
  arcminutes of any lead.
- The JPL Horizons query (centre 500@32, Roman's L2 frame) is ready, but
  it was not needed because nothing matched.

| lead | catalogue-only verdict | pixel-level result | verdict now |
|---|---|---|---|
| #937025 | variable | Steady (χ²/dof ≤ 0.6 in every band); one detector; core saturated in 12 of 24 exposures. The catalogue "variability" came from saturated exposures. | consistent |
| #370290 | variable (catalogue rows); moving 0.55″ at 8σ (first image run, catalogue match) | Forced centroid 0.005 ± 0.010″/h (0.5σ). The catalogue match was jumping to a neighbour. F062 χ²/dof 5.8 with all rows, 0.85 DQ-clean. | consistent |
| #1102825 | variable | All 90 exposures: steady against same-exposure stars (F213 rms 2%); the earlier F213 "dips" came from our catalogue zero-point tie (see below). | consistent |
| #1122142 | variable | Not variable once the zero-point tie is dropped; not moving (0.02 ± 0.02″/h). | coadd-photometry artefact (F146/F158 coadd 1.0–1.2 mag fainter than the exposures; extended in F146) |
| #1623474 | variable | Steady in all bands (χ² ≤ 0.9); one detector. | consistent |
| #372716 | moving 0.29–0.39″ | Forced centroid 0.016 ± 0.008″/h (1.8σ). F213 "variation" only in one DQ-flagged exposure. No SkyBoT object. | consistent |
| LS-DR10:…4805 | moving | 0.25 ± 0.10″/h (2.5σ, below threshold); steady. No SkyBoT object. A main-belt asteroid would move ~30″/h, and this source is also in LS DR10 at the same position years earlier. | consistent |
| LS-DR10:…4418 | consistent | Steady (χ² ≤ 3.3; 4 detectors). | consistent |
| LS-DR10:…0227 | single-exposure | Detected in all 24 measured exposures; steady. | consistent |
| #438680, #202285, #1359730, #203831 | single-exposure | Detected in 14–19 of 24–32 exposures on 2–4 detectors; steady. | consistent |
| #224045, #165021 | single-exposure | Detected in 0 of 16 and 2 of 15 exposures that should see them. | single-exposure (coadd/catalogue spurious) |

**Verdict changes**

- **Step-0 review fixes** (separate eligibility for motion and
  variability; saturation exception per pixel): no verdict changed among
  the catalogue-stage leads or the 20 leads already checked in `_cal`
  images. #298950 had already changed in the previous round.
- **Full set compared with the catalogue-only verdicts:**
  - 11 of the 15 newly checked leads changed, plus #3540. #3540's F062
    variation is on WFI18 only, so it is now "consistent".
  - No lead is still "variable within the visit" or "moving". All
    variable and moving candidates are explained by saturation, detector
    effects, centroid jumps to neighbours, or noise.

| list | consistent | coadd artefact | detector defect / single-detector | single-exposure | variable | moving | not in exposures |
|---|---|---|---|---|---|---|---|
| unmatched_bright (4) | 1 | – | 3 | – | – | – | – |
| single_band_bright (2) | 2 | – | – | – | – | – | – |
| motion_or_variability (10) | 6 | 4 | – | – | – | – | – |
| external_without_roman (14) | 5 | – | – | – | – | – | 9 |
| extreme_colours (84) | 67 | 14 | 1 | 2 | – | – | – |

(Counts after the zero-point and review fixes described in the #1102825
section below.)

**#1102825** looked unexplained at this point: its F213 flux seemed low on
WFI12/WFI15. The next section shows that this came from our own
zero-point tie, and that the source is steady.

## #1102825: the low F213 fluxes, and what the object is

**Data.**
- I downloaded the remaining 57 `_cal` images (12.2 GB, receipts in
  `data/processed/fornax-a/receipts-l2-cal-1102825.json`), so all 90
  covering exposures are measured.
- I also downloaded the F062/F146/F213 coadds of its sky cell
  (`receipts-1102825-mosaics.json`).
- Outputs are in `fornax-a-firstlook/1102825/` (four-band photometry,
  panel, coadd cut-outs) and `fornax-a-firstlook/candidates/`:
  - `1102825_detcal.json`: the light curve relative to the stars;
  - `1102825_detcal_with_kron_zp_tie.json`: the same, before the fix;
  - `1102825_dip_check.json`: fluxes in larger apertures, centroids and
    DQ;
  - `detector_offsets.json`;
  - `1102825_lightcurve.png`.

**The low F213 fluxes came from our own pipeline, not from the pixels.**

1. **Same-exposure star check.** I measured 29–40 compact, isolated
   catalogue sources within 240″ with the same forced aperture in every
   exposure (`detcal.py`), choosing stars of similar brightness and, for
   F213, similar F146−F213 colour.
   - Their forced/coadd flux ratio per exposure has a median scatter of
     2.7% between stars.
   - The ratio does not fall in the exposures where the lead looked
     faint.
2. **Pixel fluxes are flat.** The lead's own forced pixel fluxes are
   flat in those exposures:
   - F213 = 6,100–6,450 nJy in the 0.2″ aperture in every exposure,
     including the "dips";
   - the 0.5″ and 1.0″ apertures are flat too;
   - the centroid moves by < 0.02″;
   - DQ is clean (JUMP, plus bit 30 on WFI12 in two exposures).
3. **The cause was the zero-point tie.** The dips came from the
   catalogue-stage local zero-point tie, which I had also applied to
   the forced pixel fluxes.
   - For six F213 and four F158 exposures the tie was −0.2 to −0.92 mag.
   - It is the median difference of Kron magnitudes for 5–9 catalogue
     stars within 60″. Near the NGC 1316 halo (7.9′ from the nucleus),
     the exposure catalogues' Kron fluxes for those stars are inflated
     by the bright, sloping background.
4. **Fixes.**
   - Forced pixel fluxes no longer get the catalogue tie.
   - A tie is now applied only when it is under 0.3 mag and the stars
     agree to 0.15 mag. Otherwise it is kept as `zp_corr_rejected`.
   - Measured against the stars, the lead is now steady:

     | band | χ²/dof | rms | lowest point |
     |---|---|---|---|
     | F146 | 0.6 | 0.6% | – |
     | F158 | 0.8 | 0.7% | – |
     | F213 | 2.4 | 2.2% | 0.93 of the median |

   - In the old version, the lowest F213 point was 0.41.

**How large are detector-to-detector offsets in general?** I measured
the same stars around every image-checked lead: 357 exposures on 17
detectors.

| band | median offsets by detector (≥ 3 exposures) | spread between detectors |
|---|---|---|
| F146 | −0.026 to +0.024 mag | σ = 0.014 mag |
| F158 | −0.037 to +0.024 mag | σ = 0.016 mag |
| F213 | −0.014 to +0.023 mag | σ = 0.011 mag |

- The exposure-to-exposure scatter on one detector is 0.003–0.022 mag.
  These numbers include the aperture fraction and position on the
  detector.
- So detector calibration moves single-exposure colours by ≲ 0.03 mag,
  and catalogue F158−F213 colours (from the coadds) by less than that.
- The catalogue-Kron ties are the larger problem: |tie| > 0.3 mag in
  3.8% of the catalogue-stage rows that had one, all near NGC 1316.

**Verdict changes from the zero-point fix and the review fixes** (113
leads):

| lead | before | after | what changed |
|---|---|---|---|
| #1102825 | coadd artefact / variable | consistent | 80 of 90 exposures detected, 4 detectors, steady |
| #670071, #654212, #201534 | coadd artefact | consistent | catalogue stage |
| LS-DR10:…3736 | not detected in exposures | consistent | now measured in `_cal` images: 15 of 40 |

- #670071, #654212 and #201534 changed because of the zero-point and
  Kron-comparison fixes. The Kron comparison now ignores neighbours
  caught in the 2″ tracking radius, and bands within 1 mag of the
  exposure depth, where only upward noise fluctuations get detected.
- LS-DR10:…3736 is now measured because its exposures were downloaded
  for #1102825.
- LS-DR10:…4418 briefly came out as "moving" (0.66″/h). That fit used
  13 centroids spread over 10 filter/detector groups with a single point
  each, so the motion fit now drops single-point groups and needs at
  least 4 degrees of freedom. It is consistent again.
- No lead is variable or moving.

**What #1102825 is.**

- **Photometry.** Matched 0.25″ apertures with aperture corrections from
  8–17 stars:

  | F062 | F146 | F158 | F213 |
  |---|---|---|---|
  | 26.61 ± 0.14 (S/N 7.6) | 21.67 ± 0.01 | 21.45 ± 0.01 | 21.33 ± 0.01 |

  - F062−F146 = 4.94 ± 0.14.
  - F146−F158 = 0.22 ± 0.02.
  - F158−F213 = 0.13 ± 0.01.
- **Size.** Point-like: FWHM 0.18–0.19″, the same as the stars in every
  band.
- **Other checks.**
  - No bright source fell on the same pixels in the previous 12 h
    (3,560 earlier exposures checked).
  - No Roman source brighter than F062 24.4 lies within 3.9″.
- **Catalogues within 5″:**
  - none in Gaia DR3, CatWISE2020, SIMBAD, VHS DR5 or unWISE;
  - NED lists only an NGC 1316 star-cluster candidate (SFF2016 09518),
    3.9″ away;
  - Legacy Surveys DR10 has a source 0.12″ away, but fitted as a
    de Vaucouleurs profile with r_e = 7.8″, and most of the flux in its
    model comes from neighbouring sources (fracflux_z = 11.6). Its fluxes
    (z = 20.6, i = 21.7) describe NGC 1316 halo light, not this point
    source.
- **Archival epochs.** `catalog archival` was run at this position (`reports/fornax-a-archival-1102825/`: 127 measurements on 2009–2019 images). The NGC 1316 halo makes every limit shallow; these are the deepest 5σ limits.

  | survey | limits |
  |---|---|
  | LS DR10 | z 22.0, i 22.1 |
  | DECam | z 21.8 |
  | VHS | J 21.0, Ks 20.6 |
  | unWISE | W1 17.5 |

  - The source is not detected at 5σ anywhere.
  - VHS J and Ks reach S/N 2.4 and 3.5. That matches what the Roman fluxes predict (about 2.5), so there is no sign of a large brightness change since 2009–2013.
  - These limits cannot separate an L dwarf from a quasar. An L1 dwarf would be about z 23.2, below the z limit.
- **Classification** (qualitative; no template fit).
  - **Late-M/early-L dwarf (about M8–L2) is the best fit.**
    - Point-like.
    - F062−F146 ≈ 4.9 matches the steep red optical slope of
      M8–L2 dwarfs: their r−J ≈ 5–6 and i−J ≈ 2.5–3.2 (AB), with F062
      dominated by its red end.
    - In Vega terms, F146−F213 and F158−F213 correspond to J−Ks ≈ 1.3
      and H−Ks ≈ 0.6, typical of M9–L1.
    - It is too blue in F158−F213 for a mid-L dwarf and too red for a
      T dwarf.
    - With J(Vega) ≈ 20.8 and M_J ≈ 11–12.4 for M8–L2, the distance is
      about 0.4–0.9 kpc, roughly 0.3–0.8 kpc below the Galactic plane
      (b ≈ −57°): a thick-disk or halo dwarf.
    - Its expected proper motion (≲ 0.02″/yr) is too small to measure
      against the blended Legacy Surveys position.
  - **A z ≈ 5–6 quasar is the alternative.** F062 would fall below Lyα
    (for z ≳ 5.3) and the near-IR would be flat in AB, as observed. The
    near-IR colours cannot separate the two. The decisive data would be
    z/Y photometry or a spectrum; the unWISE limits here are too shallow
    (W1 ≈ 17.5, because of the halo).
  - **A compact red galaxy is unlikely.** It is unresolved at 0.18″, and
    its near-IR SED is flatter than that of dusty or passive galaxies at
    z ≈ 1–3.
- **Verdict.** A steady, point-like, very red source. Most likely it is a
  distant late-M/early-L dwarf; a high-redshift quasar is not excluded.
  It is not variable, and nothing about it is an artefact.

## Already reported? TNS and Roman's RAPID pipeline

`python -m roman_psf catalog tns` searches the Transient Name Server
(TNS) through its public CSV search, without an API key. Every response
is cached in `data/external/fornax-a/tns/` with its URL, date and
SHA-256. The result is `fornax-a-firstlook/tns.json`.

- **RAPID does report to TNS.** The TNS search form lists "RAPID" as
  reporting group 227 and "Roman - WFI" as discovery instrument 312.
  - 14 objects carry the RAPID group or a RAPID internal name; 15 have
    Roman-WFI discovery data.
  - The first was discovered on 2026-10-03, the latest on 2026-11-13.
  - The reports were sent by two individual TNS users plus the ALeRCE
    and LVRA accounts.
  - All are in other Roman fields: near RA 59°, Dec −49° and RA 295°,
    Dec +46°.
- **No RAPID or Roman-WFI object lies in the Fornax A field**
  (RA 50.12–51.28, Dec −37.83 to −36.73).
- **TNS has 10 objects in the field.** Six are AT reports from Shadow,
  BlackGEM, ATLAS/GOTO and ASAS-SN/Gaia (2019–2026). Four are historical
  NGC 1316 supernovae (SN 1980N, 1981D, 2006dd, 2006mr) plus 1965J.
- **None of the 113 leads has a TNS object within 5″,** so none has been
  reported before. Every lead CSV now has `tns_name`, `tns_sep_arcsec`,
  `tns_reporter`, `tns_discovery_date`, `tns_discovery_mag` and
  `tns_within_2arcsec` columns (empty or False here).
- Since RAPID reported nothing in this field, there are no RAPID objects
  missing from our lists to explain. The code to explain such misses
  (`why_missed` in `tns.py`) runs again whenever the search is repeated.
- **Search quirk:** without an explicit date range, the instrument
  filter returned no rows. The Roman queries therefore use a
  2025-01-01 → today range, and the field query is run both with and
  without dates.

## Caveats

- **Colours:** 0.4″ apertures without PSF matching. F213's PSF is
  broader, so colours involving it are biased for compact sources.
- **Photometry:** L3 mosaic photometry shows bright-star (≲19 mag)
  inconsistencies between bands, so bright-source colours should be
  re-measured from L2.
- **Variability:** the filters were observed hours apart, and one
  observation of the field does not test long-term variability.
- **External catalogues:** SIMBAD and VizieR came from the CfA mirrors,
  and Gaia from the Data Lab mirror (ESA was in maintenance).
  J/A+A/608/A142 returned 0 rows in this field.
- **Masks:** bright-star and NGC 1316 masks are radius-based. Diffraction
  spikes of very bright stars reach beyond them.
