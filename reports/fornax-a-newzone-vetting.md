# Fornax A: vetting the uncatalogued detections near bright stars

Code: `src/roman_psf/newzone.py`, run as `python -m roman_psf spikes newzone
--work data/processed/fornax-a/spikes-detector-long-spikes`. Tests: `tests/test_newzone.py`.
Numbers: `reports/fornax-a-spikes/summary_newzone.json`. Visual classes:
`configs/fornax-a-newzone-classes.json`. Tables and figures stay outside Git, in
`data/processed/fornax-a/newzone-vetting/_long-spikes/` (`vetting.csv` has one row per
detection, `shortlist.png` is the contact sheet).

**Question.** Subtracting the bright stars released 18.4 arcmin² of sky. It holds
293 F158 detections that are not in `master_l3`. Which are real, and is any of
them unusual?

**Short answer.**
- **232 of 293 (79%) are real sources**, judged by eye (95% range 71–86% for the
  choice of stars). 217 of them are also detected in other Roman bands, 11 could
  not be tested there, and 4 were tested and not confirmed.
- 41 are artefacts: 38 pieces of star light and 3 detector defects. 11 are smooth
  light of bright galaxies. 9 are unclear.
- **Nothing stands out as new or anomalous.** There is no moving object, no
  convincing variable, and no bright source without an ordinary explanation.
- Eight objects are worth a closer look. All have a likely ordinary explanation.
  Four are in the current list. Four lie in sky that is no longer released. One of
  the eight, 26077, was added because of the new exposures.

- **96 of the 293 are cut by the edge of a mask.** Many of these are pieces of sources
  that are already catalogued, not new ones.

**The lists.** The first list had 397 detections in 21.4 arcmin². Then the long
spikes of the brightest stars were flagged and the released area was derived again
([details](fornax-a-spikes.md)). 250 detections remained, 147 left and 49 were new,
299 in all. The flags were then moved onto each star's own spikes, and the spikes of a
star outside the field were added. 8 more left and 2 came in: 293.
21 more exposures in F062, F146 and F213 were added on the same day. They are used
for all lists below.

## Classes

Current list (293):

| class | all | confirmed in other bands | not confirmed | F158 only |
|---|---|---|---|---|
| distinct faint source | 110 | 104 | 4 | 2 |
| galaxy, or part of one | 122 | 113 | 0 | 9 |
| spike of a very bright star, outside its model | 0 | 0 | 0 | 0 |
| other spike residual | 21 | 9 | 10 | 2 |
| star without a model (its rays or core) | 17 | 15 | 1 | 1 |
| smooth light of a bright galaxy | 11 | 5 | 5 | 1 |
| core of the bright galaxy at 50.672, −37.209 | 0 | 0 | 0 | 0 |
| detector defect | 3 | 0 | 0 | 3 |
| unclear | 9 | 7 | 0 | 2 |

First list (397), before and after the 21 new exposures (tables in
`newzone-vetting/_first-list-with-new-exposures-2026-12-12/`):

| class | all | confirmed | not confirmed | F158 only |
|---|---|---|---|---|
| distinct faint source | 158 | 111 → 149 | 1 → 5 | 46 → 4 |
| galaxy, or part of one | 134 | 79 → 122 | 0 → 1 | 55 → 11 |
| spike of a very bright star, outside its model | 26 | 0 → 24 | 1 → 1 | 25 → 1 |
| other spike residual | 26 | 11 → 13 | 6 → 11 | 9 → 2 |
| star without a model (its rays or core) | 18 | 17 → 18 | 0 → 0 | 1 → 0 |
| smooth light of a bright galaxy | 14 | 4 → 5 | 4 → 7 | 6 → 2 |
| core of the bright galaxy at 50.672, −37.209 | 9 | 9 → 9 | 0 → 0 | 0 → 0 |
| detector defect | 3 | 0 → 0 | 0 → 0 | 3 → 3 |
| unclear | 9 | 3 → 6 | 1 → 1 | 5 → 2 |

- **Left since the list of 299:** 88784, 89939, r2-42546, r2-73234, r2-94559, r2-94596,
  r2-94774 and r2-94776. **New:** 47482, a smooth patch from the first list, and
  r3-59754, the faint tail of a galaxy.
- **Cut by a mask edge** (the segment touches it): 96. Of these, 71 are judged real, but
  only 16 of them lie outside the light of a catalogued source. Among the 197 others it
  is 81 of 161.
- **Classes are carried from run to run by position.** 7 were matched at 0.10–0.27″. They
  were looked at again and all fit. `vetting.csv` has the distance and the original id.
- **What the new exposures showed.** 125 of the 150 detections that had only F158
  can now be tested. Of the 101 judged real by eye, 81 are confirmed, 5 are not and
  15 still have no other band. No class was changed because of them.
- **The band test cannot tell sources from star light:** 24 of the 25 long-spike
  pieces pass it too.
- **The 5 not confirmed, and one that already was not,** were looked at in every
  band. They are faint specks (F158 26.2–28.2) and one galaxy edge, beside or on a
  spike. Most have one exposure per other band, which is too shallow for them.
  Three seem strong in F158 (S/N 25–32), but that is spike light in the aperture.
- The classes come from one look by one reviewer at the star-subtracted F158
  thumbnails, plus panels of every band on disk for 84 detections. The 49 new ones
  (and r3-59754) were looked at in F158 only. 31 of them are parts of galaxies, many at the edge of
  the released sky. A blind second look (2026-12-28,
  [fornax-a-newzone-blind-look.md](fornax-a-newzone-blind-look.md)) agrees on real
  against not real for 90% (kappa 0.70). With a third look on the disagreements,
  78% are real (95% range 71–84%; 73–84% between the two looks). By the rule fixed
  beforehand, the 79% stands. A check across detector positions (2026-12-29) found
  no new defect: 211 of the 217 band-confirmed real detections have their light at
  two or more detector positions, and 6 cannot be tested.
- The real ones are faint: median F158 26.0, 80% between 23.1 and 27.4.
- 135 of the 232 lie in the light of a source that is already catalogued (1.5
  semi-major axes), many as a knot, an arm or a companion. So about 97 are
  separate additions to the catalogue.
- 92 of the 232 have a counterpart in another survey.

## Method

- **Forced photometry** in 0.2″ apertures (0.6–1.0″ annulus) on 735 L2 exposures
  in F062, F146, F158 and F213. Within 3° of a spike, the flux at the position
  mirrored through the star is subtracted.
- **Confirmed** means ≥ 3σ in the other bands together or ≥ 4σ in one. This holds
  for 279 of 280 catalogued control sources and for 22 of 253 random empty
  positions (9%).
- **Colours** are compared with 8,837 catalogued sources measured the same way, at
  matched magnitude. No tie to nearby Kron magnitudes is used, because that fails
  near NGC 1316.
- **Other checks:** persistence, single-exposure flux, variability between
  exposures, centroid motion, and a match with every catalogue cached for the
  field (Legacy DR10, Gaia, SIMBAD, NED, TNS, the NGC 1316 cluster lists).
- **Streaks.** A detection is a piece of a distant spike if a straight streak of
  ≥ 8σ runs through it, points within 5° at a G < 9.5 star 1,560–9,000 px away, and
  lies within 1.5° of that star's spike direction.

## Spikes that reach beyond the model

26 detections of the first list were pieces of the spikes of two stars: 17 of Gaia
4854535774426397184 (G 8.6) and 9 of Gaia 4854543127410402048 (G 7.3). They lay
1,890–3,970 px from the star. The star model ends at 1,560 px, so this light was
never subtracted. That sky is now flagged and left out, and all 26 are gone.

## Correction: the "purity" of the new detections

`fornax-a-spikes.md` first gave a purity of 0.94 [0.89, 0.99] for the first list.
That number has two faults:

1. It counts any light seen in two bands as real. Spike light, star rays and galaxy
   haloes appear in every band.
2. It was measured only where F146 and F213 images were on disk. 25 of the 26
   long-spike pieces lay elsewhere.

The number is now called "light confirmed in another band". The share of real
sources by eye is 292 of 397 (74%) for the first list and 232 of 293 (79%) now.

## Objects worth a closer look

F158 is the magnitude of the detected segment. The colours are from 0.2″
apertures; "absent in F062" means below 2σ.

| id | in the current list | RA, Dec | F158 | what it looks like | likely explanation |
|---|---|---|---|---|---|
| 26077 | yes, as 22192 | 51.08963, −36.94779 | 22.2 | very red galaxy 0.6″ from a brighter red galaxy, in one halo; absent in F062 (F062−F158 > 4.4), F158−F213 +0.6 | close pair of distant, old or dusty galaxies |
| 257708 | yes, as 260562 | 50.76452, −36.93190 | 25.1 | compact, very red: absent in F062 (F062−F158 > 3.0), F158−F213 +1.1 | distant or dusty galaxy |
| 271107 | yes, as 264600 | 50.73148, −36.90987 | 23.8 | elongated, red: absent in F062 (F062−F158 > 2.9), F158−F213 +0.7 | dusty edge-on galaxy |
| 192921 | yes, as 178039 | 50.80544, −37.03005 | 23.4 | next to a thin red streak 3.4″ from a spiral galaxy | edge-on background galaxy |
| 408698 | no | 50.58177, −37.54602 | 23.3 | Y-shaped galaxy | merger |
| 48595 | no | 51.01180, −37.13856 | 22.8 | curved filament with knots | interacting galaxy |
| 14004 | no | 51.15694, −37.08863 | 25.7 | row of blue knots beside a diffuse galaxy | clumpy or interacting galaxy |
| 436325 | no | 50.55770, −37.26853 | 22.3 | compact source on a faint blue patch, 0.8″ from a catalogued NGC 1316 cluster candidate | star cluster in front of, or inside, a faint galaxy |

- **The four marked "no"** are real, judged by eye, and confirmed in other bands
  (48595 with the new exposures). They left the list because the rule no longer
  releases their sky.
- **26077** had only F158 images before. It is 112σ in F146, 147σ in F158 and 63σ in
  F213, but 1.4σ in F062. F062 rests on one exposure. Its brighter neighbour
  (F158 20.6, in `master_l3`) is barely visible there too. Legacy DR10
  and WISE each have a source within 1″. No distance is known. A spectrum or more bands would
  give one.
- **257708** is the most unusual in colour (7.4σ redder in F158−F213 than
  catalogued sources of the same brightness). It lies 5.4″ from a G 16.4 star, but
  apertures on the same circle around that star show no such light: with the new exposures it is 33σ
  in F146 and 25σ in F213, and 0.5σ in F062. Sources like it are known
  from deep infrared surveys. A distance needs more bands.
- **192921.** The streak itself is already in `master_l3`. It lies roughly across
  the direction to the spiral (72°, where a lensed arc would be near 90°), but 3.4″
  is far too wide an arc for one ordinary spiral galaxy. Lensing is not supported.
- **408698, 48595 and 436325** are in Legacy DR10.

## Why the other outliers were dropped

- **Variable or moving:** the highest chi² values belong to spike residuals and to
  the bright light of galaxies. Six show an apparent drift (0.17–0.55″): five
  are faint sources beside a spike that pulls the centroid, and 646032 is a galaxy
  of several parts. 89141 and
  201431 have F158 chi² of 6–7 per exposure, beside a spike band and a galaxy.
- **Odd colours:** 668119 and 526176, flagged after the new exposures, have spike
  light in the aperture. 35112 is a faint patch beside a spike. The rest is mostly
  spike light, the NGC 1316 side core and galaxy
  outskirts.
- **Absent in F062:** 289807, 334421, 335453 and 465416 are faint (F158 26.9–27.7) and their
  limits are weak. Many catalogued sources of that brightness look the same.

## Limitations

- **F158 only for 11 real sources.** No other-band image of their sky is on disk.
- **The 21 exposures** were chosen to cover the most F158-only detections of the
  first list: seven per band, picked one after another. They cover 133 of 144.
  Files and SHA-256 are in `receipts-l2-cal-newzone.json`.
- VHS, WISE and solar-system checks are not cached for the whole field and were
  not made.
- The photometry is in small apertures. It gives colours, not total magnitudes.
- A shape is now kept when its error estimate fails. No detection of either list
  gained a shape from this. 20 more reference sources have one. Ranks against the
  reference sources moved, and the shortlist did not change because of it.

## Next steps

- Done: the blind second look and the check across detector positions. Settling the
  6 untestable detections would need 21 more cal files (about 4.5 GB) for just one of
  them.
