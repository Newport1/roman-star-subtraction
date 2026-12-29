# Fornax A: a blind second look at the uncatalogued detections

**Status: done (2026-12-28).** The protocol was committed (fd0f4ef) before the set
was built, and the key's hash (8fb649c) before any review. The results are under
"Results". Numbers: `reports/fornax-a-spikes/summary_blind_look.json`.

**Short answer.** The 79% stands.
- Blind reviewers agree with the first look on real against not real for 90% of the
  293 detections (kappa 0.70).
- They pass the controls easily:
  - 0 of 20 catalogued sources were called not real
  - 3 of 39 empty positions were called real
- With a third look on the 30 disputed detections, the real share is 78%
  (95% range 71–84%). The two looks bound it between 73% and 84%.
- None of the four shortlist objects changes side.
- Two majority results are wrong, and the correction leaves the share at 229 of 293.
  - 206865 is a flagged bad pixel that sits on one detector pixel in every band.
  - 336716 is a real faint source with a hot pixel 2–3 px away on one detector.
  - The two cancel.
  - An earlier version of this report called 336716 a hot pixel. That came from a
    check that was too crude; it is corrected below.
- Follow-up (2026-12-29): light at more than one detector position.
  - Of the 217 real detections seen in other bands, 211 have their light at two or
    more detector positions.
  - None is at one position and missing at the others.
  - 6 cannot be tested with the data on disk.

**Question.** 232 of the 293 uncatalogued detections in the released sky
([fornax-a-newzone-vetting.md](fornax-a-newzone-vetting.md)) were judged real
(79%, 95% range 71–86% for the choice of stars). That rests on one look by one
reviewer, who also built the pipeline, and the look was not blind. How much of the
79% holds when reviewers who have not seen those labels look again?

## Inputs

- Detections: the 293 rows of
  `data/processed/fornax-a/newzone-vetting/_long-spikes/vetting.csv` (run
  `spikes-detector-long-spikes`).
- First labels: `configs/fornax-a-newzone-classes.json`, as matched to these rows by
  `newzone.assign_classes` (column `class` of `vetting.csv`).
- Images: only files already on disk. The star-subtracted and unsubtracted F158 cut-outs
  (`spikes-detector-long-spikes/cutouts/`), and the F062, F146 and F213 L2 exposures
  that the vetting run lists as covering each position. No downloads.

## Controls

About 60 hidden controls are drawn by code, with seed 20261229, from the sets the
vetting run already measured (`newzone-vetting/_long-spikes/targets.json`):

1. **20 catalogued sources.** From the `real` set: sources in the released sky that
   are in `master_l3`. They are matched to the 293 in F158 brightness: the 293
   segment magnitudes are cut into 20 equal-count bins, and one source is drawn at
   random from those with a magnitude in each bin. The expected answer is a real
   source (distinct faint source or galaxy).
2. **20 empty positions off spikes** and 3. **20 empty positions on spikes.** From the
   `random` set: positions around the same stars, at the radius of a test detection,
   with no `master_l3` source and no detection within 1″. Off spike means at least
   3° from the star's own spike directions, on spike within 2°. The expected answer
   is "not real". The best answer is "nothing at the centre", but any other class
   that is not real also counts as right.

If a set has fewer candidates than needed, all are used and the shortfall is stated.

## What the reviewers see

- **One panel per item**, at most 800 px wide, the same layout for every item:
  - star-subtracted F158 at 4.4″ and at 13″
  - unsubtracted F158 at 4.4″
  - F062, F146 and F213 at 4.4″: the inverse-variance mean of the L2 exposures on disk
    that cover the position, or the words "no image" where there are none
- Every image is centred on the item and marked with the same two short ticks. Each
  uses an asinh stretch in units of its own robust scatter.
- **No id, coordinate, magnitude, distance to a star, band verdict, catalogue match
  or first label** is in the image or in its file name. File names are random
  six-letter codes from the same seed. Panel titles name only the band and the scale.
- The set is shuffled with the seed and split into batches of about 50. Each batch
  gets about its share of controls, and so of each control type.
- The set lies outside Git in `data/processed/fornax-a/newzone-blind/set/`. The key
  (code → detection or control) lies in `data/processed/fornax-a/newzone-blind/key/`,
  which no reviewer is given. Only the key's SHA-256 is committed, before the first
  batch is reviewed.

## Classes, as the reviewers read them

| class | meaning |
|---|---|
| distinct faint source | a separate compact or small source at the centre |
| galaxy or part of one | a galaxy, or a knot, arm, companion or edge of one, at the centre |
| spike of a very bright star outside its model | a straight streak at the centre that continues in the 13″ view, from a star outside the image |
| spike residual | light left on a diffraction spike: a streak, or a piece of one, at the centre |
| unmodelled star | the rays or the core of a star |
| smooth halo | no separate source: smooth light of a bright galaxy |
| bright galaxy core | pieces of the bright core of a large galaxy |
| detector defect | hot or bad pixels: sharp single pixels, columns or rows |
| nothing at the centre | no source and no feature at the centre |
| unclear | cannot be decided |

"Real" means distinct faint source or galaxy or part of one, as in the first count.
Every other class, "unclear" included, counts as not real.

## Reviewers

- A fresh agent per batch, on the default model, started with the path of its batch
  folder, the class table above and the answer format, and nothing else. It is told to
  read only the images in that folder, and that some items may show nothing.
- Answer format, one line per image: `code, class, confidence (1–3), reason`, with a
  short reason. The answers are saved exactly as returned, one file per batch, and are
  not edited. Lines that cannot be read are counted as missing, not guessed.
- One or two agents run at a time.
- **Third look.** Where the blind label and the first label disagree on real against not
  real, a fresh agent sees the same panel and neither label, with the same
  instructions. Third-look items are re-shuffled and given new codes. So are about 10
  random controls, mixed in so that the third look cannot assume every item is a
  disputed one.

## Scoring

Done by `src/roman_psf/blindlook.py`, after all batches are answered.

1. **Real against not real** between the first label and the blind label, on the 293:
   percent agreement and Cohen's kappa.
2. **Full classes** on the 293: percent agreement and Cohen's kappa, over the ten
   classes.
3. **95% ranges** for both, from resampling the bright stars that the detections
   belong to (1,000 draws, seed 20261229), as for the 79%.
4. **Error rates from the controls:** the share of catalogued sources called not real,
   and the share of empty positions called real (off and on spikes apart).
5. **Majority result** on real against not real: first, blind and third look where
   there is one, otherwise first and blind, which then agree. A **revised real share**
   is the majority share with its 95% range over stars. A **disagreement range** runs
   from the share that both looks call real to the share that either calls real.
6. A table of every detection whose class changed, whether any of the four shortlist
   objects in the released sky (26077, 257708, 271107, 192921) changed, and every
   item a reviewer called odd.

## What would change the quoted 79%

Fixed before the run:

- **The test fails** if the blind reviewers call more than 20% of the catalogued
  sources not real, or more than 20% of the empty positions (on and off spikes
  together) real. Then the report says so, nothing is tuned or rerun, and the 79%
  stays, described as one unblinded look.
- Otherwise, **the 79% is replaced** by the revised real share and its disagreement
  range if either of these holds:
  - the revised share lies outside 71–86%, the 95% range of the first look
  - kappa on real against not real is below 0.6
- Otherwise the 79% stays, quoted with the blind kappa and the disagreement range
  beside it.

## The set as built

- **Command:** `python -m roman_psf.blindlook build --workers 2`.
- **Contents:** 353 items: the 293 detections, 20 catalogued sources, 20 empty positions off
  spikes and 20 on spikes. They are in 7 batches of 50 or 51 items. Each batch holds 41 or 42
  detections and 2 or 3 controls of each type. No control set ran short.
- **Size:** 83 MB of PNG panels, 780 × 530 px each.
- **Key:** `newzone-blind/key/key.json`, SHA-256
  `1e4492a87e32fb835e575c2532fed1cb15c98e5892e1cc7ce343a0a5657cefa3`.
- **Reviewer brief:** `newzone-blind/reviewer_prompt.txt`, the same for every batch except the
  folder path.

## Departures

Written before any batch was reviewed:

1. The catalogued controls are matched in the magnitude of the detection's own flux. Segment
   magnitudes exist only for the 293, so the bins use the 293 segment magnitudes and the
   detection-flux magnitudes of the candidates. The controls drawn run from F158 21.0 to 27.8.
   The 293 run from 17.9 to 28.2, median 26.0.
2. The `real` and `random` sets of the vetting run hold no covering-exposure list, so
   `blindlook.coverage_of` works it out again from the exposure footprints in the same way.
   For the 293 it gives exactly the list the vetting run saved.
3. A first build stopped on an empty position just outside its cut-out's bounding box, after
   28 panels. Nobody had looked at them. They were moved to `newzone-blind/_failed-build-2026-12-28/`
   and the set was built again from the start with the same seed.
4. One answer line in batch 7 (`ptqgcl`, a control on a spike) names a class without its
   "a" ("spike of very bright star outside its model"). As the protocol says, it is
   counted as missing, not read. It would have counted as not real, which is right
   for that control.
5. Found in review after scoring (2026-12-29): `_cut` gave a wrong window when an
   item's centre was outside its cut-out. A negative index wrapped round, and a centre
   past the upper edge gave a short window. Fixed, with a test.
   - In the set as built, 4 controls had their centre outside the cut-out, all empty
     positions off spikes. None of the 293 detections, none of the catalogued
     controls and none of the third-look controls was affected.
     - kkmdrw: centre at negative x, so the window was wrong.
     - mbxsbn, uoqjcn and suizlx: centre past the upper edge, so the windows were short.
   - The reviewers answered kkmdrw, mbxsbn and uoqjcn "nothing at the centre" and
     suizlx "smooth halo". All four count as right.
   - Without them the error on empty positions off spikes is 2 of 16 (12.5%), and on
     all empty positions 3 of 35 (8.6%). Both are inside the 20% line.
   - The set was not rebuilt or reviewed again, and the answers stand as given.
   - List: `newzone-blind/cut_audit.json`.
6. Also found in review: with no readable third answer for a disputed detection, the
   majority got one vote each way and returned "not real". `score` now gives no
   revised share and no verdict while any disputed detection lacks a third answer.
   It reports "incomplete" with the list instead. It made no difference here: all 30
   disputed detections had a third answer.
7. Also found in review: a detection whose blind answer was missing or unreadable was
   left out, and the share was computed on the rest. `score` now also withholds the
   share and the verdict while any detection lacks a readable blind answer, and lists
   them. A missing control is still reported but does not block the verdict.
   - Rerun: all 293 detections were answered. The only unreadable line (ptqgcl) is a
     control, so the verdict is unchanged.

## Results

7 reviewers, one per batch, plus one for the third look, all fresh. Answers:
`newzone-blind/answers/`, one file per reviewer, each the reviewer's reply as returned. Their
SHA-256 are in the summary's `inputs`.
352 of 353 answers could be read.

**Agreement with the first look, on the 293** (95% ranges from resampling stars):

| | agreement | Cohen's kappa |
|---|---|---|
| real against not real | 89.8% [86.0, 93.2] | 0.70 [0.57, 0.80] |
| full classes | 76.8% [71.2, 82.7] | 0.66 [0.58, 0.75] |

Most class changes stay on the same side. 25 of 68 are "galaxy or part of one" →
"distinct faint source", and 5 are "unclear" → "distinct faint source".

**Controls** (answered on the wrong side of real against not real):

| control | blind batches | third look |
|---|---|---|
| catalogued sources | 0 of 20 (all real: 15 distinct, 5 galaxy) | 0 of 1 |
| empty, off spikes | 2 of 20 (2 galaxy edges; 16 nothing, 1 halo, 1 unclear) | 0 of 2 |
| empty, on spikes | 1 of 19 (1 galaxy; 12 spike residual, 4 nothing, 2 outside-model spike) | 0 of 7 |
| all empty | 3 of 39 (7.7%) | 0 of 9 |

Both are far inside the 20% fail lines.

**Real share**

| | real share |
|---|---|
| first look | 79.2% (232) |
| blind look alone | 77.8% [70.8, 83.8] |
| majority of first, blind and third look | 78.2% [70.9, 84.2] (229) |
| both looks real … either look real | 73.4% … 83.6% |

The revised share is inside 71–86% and kappa is above 0.6, so by the rule fixed in
advance **the 79% stays**. It is now quoted with kappa 0.70 and the 73–84% range.

**The 30 disputed detections.** The first look called 17 of them real and the
blind look 13. The majority, including the third look:
- 13 move to not real:
  - smooth galaxy light: 186156, 63513, r2-109726, 608710, r2-620690, r2-332825
  - spike light: 193065, 668380, 640043, 525807, 328056, 532983
  - 336716, called a defect by the third look because of a hot pixel next to it.
    It is real (below).
- 10 move to real:
  - first labelled "unclear": 25448, r2-100203, 25443
  - first labelled smooth halo: 590310, 89003, 89927, 608712
  - first labelled unmodelled star: 286662, 64314
  - first labelled detector defect: 206865, which is wrong: it is a bad pixel (below)
- 7 keep their first side.

**Shortlist.** All four in the released sky stay real.
- 26077 and 271107: galaxy, in both looks.
- 257708 and 192921: galaxy in the first look, distinct faint source in the blind look.

**What the reviewers flagged as odd** (22 items)
- **Detections where a reviewer saw pixel patterns repeated across bands:**
  - 88783: called a defect in both looks.
  - 206865: "sharper than the PSF in all bands".
  - 336716: "sharp black-white pixel pair".
  I measured each in its L2 exposures (below).
- **Detections on streaks:** 25246, 413666, 668119.
- **Detections in chains of knots:** 669749, 385983, 91878.
- **Detections in crowded fields:** 327901, 465959, 553002, 328056.
- 335453: masked pixels at the centre in F062.
- Three empty controls: one at a mask edge, one with no F158 data, one with a
  repeated pixel pattern.
- No reviewer described anything as new or of an unknown kind.

**Same detector pixel in every band.** Each band's exposures of this field were taken
at the same pointings, dithered by under a pixel. So a hot pixel lands on the same
sky position in every band, and to the eye it looks "seen in all bands".
- 206865 sits on WFI16 (2421, 2419) in all 10 of its exposures, in all four bands.
- 88783 sits on WFI04 (1403, 3357) in all 5.
- For both, every exposure's aperture holds a pixel that the DQ flags as unusable. So
  neither has a usable measurement in any band, and neither was "confirmed". The
  first look's "detector defect" is right for both.
- 336716 is not a defect.
  - In every F146 and F158 exposure there is a compact excess of about 0.3 DN/s
    (error 0.04) at the centre.
  - That holds at all six detector positions: WFI16 at (1954, 1011) and (3836, 1020),
    WFI17 at (1966, 2104) and (3857, 2124), and WFI13 at two more in F158.
  - A hot pixel of 282 DN/s, flagged in the DQ, sits 2–3 px from the centre on WFI17
    only. That is the "black-white pair" in the panels, and it misled both the third
    look and my first quick check, which took the peak of a 5 × 5 box.
  - The aperture photometry, which leaves out flagged pixels, finds the source
    everywhere.
- Correction to the first version of this report (75de741). That version said
  336716 is a hot pixel that fooled the band check. It is not, and the band check
  was not fooled.

The plain majority (229 real) counts 206865 as real and 336716 as not real. Both are
wrong, so the corrected count is also 229 of 293 (78.2%). The majority is quoted as
the protocol fixed it.

## Follow-up: is the light at more than one detector position? (2026-12-29)

**Why.** The bands share pointings, so a defect can sit on the same sky position in
every band. A real source moves on the detector between the dithered pointings of
one band and between detectors. So for each target I grouped all its L2 exposures
on disk, F158 included, by detector position: same detector, within 3 px. Then I
asked whether the light is at two or more of those positions.
- Code: `src/roman_psf/detpos.py`.
- Numbers: `reports/fornax-a-spikes/summary_detector_positions.json`.
- Per position and band: `newzone-vetting/_long-spikes/positions/positions.csv`.

**How.** It reuses the vetting run's per-exposure forced photometry: an aperture of
radius 0.2″, sky from 0.6–1.0″, and pixels flagged unusable left out. No image is
read again.
- **Error scaling.** At the empty positions around the same stars, spike positions
  included, the per-exposure aperture S/N scatters by 1.38 (F062), 2.00 (F146),
  1.87 (F158) and 1.23 (F213), not by 1.
  - That scatter holds pixel noise, the noise of the sky annulus, faint sources below
    detection and, near the stars, their light.
  - It is **not shown to be a fault of the Roman L2 error arrays**, and it should not be
    quoted as one.
  - Every error is multiplied by these factors, so that S/N 3 means about the same
    chance level at every position.
- **Signal at a position:** S/N ≥ 3 in some band.
- **Missing at a position:** while another position has signal in a band, this one
  is fainter by 3σ or more in that band.

**Calibration**

| targets | two or more positions | one position only | at one, missing at others | one, others too shallow | nowhere at S/N 3 |
|---|---|---|---|---|---|
| catalogued sources matched in S/N (293) | 279 | 13 | 0 | 1 | 0 |
| empty positions off spikes (200) | 5 | 10 | 0 | 3 | 182 |
| empty positions on spikes (70) | 42 | 2 | 3 | 6 | 17 |

Off spikes, the test passes 2.5% of empty positions. On spikes it passes most of
them, because the L2 exposures still hold the spike light. **This test finds defects,
not spike light.** Spike light is what the visual classes and the long-spike flag
are for.

**Sensitivity to the error scaling.** Larger errors make "missing at the other
positions" harder to reach, so a larger scale could hide a defect. Here is the same
test with two other choices of scale:
- no scaling;
- the scale from empty positions off spikes only: 1.20, 1.58, 1.47 and 1.16.

| scale | 217: two or more | one only | at one, missing at others | others too shallow | nowhere at S/N 3 | empty off-spike positions passing |
|---|---|---|---|---|---|---|
| all empty positions (used) | 211 | 3 | 0 | 2 | 1 | 5 of 200 |
| empty positions off spikes | 213 | 3 | 0 | 1 | 0 | 8 of 200 |
| none | 214 | 3 | 0 | 0 | 0 | 15 of 200 |

- **None of the 217 becomes "at one position, missing at others" under any of the
  three.**
- Without scaling, two other detections, neither among the 217, do:
  - 27316, which the first look labelled smooth halo, so not real already;
  - 525807, a distinct faint source in the first look, not band-confirmed. The blind
    majority already calls it spike light.
- With the off-spike scale, r2-380466 is no longer flagged.
- Without scaling, 7.5% of empty off-spike positions pass "two or more positions".
  The scale used keeps that at 2.5%.

**The 217 real detections seen in other bands**
- 211 have light at two or more positions.
- 3 are at one position only, so they cannot be tested: 295539, r2-203600 and
  r2-658912, all galaxy pieces at the edge of the coverage.
- 2 have light at one position, and the others are too shallow to say:
  552813 and r2-145691.
- 1 reaches S/N 3 at no single position: 413012. Its signal comes only from
  combining positions.
- **None is at one position and missing at the others.**

So the test finds no new defect. The real share stays 232 of 293 for the first
look, and "confirmed in other bands" stays 217.

**All 293**
- One is at one position and missing at others: r2-380466, which the first look
  already labelled an unmodelled star.
- Three have no usable exposure at all: 206865, 88783 and 295690. Each has a pixel
  flagged unusable in every aperture, and all three were already labelled detector
  defects.

**Shortlist.** 26077, 257708, 271107 and 192921 all have light at two or more
detector positions.

**Settling the 6 that cannot be tested.** I fitted each program-1060 exposure not on
disk to its catalogue, to find where it would put each of the 6.
- Only one would land on a new detector position. That takes 21 more cal files,
  about 4.5 GB.
- The other 5 have no exposure in the program at another position.
- No download was started.

## Reviewer runs

All eight reviewers ran on the same default model as the rest of this session. The
model is named in the chat report, not here: model names stay out of the repository.
Times are UTC on 2026-12-29, from the session log. The starts of batches 1 and 2 are
missing from the log and are computed from their run times.

| batch | images | start | end | run time |
|---|---|---|---|---|
| batch_01 | 51 | 03:18:20 | 03:20:16 | 116 s |
| batch_02 | 51 | 03:18:20 | 03:20:56 | 156 s |
| batch_03 | 51 | 03:20:46 | 03:22:54 | 126 s |
| batch_04 | 50 | 03:21:16 | 03:23:09 | 113 s |
| batch_05 | 50 | 03:23:09 | 03:25:00 | 110 s |
| batch_06 | 50 | 03:23:25 | 03:25:20 | 114 s |
| batch_07 | 50 | 03:25:15 | 03:27:05 | 109 s |
| third_01 | 40 | 03:27:31 | 03:29:36 | 123 s |
