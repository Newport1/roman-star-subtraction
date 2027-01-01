# Contributing

Issues and pull requests are welcome. This is a small, unreviewed project: if a
number looks wrong, saying so is a useful contribution.

Public repository: [https://github.com/Newport1/roman-star-subtraction](https://github.com/Newport1/roman-star-subtraction).
Install the distribution `roman-star-subtraction`. Import the package as
`roman_psf`.

## Start without any data

The tests use small synthetic images, need no downloads and no GPU, and are
the only workflow this repository can run without the archive products. With
[uv](https://docs.astral.sh/uv/) and CPython 3.14:

```bash
uv sync --locked
uv run --locked pytest -q
```

Tests marked `synthetic` are the unit suite. Tests marked `data` need the
Fornax A catalogs and mosaics and are skipped unless those files are present.
CI runs the synthetic tests.

These tests do **not** reproduce the published Fornax A numbers (released
area, injection recovery, or the 293 uncatalogued detections). There is no
small sample command that rebuilds that result without the large datasets.

## Rerun the Fornax A subtraction

This needs a lot of disk: about 13 GB of source catalogs, 47 GB of F158
mosaics, and many more GB of level-2 F158 exposures. The unpacked STPSF
reference data must be in `STPSF_PATH` (see the README). The steps below are
the order the work was done in. They have **not** been rerun end to end from a
fresh clone of this public repository, so please report where they break.

The published Fornax A result cannot be reproduced from a clone alone.

```bash
run="uv run --locked python -m roman_psf"

# 1. List and download the public products (repeat the list for F062, F146, F213).
$run archive list --program 1060 --filter F158 --manifest data/processed/mast-1060-f158.json
$run archive bulk --manifest data/processed/mast-1060-f158.json --kind mosaic --kind catalog \
  --raw data/raw/fornax-a --receipts data/processed/fornax-a/receipts-f158-mosaics.json

# 2. Build the merged catalog and cross-match it.
$run catalog build
$run catalog xmatch

# 3. The first (single-detector) model.
$run spikes all

# 4. The detector-dependent model. Download the level-2 exposures first:
#    archive bulk --kind cal --level L2 (same manifest).
$run spikes detector-holdout
new="--work data/processed/fornax-a/spikes-detector"
for step in detector-model fit validate products report; do $run spikes $step $new; done
```

`$run spikes --help` lists the remaining check steps. `archive bulk --dry-run`
shows the download size before anything is fetched.

## Where help is wanted

- **A second field.** Program 1061 was run only with the first model. Rerun it
  with the detector-dependent one.
- **Other filters.** Only F158 is done. Each filter needs its own PSF grids and
  star stack.
- **Residuals close to the star.** Inside 30 pixels they are still several times
  the pixel error.
- **Very bright stars** (G below about 9): ghosts, scattered light and spikes
  longer than the 1560-pixel model. They keep the old mask.
- **A sturdier mask rule.** Each magnitude bin rests on about 8 stars.
- **Sources cut by a mask edge** miss their catalog entry and look new.
- **Human eyes.** The 293 uncatalogued detections were classified only by AI.
- **A learned model** that beats the injection-recovery numbers in
  [reports/fornax-a-spikes.md](reports/fornax-a-spikes.md).

## Ground rules

- Keep downloaded data and generated images out of Git.
- Test new methods against the conventional one on the same stars.
- Say what you checked and what you did not. [AGENTS.md](AGENTS.md) has the
  provenance rules.
