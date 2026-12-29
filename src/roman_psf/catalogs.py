"""Build a deduplicated, band-merged master catalog from Roman L3 skycell source catalogs.

The input L3 catalogs come from romancal's source catalog step. Each skycell
catalog covers a 5000 x 5000 pixel tile; neighbouring tiles overlap, so a
source near a tile boundary appears in more than one catalog. Bit 59 of
``flagged_spatial_id`` is set when a source lies outside the core region of
its skycell (romancal ``SKYCELL_OVERLAP_BIT``), meaning a better measurement
is likely in another skycell. Deduplication here groups detections of the
same source from different tiles positionally and keeps one per group,
preferring a core-region detection and then the one farthest from its tile
edge. The original rows are never modified.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SKYCELL_OVERLAP_BIT = 59
AB_ZEROPOINT_NJY = 31.4  # m_AB = -2.5 log10(f / nJy) + 31.4
BANDS = ("F158", "F146", "F213", "F062")
ARCSEC = np.pi / (180 * 3600)

# Columns kept per band; fluxes are in nJy, sizes in arcsec, as in the input schema.
BAND_COLUMNS = (
    "ra", "dec", "x_centroid", "y_centroid", "kron_abmag", "kron_abmag_err", "kron_flux", "kron_flux_err",
    "psf_flux", "psf_flux_err", "aper04_flux", "aper04_flux_err", "segment_flux", "fwhm", "semimajor",
    "semiminor", "ellipticity", "kron_radius", "fluxfrac_radius_50", "sharpness", "roundness1", "is_extended",
    "det_significance", "nn_distance", "warning_flags", "image_flags", "psf_flags", "psf_gof",
    "flagged_spatial_id", "label",
)

# psf_flags follow photutils PSFPhotometry bit values.
PSF_FLAG_BITS = {
    1: "n_pixels_fit_partial", 2: "position_outside_image", 4: "non_positive_flux", 8: "no_convergence",
    16: "no_covariance", 32: "parameter_near_bound", 64: "no_overlap", 128: "fully_masked",
    256: "too_few_pixels", 512: "non_finite_position", 1024: "non_finite_flux", 2048: "non_finite_local_bkg",
    4096: "position_outside_fit_region",
}
# psf_flags bits that mean the PSF photometry itself is unusable.
PSF_FLAGS_BAD = 2 | 4 | 64 | 128 | 256 | 512 | 1024


def unit_vectors(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    cos_dec = np.cos(dec)
    return np.column_stack([cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)])


def chord(radius_arcsec):
    return 2 * np.sin(radius_arcsec * ARCSEC / 2)


def separation_arcsec(a, b):
    return 2 * np.arcsin(np.clip(np.linalg.norm(a - b, axis=-1) / 2, 0, 1)) / ARCSEC


def ab_mag(flux_njy, flux_err_njy=None):
    """AB magnitude (and error) from a flux in nJy; non-positive fluxes give NaN."""
    flux = np.asarray(flux_njy, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(flux > 0, -2.5 * np.log10(flux) + AB_ZEROPOINT_NJY, np.nan)
        if flux_err_njy is None:
            return mag
        err = np.where(flux > 0, 2.5 / np.log(10) * np.asarray(flux_err_njy, dtype=float) / flux, np.nan)
    return mag, err


def in_core(flagged_spatial_id):
    return ((np.asarray(flagged_spatial_id, dtype=np.int64) >> SKYCELL_OVERLAP_BIT) & 1) == 0


def _group_one_per_tile(n, pairs, tiles):
    """Union cross-tile pairs, closest first, never putting two rows of one tile in a group.

    This stops a chain of links from merging deblended neighbours of the same
    tile through their duplicates in another tile.
    """
    groups = _UnionFind(n)
    members = {}
    for a, b in pairs:
        ra, rb = groups._find(a), groups._find(b)
        if ra == rb:
            continue
        ta = members.get(ra, {int(tiles[ra])})
        tb = members.get(rb, {int(tiles[rb])})
        if ta & tb:
            continue
        keep, drop = min(ra, rb), max(ra, rb)
        groups.parent[drop] = keep
        members[keep] = ta | tb
        members.pop(drop, None)
    return groups.find_all()


class _UnionFind:
    def __init__(self, n):
        self.parent = np.arange(n)

    def find_all(self):
        parent = self.parent
        while True:
            grand = parent[parent]
            if np.array_equal(grand, parent):
                return parent
            parent = grand

    def union_pairs(self, pairs):
        for a, b in pairs:
            ra, rb = self._find(a), self._find(b)
            if ra != rb:
                self.parent[max(ra, rb)] = min(ra, rb)

    def _find(self, i):
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:
            self.parent[i], i = root, self.parent[i]
        return root


@dataclass
class BandCatalog:
    """Rows of one band's L3 catalogs, concatenated, plus the tile each row came from."""

    band: str
    columns: dict
    tiles: np.ndarray
    tile_names: list
    tile_shape: tuple = (5000, 5000)
    inputs: list = field(default_factory=list)

    def __len__(self):
        return len(self.tiles)


def read_band(raw_dir: str | Path, band: str, program=1060) -> BandCatalog:
    """Read every L3 skycell catalog of one band without modifying the inputs."""
    import pyarrow.parquet as pq

    band = band.upper()
    paths = sorted(Path(raw_dir).glob(f"r{program:05d}_p_*_{band.lower()}_cat.parquet"))
    if not paths:
        raise FileNotFoundError(f"No L3 {band} catalogs under {raw_dir}")
    parts, tiles, names, inputs = [], [], [], []
    dtypes = {}
    for index, path in enumerate(paths):
        available = set(pq.read_schema(path).names)
        present = [name for name in BAND_COLUMNS if name in available]
        table = pq.read_table(path, columns=present)
        part = {name: table[name].to_numpy(zero_copy_only=False) for name in present}
        for name, values in part.items():
            dtypes.setdefault(name, values.dtype)
        parts.append((table.num_rows, part))
        tiles.append(np.full(table.num_rows, index, dtype=np.int32))
        names.append(re.sub(r"_cat\.parquet$", "", path.name))
        missing = [name for name in BAND_COLUMNS if name not in available]
        inputs.append({"filename": path.name, "rows": table.num_rows, "bytes": path.stat().st_size,
                       **({"missing_columns": missing} if missing else {})})
    columns = {}
    for name in BAND_COLUMNS:
        dtype = dtypes.get(name, np.dtype("float32"))
        columns[name] = np.concatenate([part[name] if name in part else _fill(rows, dtype)
                                        for rows, part in parts])
    return BandCatalog(band, columns, np.concatenate(tiles), names, inputs=inputs)


def _fill(rows, dtype):
    """Placeholder values for a column a catalog does not carry: NaN, False or -1."""
    if dtype.kind == "f":
        return np.full(rows, np.nan, dtype=dtype)
    if dtype.kind == "b":
        return np.zeros(rows, dtype=bool)
    return np.full(rows, -1, dtype=dtype)


def edge_distance(catalog: BandCatalog):
    height, width = catalog.tile_shape
    x, y = catalog.columns["x_centroid"], catalog.columns["y_centroid"]
    return np.minimum.reduce([x, y, width - 1 - x, height - 1 - y])


def pair_separations(catalog: BandCatalog, max_arcsec=1.0):
    """Separations of all pairs within `max_arcsec`, split into cross-tile and same-tile pairs."""
    from scipy.spatial import cKDTree

    points = unit_vectors(catalog.columns["ra"], catalog.columns["dec"])
    pairs = cKDTree(points).query_pairs(chord(max_arcsec), output_type="ndarray")
    seps = separation_arcsec(points[pairs[:, 0]], points[pairs[:, 1]])
    cross = catalog.tiles[pairs[:, 0]] != catalog.tiles[pairs[:, 1]]
    return seps[cross], seps[~cross]


def deduplicate(catalog: BandCatalog, radius_arcsec: float):
    """Group detections of one source from different tiles and choose one per group.

    Only pairs from different tiles are linked, so neighbours deblended within
    one tile stay separate. The chosen row is in its tile's core region where
    possible, then farthest from its tile edge, then most significant.
    Returns (indices of chosen rows, copies per chosen row).
    """
    from scipy.spatial import cKDTree

    n = len(catalog)
    points = unit_vectors(catalog.columns["ra"], catalog.columns["dec"])
    pairs = cKDTree(points).query_pairs(chord(radius_arcsec), output_type="ndarray")
    pairs = pairs[catalog.tiles[pairs[:, 0]] != catalog.tiles[pairs[:, 1]]]
    seps = separation_arcsec(points[pairs[:, 0]], points[pairs[:, 1]])
    pairs = pairs[np.argsort(seps, kind="stable")]
    root = _group_one_per_tile(n, pairs, catalog.tiles)

    core = in_core(catalog.columns["flagged_spatial_id"])
    edge = edge_distance(catalog)
    significance = np.nan_to_num(catalog.columns["det_significance"].astype(float), nan=-np.inf)
    # lexsort: last key is primary. Best row first within each root.
    order = np.lexsort((-significance, -edge, ~core, root))
    sorted_root = root[order]
    first = np.ones(n, dtype=bool)
    first[1:] = sorted_root[1:] != sorted_root[:-1]
    chosen = order[first]
    copies = np.bincount(root, minlength=n)[root[chosen]]
    return chosen, copies


def match_nearest(points_a, points_b, radius_arcsec):
    """Mutual nearest neighbours between two point sets within a radius.

    Returns index arrays (ia, ib) and separations in arcsec.
    """
    from scipy.spatial import cKDTree

    if len(points_a) == 0 or len(points_b) == 0:
        empty = np.array([], dtype=int)
        return empty, empty, np.array([])
    limit = chord(radius_arcsec)
    d_ab, j_ab = cKDTree(points_b).query(points_a, distance_upper_bound=limit)
    d_ba, j_ba = cKDTree(points_a).query(points_b, distance_upper_bound=limit)
    ia = np.flatnonzero(np.isfinite(d_ab))
    ib = j_ab[ia]
    mutual = j_ba[ib] == ia
    ia, ib = ia[mutual], ib[mutual]
    return ia, ib, separation_arcsec(points_a[ia], points_b[ib])


def band_table(catalog: BandCatalog, chosen, copies):
    """Per-band columns for the chosen rows, with derived magnitudes."""
    c = {name: values[chosen] for name, values in catalog.columns.items()}
    out = {name: c[name] for name in BAND_COLUMNS if name not in ("x_centroid", "y_centroid", "label")}
    out["psf_mag"], out["psf_mag_err"] = ab_mag(c["psf_flux"], c["psf_flux_err"])
    out["aper04_mag"], out["aper04_mag_err"] = ab_mag(c["aper04_flux"], c["aper04_flux_err"])
    with np.errstate(divide="ignore", invalid="ignore"):
        out["snr_kron"] = c["kron_flux"] / c["kron_flux_err"]
    out["n_copies"] = copies.astype(np.int16)
    out["in_core"] = in_core(c["flagged_spatial_id"])
    out["edge_px"] = edge_distance(catalog)[chosen].astype(np.float32)
    out["tile"] = np.asarray(catalog.tile_names, dtype=object)[catalog.tiles[chosen]]
    out["label"] = c["label"]
    return out


def merge_bands(tables: dict, radius_arcsec: float, reference="F158"):
    """Merge per-band tables onto a master list seeded by the reference band.

    Each other band is matched to the master by mutual nearest neighbour;
    unmatched sources are appended as new master rows positioned by that
    band. Returns a dict of master columns: ra, dec, position_band, then
    `<band>_<column>` for every band, `<band>_sep` and `detected_<band>`.
    """
    order = [reference] + [band for band in tables if band != reference]
    ra = np.asarray(tables[reference]["ra"], dtype=float)
    dec = np.asarray(tables[reference]["dec"], dtype=float)
    position_band = np.full(len(ra), reference, dtype=object)
    rows_for = {reference: np.arange(len(ra))}  # master row -> band row (or -1)
    for band in order[1:]:
        t = tables[band]
        master_points = unit_vectors(ra, dec)
        band_points = unit_vectors(t["ra"], t["dec"])
        ia, ib, _ = match_nearest(master_points, band_points, radius_arcsec)
        new = np.setdiff1d(np.arange(len(t["ra"])), ib)
        start = len(ra)
        ra = np.concatenate([ra, np.asarray(t["ra"], dtype=float)[new]])
        dec = np.concatenate([dec, np.asarray(t["dec"], dtype=float)[new]])
        position_band = np.concatenate([position_band, np.full(len(new), band, dtype=object)])
        for earlier in rows_for:
            rows_for[earlier] = np.concatenate([rows_for[earlier], np.full(len(new), -1)])
        mapping = np.full(len(ra), -1)
        mapping[ia] = ib
        mapping[start:] = new
        rows_for[band] = mapping

    master = {"ra": ra, "dec": dec, "position_band": position_band.astype(str)}
    points = unit_vectors(ra, dec)
    for band in order:
        rows = rows_for[band]
        present = rows >= 0
        master[f"detected_{band}"] = present
        for name, values in tables[band].items():
            values = np.asarray(values)
            if values.dtype.kind == "f":
                column = np.full(len(rows), np.nan, dtype=values.dtype)
            elif values.dtype.kind == "b":
                column = np.zeros(len(rows), dtype=bool)
            elif values.dtype.kind in "iu":
                column = np.full(len(rows), -1, dtype=np.int64)
            else:
                column = np.full(len(rows), "", dtype=object)
            column[present] = values[rows[present]]
            master[f"{band}_{name}"] = column
        sep = np.full(len(rows), np.nan, dtype=np.float32)
        band_points = unit_vectors(master[f"{band}_ra"][present], master[f"{band}_dec"][present])
        sep[present] = separation_arcsec(points[present], band_points)
        master[f"{band}_sep"] = sep
    master["n_bands"] = sum(master[f"detected_{band}"].astype(np.int8) for band in order)
    return master


def add_colours(master, bands=BANDS, kind="aper04"):
    """Adjacent-band colours (and errors) from matched fixed-aperture magnitudes."""
    ordered = sorted(bands, key=lambda b: int(b[1:]))  # by wavelength: F062, F146, F158, F213
    for blue, red in zip(ordered, ordered[1:]):
        m1, e1 = master[f"{blue}_{kind}_mag"], master[f"{blue}_{kind}_mag_err"]
        m2, e2 = master[f"{red}_{kind}_mag"], master[f"{red}_{kind}_mag_err"]
        master[f"{blue}_{red}"] = (m1 - m2).astype(np.float32)
        master[f"{blue}_{red}_err"] = np.hypot(e1, e2).astype(np.float32)
    return master


def write_parquet(columns: dict, path: str | Path, metadata: dict | None = None):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    arrays = {}
    for name, values in columns.items():
        values = np.asarray(values)
        arrays[name] = pa.array(values.astype(str) if values.dtype == object else values)
    table = pa.table(arrays)
    if metadata:
        table = table.replace_schema_metadata({"roman_psf.manifest": json.dumps(metadata)})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(path)


def _histogram(values, bins):
    counts, edges = np.histogram(values, bins)
    return {"edges_arcsec": [float(e) for e in edges], "counts": counts.tolist()}


def file_sha256(path):
    import hashlib

    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def receipt_digests(receipts):
    """filename -> sha256 from download receipts (`files` entries)."""
    import json

    digests = {}
    for receipt in receipts or ():
        document = json.loads(Path(receipt).read_text(encoding="utf-8"))
        digests.update({entry["filename"]: entry["sha256"] for entry in document.get("files", [])})
    return digests


def verified_digest(path, digests):
    """(sha256, source) of the file on disk; a receipt that lists other bytes raises."""
    actual = file_sha256(path)
    expected = (digests or {}).get(Path(path).name)
    if expected is not None and expected != actual:
        raise ValueError(f"{path}: SHA-256 {actual} does not match receipt {expected}")
    return actual, "receipt" if expected else "computed"


def input_digest(entry, path, digests):
    """Hash an input file and label the digest's source.

    ``sha256_source`` is ``"receipt"`` when a download receipt lists the file and the file on disk
    still matches it (a mismatch raises), and ``"computed"`` when no receipt covers the file.
    """
    actual, source = verified_digest(path, digests)
    return {**entry, "sha256": actual, "sha256_source": source}


def refresh_manifest_digests(manifest_path, raw_dir, *, receipts=()):
    """Verify/label every input digest of an existing master manifest without rebuilding the table."""
    import json

    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digests = receipt_digests(receipts)
    inputs = []
    for entry in manifest["inputs"]:
        bare = {k: v for k, v in entry.items() if k not in ("sha256", "sha256_source")}
        checked = input_digest(bare, Path(raw_dir) / entry["filename"], digests)
        recorded = entry.get("sha256")
        if recorded is not None and recorded != checked["sha256"]:
            # The table was built from other bytes; keep that record instead of overwriting it.
            raise ValueError(f"{entry['filename']}: SHA-256 {checked['sha256']} does not match "
                             f"the digest {recorded} recorded when the catalog was built")
        inputs.append(checked)
    manifest["inputs"] = inputs
    output = manifest_path.with_name(manifest["output"]["filename"])
    if file_sha256(output) != manifest["output"]["sha256"]:
        raise ValueError(f"{output} no longer matches its manifest digest")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_master(raw_dir, output, *, receipts=(),dedupe_radius=0.15, band_radius=0.2, bands=BANDS,
                 reference="F158", program=1060, log=print):
    """Deduplicate each band's L3 catalogs, merge the bands and write the master table and manifest."""
    import hashlib
    import json
    import platform
    from datetime import datetime, timezone
    from importlib import metadata

    output = Path(output)
    digests = receipt_digests(receipts)

    tables, per_band, inputs = {}, {}, []
    bins = [0, .02, .04, .06, .08, .1, .125, .15, .2, .25, .3, .4, .5, .75, 1.0]
    for band in bands:
        catalog = read_band(raw_dir, band, program)
        cross, same = pair_separations(catalog, 1.0)
        chosen, copies = deduplicate(catalog, dedupe_radius)
        tables[band] = band_table(catalog, chosen, copies)
        per_band[band] = {
            "input_catalogs": len(catalog.tile_names), "input_rows": len(catalog), "unique_sources": len(chosen),
            "sources_with_duplicates": int((copies > 1).sum()),
            "copies_histogram": np.bincount(copies).tolist(),
            "core_region_rows": int(in_core(catalog.columns["flagged_spatial_id"]).sum()),
            "cross_tile_pair_separations": _histogram(cross, bins),
            "same_tile_pair_separations": _histogram(same, bins),
        }
        for entry in catalog.inputs:
            inputs.append(input_digest({**entry, "band": band}, Path(raw_dir) / entry["filename"], digests))
        if log:
            log(f"{band}: {len(catalog)} rows -> {len(chosen)} unique")

    master = add_colours(merge_bands(tables, band_radius, reference), bands)
    for band in bands:
        present = master[f"detected_{band}"]
        per_band[band]["master_rows_detected"] = int(present.sum())
        per_band[band]["only_this_band"] = int((present & (master["n_bands"] == 1)).sum())
        if band != reference:
            per_band[band]["matched_to_master_sep"] = _histogram(master[f"{band}_sep"][present & (master["position_band"] != band)], bins)
    n = len(master["ra"])
    master["source_id"] = np.arange(1, n + 1, dtype=np.int64)
    order = ["source_id"] + [name for name in master if name != "source_id"]
    master = {name: master[name] for name in order}

    versions = {name: metadata.version(name) for name in ("numpy", "scipy", "pyarrow", "astropy")}
    manifest = {
        "schema_version": 1,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "program": program,
        "product": "L3 skycell source catalogs (romancal prompt products)",
        "parameters": {
            "dedupe_radius_arcsec": dedupe_radius, "band_match_radius_arcsec": band_radius,
            "reference_band": reference, "bands": list(bands),
            "dedupe_rule": "link detections from different tiles within dedupe radius (friends-of-friends); "
                           "keep the core-region detection (flagged_spatial_id bit 59 clear), then the one "
                           "farthest from its tile edge, then highest det_significance",
            "band_merge_rule": "mutual nearest neighbour to the master list within the band radius; "
                               "unmatched sources appended, positioned by their own band",
            "colours": "adjacent bands from 0.4 arcsec aperture AB magnitudes (aper04_flux); no PSF matching",
            "magnitudes": "AB from nJy fluxes, m = -2.5 log10(f) + 31.4; kron_abmag copied from input",
        },
        "software": {"python": platform.python_version(), **versions},
        "rows": n,
        "bands": per_band,
        "inputs": inputs,
    }
    path = output / "master_l3.parquet"
    write_parquet(master, path, metadata={k: manifest[k] for k in ("program", "parameters", "created")})
    with path.open("rb") as stream:
        manifest["output"] = {"filename": path.name, "bytes": path.stat().st_size,
                              "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                              "columns": list(master)}
    (output / "master_l3.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if log:
        log(f"master: {n} sources -> {path}")
    return master, manifest