"""Bounded external-catalog queries for the Roman field, cached on disk, and positional matching.

Every query result is cached under the cache directory as Parquet plus a JSON
sidecar recording the service, the exact query, the UTC date and the row
count. Later runs reuse the cache unless asked to refresh. Queries are
limited to the field box and retried with exponential backoff.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .catalogs import chord, separation_arcsec, unit_vectors, write_parquet

# Fornax A field covered by program 1060 (from the MAST footprints of all four filters).
FIELD = {"ra_min": 50.12, "ra_max": 51.28, "dec_min": -37.83, "dec_max": -36.73}
ROMAN_EPOCH_JYEAR = 2026.8616  # 2026-11-10, Julian year
GAIA_EPOCH_JYEAR = 2016.0


def _box_adql(ra="ra", dec="dec", field=FIELD):
    return (f"{ra} BETWEEN {field['ra_min']} AND {field['ra_max']} "
            f"AND {dec} BETWEEN {field['dec_min']} AND {field['dec_max']}")


def _retry(call, *, attempts=3, backoff=10.0, log=print):
    for attempt in range(attempts):
        try:
            return call()
        except Exception as error:  # noqa: BLE001 - network services fail in many ways
            if attempt == attempts - 1:
                raise
            if log:
                log(f"  retry {attempt + 1} after {type(error).__name__}: {str(error)[:200]}")
            time.sleep(backoff * 2 ** attempt)


def _table_columns(table):
    """Astropy table to a dict of plain numpy arrays (masked values become NaN / empty)."""
    out = {}
    for name in table.colnames:
        column = table[name]
        values = np.ma.asarray(column)
        if values.dtype.kind in "fiu":
            data = values.astype(float).filled(np.nan) if np.ma.is_masked(values) or values.dtype.kind == "f" \
                else np.asarray(values)
        elif values.dtype.kind == "b":
            data = np.asarray(values.filled(False))
        else:
            data = np.array([str(v) if v is not np.ma.masked else "" for v in values], dtype=object)
        out[str(name)] = data
    return out


def cached_query(cache_dir, name, service, query, run, *, refresh=False, log=print, attempts=3):
    """Run `run()` (returning an astropy Table) once and cache its result and provenance."""
    import pyarrow.parquet as pq

    cache_dir = Path(cache_dir)
    data_path, info_path = cache_dir / f"{name}.parquet", cache_dir / f"{name}.json"
    if data_path.exists() and info_path.exists() and not refresh:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        actual = _sha256(data_path)
        if info.get("sha256") not in (None, actual):
            raise ValueError(f"{data_path} no longer matches the digest recorded when it was cached")
        if info.get("sha256") is None:
            # Caches written before digests were recorded: record the digest now (first use), so later
            # changes to the cached table are detected.
            info = {**info, "filename": data_path.name, "sha256": actual,
                    "sha256_recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        table = pq.read_table(data_path)
        return {c: table[c].to_numpy(zero_copy_only=False) for c in table.column_names}, \
            {**info, "filename": data_path.name, "sha256": actual}
    if log:
        log(f"querying {service}: {name}")
    started = datetime.now(timezone.utc)
    columns = _table_columns(_retry(run, attempts=attempts, log=log))
    rows = len(next(iter(columns.values()))) if columns else 0
    info = {"service": service, "query": query, "date_utc": started.isoformat(timespec="seconds"),
            "seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 1), "rows": rows}
    write_parquet(columns, data_path)
    info = {**info, "filename": data_path.name, "sha256": _sha256(data_path)}
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return columns, info


def _sha256(path):
    import hashlib

    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# ---------------------------------------------------------------- services

def query_gaia(cache_dir, *, refresh=False, log=print):
    from astroquery.gaia import Gaia

    query = ("SELECT source_id, ra, dec, ra_error, dec_error, pmra, pmdec, pmra_error, pmdec_error, parallax, "
             "parallax_error, ref_epoch, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp, ruwe, "
             "astrometric_excess_noise, phot_variable_flag, classprob_dsc_combmod_star, "
             "classprob_dsc_combmod_galaxy, classprob_dsc_combmod_quasar "
             f"FROM gaiadr3.gaia_source WHERE {_box_adql()}")
    Gaia.ROW_LIMIT = -1
    try:
        return cached_query(cache_dir, "gaia_dr3", "ESA Gaia archive TAP (gaiadr3.gaia_source)", query,
                            lambda: Gaia.launch_job_async(query).get_results(), refresh=refresh, log=log)
    except Exception as error:  # noqa: BLE001 - the ESA archive has maintenance windows
        if log:
            log(f"  ESA Gaia archive unavailable ({type(error).__name__}); using the NOIRLab Data Lab mirror")
    import pyvo

    mirror = query.replace("gaiadr3.gaia_source", "gaia_dr3.gaia_source")
    return cached_query(cache_dir, "gaia_dr3", "NOIRLab Data Lab TAP mirror (gaia_dr3.gaia_source)", mirror,
                        lambda: pyvo.dal.TAPService("https://datalab.noirlab.edu/tap")
                        .run_async(mirror, maxrec=1_000_000).to_table(), refresh=refresh, log=log)


# Very bright stars around the field: their spikes reach 7,000 mosaic px (6.4 arcmin) into it.
GAIA_MARGIN = {"ra_min": 49.90, "ra_max": 51.50, "dec_min": -38.00, "dec_max": -36.55, "g_max": 9.5}


def query_gaia_margin(cache_dir, *, box=GAIA_MARGIN, refresh=False, log=print):
    """Gaia DR3 stars brighter than `g_max` in a box wider than the field, as gaia_bright_margin.parquet."""
    import pyvo

    def ask(service, url, table):
        query = (f"SELECT source_id, ra, dec, pmra, pmdec, ref_epoch, phot_g_mean_mag, bp_rp FROM {table} "
                 f"WHERE ra BETWEEN {box['ra_min']} AND {box['ra_max']} AND dec BETWEEN {box['dec_min']} AND {box['dec_max']} "
                 f"AND phot_g_mean_mag < {box['g_max']}")
        return cached_query(cache_dir, "gaia_bright_margin", f"{service} ({table})", query,
                            lambda: pyvo.dal.TAPService(url).run_sync(query).to_table(), refresh=refresh, log=log)

    try:
        return ask("ESA Gaia archive TAP", "https://gea.esac.esa.int/tap-server/tap", "gaiadr3.gaia_source")
    except Exception as error:  # noqa: BLE001 - the ESA archive has maintenance windows
        if log:
            log(f"  ESA Gaia archive unavailable ({type(error).__name__}); using the NOIRLab Data Lab mirror")
        return ask("NOIRLab Data Lab TAP mirror", "https://datalab.noirlab.edu/tap", "gaia_dr3.gaia_source")


def query_simbad(cache_dir, *, refresh=False, log=print):
    from astroquery.simbad import Simbad

    query = ("SELECT b.main_id, b.ra, b.dec, b.otype, b.rvz_redshift, b.rvz_type, b.sp_type, b.morph_type, "
             "b.galdim_majaxis, b.nbref FROM basic AS b "
             f"WHERE {_box_adql('b.ra', 'b.dec')}")
    import pyvo

    last = None
    for url in SIMBAD_TAP:
        try:
            return cached_query(cache_dir, "simbad", f"SIMBAD TAP {url} (basic)", query,
                                lambda url=url: pyvo.dal.TAPService(url).run_async(query, maxrec=200000).to_table(),
                                refresh=refresh, log=log)
        except Exception as error:  # noqa: BLE001 - try the mirror
            last = error
            if log:
                log(f"  SIMBAD {url} unavailable: {type(error).__name__}")
    raise last


def _cone_grid(field=FIELD, radius_deg=0.2):
    """Cone centres covering the box with overlapping circles of `radius_deg`."""
    step = radius_deg * np.sqrt(2) * 0.95
    dec_c = 0.5 * (field["dec_min"] + field["dec_max"])
    decs = np.arange(field["dec_min"], field["dec_max"] + step, step)
    ras = np.arange(field["ra_min"], field["ra_max"] + step / np.cos(np.radians(dec_c)),
                    step / np.cos(np.radians(dec_c)))
    return [(float(r), float(d)) for d in decs for r in ras]


def query_ned(cache_dir, *, refresh=False, log=print, radius_deg=0.2, pause=2.0):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import unique, vstack
    from astroquery.ipac.ned import Ned

    centres = _cone_grid(radius_deg=radius_deg)
    query = f"astroquery Ned.query_region cones r={radius_deg} deg at {centres}, then clipped to {FIELD}"

    def run():
        parts = []
        for ra, dec in centres:
            table = _retry(lambda: Ned.query_region(SkyCoord(ra * u.deg, dec * u.deg), radius=radius_deg * u.deg),
                           log=log)
            keep = [c for c in ("Object Name", "RA", "Dec", "Type", "Phys Type", "Redshift (z)", "cz", "z flag")
                    if c in table.colnames]
            parts.append(table[keep])
            time.sleep(pause)
        table = unique(vstack(parts, metadata_conflicts="silent"), keys="Object Name")
        inside = ((table["RA"] >= FIELD["ra_min"]) & (table["RA"] <= FIELD["ra_max"])
                  & (table["Dec"] >= FIELD["dec_min"]) & (table["Dec"] <= FIELD["dec_max"]))
        table = table[inside]
        names = {"Object Name": "object_name", "RA": "ra", "Dec": "dec", "Type": "type", "Phys Type": "phys_type",
                 "Redshift (z)": "redshift", "cz": "cz", "z flag": "z_flag"}
        table.rename_columns(table.colnames, [names[c] for c in table.colnames])
        return table

    # Each cone is retried on its own; the whole sweep is not repeated.
    return cached_query(cache_dir, "ned", "NASA/IPAC NED (astroquery cone searches)", query, run,
                        refresh=refresh, log=log, attempts=1)


def _legacy_strip(service, query):
    """One strip, asynchronously; the synchronous endpoint when the async job pool is failing."""
    try:
        return service.run_async(query, maxrec=2_000_000).to_table()
    except Exception:  # noqa: BLE001 - Data Lab's async pool has outages while sync still answers
        return service.run_sync(query, maxrec=2_000_000).to_table()


def query_legacy(cache_dir, *, refresh=False, log=print, strips=6):
    """DESI Legacy Surveys DR10 Tractor catalogue via the NOIRLab Astro Data Lab TAP service."""
    import pyvo
    from astropy.table import vstack

    url = "https://datalab.noirlab.edu/tap"
    edges = np.linspace(FIELD["dec_min"], FIELD["dec_max"], strips + 1)
    template = ("SELECT ls_id, ra, dec, type, brick_primary, maskbits, fitbits, nobs_g, nobs_r, nobs_i, nobs_z, "
                "mag_g, mag_r, mag_i, mag_z, mag_w1, mag_w2, snr_g, snr_r, snr_i, snr_z, "
                "flux_g, flux_r, flux_i, flux_z, flux_ivar_g, flux_ivar_r, flux_ivar_i, flux_ivar_z, "
                "shape_r, sersic, pmra, pmdec, ref_cat, ref_id, gaia_phot_g_mean_mag, "
                "psfdepth_g, psfdepth_r, psfdepth_i, psfdepth_z, galdepth_r, galdepth_z "
                "FROM ls_dr10.tractor WHERE brick_primary = 1 AND ra BETWEEN {ra0} AND {ra1} "
                "AND dec BETWEEN {d0} AND {d1}")
    queries = [template.format(ra0=FIELD["ra_min"], ra1=FIELD["ra_max"], d0=d0, d1=d1)
               for d0, d1 in zip(edges[:-1], edges[1:])]

    def run():
        service = pyvo.dal.TAPService(url)
        parts = []
        for q in queries:
            if log:
                log(f"  legacy strip: {q[-60:]}")
            parts.append(_retry(lambda: _legacy_strip(service, q), log=log))
        table = vstack(parts, metadata_conflicts="silent")
        # Strip boundaries are inclusive on both sides; drop exact repeats.
        _, first = np.unique(np.asarray(table["ls_id"]), return_index=True)
        return table[np.sort(first)]

    return cached_query(cache_dir, "legacy_dr10", f"NOIRLab Data Lab TAP {url} (ls_dr10.tractor)",
                        " UNION ".join(queries), run, refresh=refresh, log=log)


VIZIER_CATALOGS = {
    # Fornax Deep Survey dwarf galaxies (Venhola et al. 2018, A&A 620, A165).
    "fds_dwarfs": "J/A+A/620/A165",
    # Fornax Deep Survey low-surface-brightness galaxies (Venhola et al. 2022, A&A 662, A43).
    "fds_lsb": "J/A+A/662/A43",
    # Fornax Deep Survey low-surface-brightness galaxies (Venhola et al. 2017, A&A 608, A142).
    "fds_lsb_2017": "J/A+A/608/A142",
    # NGC 1316 globular cluster candidates (Richtler et al. 2012, A&A 543, A131).
    "ngc1316_gc": "J/A+A/543/A131",
    # NGC 1316 globular cluster radial velocities (Richtler et al. 2014, A&A 569, A41).
    "ngc1316_gc_rv": "J/A+A/569/A41",
    # NGC 1316 (Fornax A) g'r'i' photometry (Sesto et al. 2016, MNRAS 461, 4260).
    "ngc1316_sesto": "J/MNRAS/461/4260",
}
VIZIER_COLUMNS = {
    "fds_dwarfs": ("Target", "rmag", "Reff", "Morph"),
    "fds_lsb": ("Target", "rmag", "Reff"),
    "fds_lsb_2017": ("Target",),
    "ngc1316_gc": ("Seq", "Rmag", "C-R"),
    "ngc1316_gc_rv": ("gcID", "Rmag", "C-R", "RV", "T"),
    "ngc1316_sesto": ("ID", "g'0mag", "(g'-r')0"),
}
# CDS Strasbourg mirrors at CfA, used when the primary servers are unreachable.
VIZIER_SERVERS = ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu")
SIMBAD_TAP = ("https://simbad.cds.unistra.fr/simbad/sim-tap", "https://simbad.harvard.edu/simbad/sim-tap")


def query_vizier(cache_dir, *, refresh=False, log=print, catalogs=VIZIER_CATALOGS):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.vizier import Vizier

    centre = SkyCoord(0.5 * (FIELD["ra_min"] + FIELD["ra_max"]) * u.deg,
                      0.5 * (FIELD["dec_min"] + FIELD["dec_max"]) * u.deg)
    width = (FIELD["ra_max"] - FIELD["ra_min"]) * np.cos(np.radians(-37.28)) * u.deg
    height = (FIELD["dec_max"] - FIELD["dec_min"]) * u.deg
    import requests

    server = next((s for s in VIZIER_SERVERS if _reachable(f"https://{s}/viz-bin/VizieR")), VIZIER_SERVERS[-1])
    if log:
        log(f"  VizieR server: {server}")
    results = {}
    for name, ident in catalogs.items():
        viz = Vizier(columns=["**", "+_r"], row_limit=-1)
        viz.VIZIER_SERVER = server
        query = f"{server}: Vizier.query_region({ident}, centre={centre.to_string('decimal')}, width={width}, height={height})"

        def run(viz=viz, ident=ident):
            from astropy.table import Table
            tables = viz.query_region(centre, width=width, height=height, catalog=ident)
            if len(tables) == 0:
                return Table({"ra": np.array([]), "dec": np.array([])})
            table = tables[0]
            ra_col = next(c for c in table.colnames if c in ("RAJ2000", "RA_ICRS", "_RAJ2000", "RAdeg", "RA"))
            dec_col = next(c for c in table.colnames if c in ("DEJ2000", "DE_ICRS", "_DEJ2000", "DEdeg", "DEC"))
            coords = SkyCoord(table[ra_col], table[dec_col], unit=(u.hourangle, u.deg)) \
                if table[ra_col].dtype.kind in "US" else SkyCoord(table[ra_col], table[dec_col], unit=u.deg)
            table["ra"], table["dec"] = coords.ra.deg, coords.dec.deg
            table.meta = {}
            return table

        try:
            results[name] = cached_query(cache_dir, f"vizier_{name}", f"VizieR {ident}", query, run,
                                         refresh=refresh, log=log)
        except Exception as error:  # noqa: BLE001 - record and continue with the other catalogs
            if log:
                log(f"  VizieR {ident} skipped: {type(error).__name__}: {error}")
            results[name] = None
    return results


def _reachable(url):
    import requests

    try:
        return requests.get(url, timeout=20).status_code == 200
    except requests.RequestException:
        return False


# ---------------------------------------------------------------- matching

def propagate_gaia(gaia, epoch=ROMAN_EPOCH_JYEAR):
    """Gaia positions moved to `epoch` with proper motion (no parallax term); NaN pm keeps the 2016 position."""
    dt = epoch - np.asarray(gaia["ref_epoch"], dtype=float)
    pmra = np.nan_to_num(np.asarray(gaia["pmra"], dtype=float))
    pmdec = np.nan_to_num(np.asarray(gaia["pmdec"], dtype=float))
    dec = np.asarray(gaia["dec"], dtype=float) + pmdec * dt / 3.6e6
    ra = np.asarray(gaia["ra"], dtype=float) + pmra * dt / 3.6e6 / np.cos(np.radians(dec))
    return ra, dec


def nearest(master_ra, master_dec, ext_ra, ext_dec, radius_arcsec):
    """For each external source, its nearest master source within the radius (index or -1, separation)."""
    from scipy.spatial import cKDTree

    master = unit_vectors(master_ra, master_dec)
    ext = unit_vectors(ext_ra, ext_dec)
    distance, index = cKDTree(master).query(ext, distance_upper_bound=chord(radius_arcsec))
    found = np.isfinite(distance)
    sep = np.full(len(ext), np.nan)
    sep[found] = separation_arcsec(ext[found], master[index[found]])
    return np.where(found, index, -1), sep


def offsets_arcsec(ra1, dec1, ra2, dec2):
    """(ra2 - ra1) cos(dec), dec2 - dec1 in arcsec."""
    dra = (np.asarray(ra2) - np.asarray(ra1)) * np.cos(np.radians(dec1)) * 3600
    ddec = (np.asarray(dec2) - np.asarray(dec1)) * 3600
    return dra, ddec


def robust_sigma(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(1.4826 * np.median(np.abs(values - np.median(values)))) if len(values) else float("nan")


def attach(master, prefix, ext, ext_ra, ext_dec, radius_arcsec, columns):
    """One-to-one counterparts: each external source goes to its nearest master source within the radius.

    When several external sources pick the same master source, the closest one
    is kept. Unpicked master sources get NaN / empty values.
    """
    from scipy.spatial import cKDTree

    m_points = unit_vectors(master["ra"], master["dec"])
    e_points = unit_vectors(ext_ra, ext_dec)
    n = len(m_points)
    distance, index = cKDTree(m_points).query(e_points, distance_upper_bound=chord(radius_arcsec))
    ok = np.flatnonzero(np.isfinite(distance))
    order = ok[np.argsort(distance[ok], kind="stable")[::-1]]  # farthest first, so the closest write last
    chosen = np.full(n, -1)
    chosen[index[order]] = order
    found = chosen >= 0
    sep = np.full(n, np.nan, dtype=np.float32)
    sep[found] = separation_arcsec(m_points[found], e_points[chosen[found]])
    master[f"{prefix}_sep"] = sep
    for name in columns:
        values = np.asarray(ext[name])
        if values.dtype.kind in "fiu":
            column = np.full(n, np.nan if values.dtype.kind == "f" else -1, dtype=values.dtype)
        elif values.dtype.kind == "b":
            column = np.zeros(n, dtype=bool)
        else:
            column = np.full(n, "", dtype=object)
        column[found] = values[chosen[found]]
        master[f"{prefix}_{name}"] = column
    return found

GAIA_FALLBACK_RADIUS_ARCSEC = 0.5


def astrometric_calibration(dra, ddec, sep, *, fallback=GAIA_FALLBACK_RADIUS_ARCSEC):
    """Roman-minus-Gaia offset statistics and the Gaia match radius derived from them.

    With no calibration pairs (a partial field, for example) the offset is unknown; the fixed
    fallback radius is used and the report says so.
    """
    selection = ("Roman F158 point-like, psf_flags == 0; Gaia ruwe < 1.4, 17 < G < 20; "
                 "Gaia moved to the Roman epoch with proper motion")
    dra, ddec, sep = (np.asarray(v, dtype=float) for v in (dra, ddec, sep))
    if len(sep) == 0:
        return {"pairs": 0, "calibrated": False, "match_radius_arcsec": float(fallback), "selection": selection,
                "note": "no calibration pairs; fixed fallback match radius used"}
    sigma = max(robust_sigma(dra), robust_sigma(ddec))
    radius = float(np.clip(5 * sigma + np.hypot(np.median(dra), np.median(ddec)), 0.2, 1.0))
    return {
        "pairs": int(len(sep)), "calibrated": True, "median_dra_arcsec": float(np.median(dra)),
        "median_ddec_arcsec": float(np.median(ddec)), "sigma_dra_arcsec": robust_sigma(dra),
        "sigma_ddec_arcsec": robust_sigma(ddec), "match_radius_arcsec": radius, "selection": selection,
        "separation_percentiles_arcsec": dict(zip(["50", "90", "99"], np.percentile(sep, [50, 90, 99]).tolist())),
    }


def software_versions():
    import platform
    from importlib import metadata

    versions = {"python": platform.python_version()}
    for name in ("roman-star-subtraction", "numpy", "scipy", "pyarrow", "astropy", "astroquery", "pyvo"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def crossmatch_field(catalog_dir, cache_dir, *, surveys=None, refresh=False, log=print):
    """Query the external catalogs and write the master table with match columns and a manifest."""
    import hashlib

    import pyarrow.parquet as pq

    catalog_dir, cache_dir = Path(catalog_dir), Path(cache_dir)
    surveys = set(surveys or ["gaia", "simbad", "ned", "legacy", "vizier"])
    master_path = catalog_dir / "master_l3.parquet"
    table = pq.read_table(master_path)
    master = {name: table[name].to_numpy(zero_copy_only=False) for name in table.column_names}
    # Each external table's digest is recorded with its entry under "catalogs".
    report = {"schema_version": 1, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "field": FIELD, "roman_epoch_jyear": ROMAN_EPOCH_JYEAR, "software": software_versions(),
              "input": {"filename": master_path.name, "bytes": master_path.stat().st_size,
                        "sha256": _sha256(master_path)},
              "catalogs": {}}

    point_like = (master["detected_F158"] & ~master["F158_is_extended"].astype(bool)
                  & (master["F158_psf_flags"] == 0) & (master["F158_n_copies"] >= 1))

    if "gaia" in surveys:
        gaia, info = query_gaia(cache_dir, refresh=refresh, log=log)
        g_ra, g_dec = propagate_gaia(gaia)
        # Astrometric offset from unflagged point-like Roman sources and good Gaia stars, 17 < G < 20.
        g_good = (np.asarray(gaia["ruwe"], dtype=float) < 1.4) & (np.asarray(gaia["phot_g_mean_mag"]) > 17) \
            & (np.asarray(gaia["phot_g_mean_mag"]) < 20)
        sub = np.flatnonzero(point_like)
        idx, sep = nearest(master["ra"][sub], master["dec"][sub], g_ra[g_good], g_dec[g_good], 1.0)
        ok = idx >= 0
        dra, ddec = offsets_arcsec(g_ra[g_good][ok], g_dec[g_good][ok],
                                   master["ra"][sub][idx[ok]], master["dec"][sub][idx[ok]])
        report["astrometry_vs_gaia"] = astrometric_calibration(dra, ddec, sep[ok])
        radius = report["astrometry_vs_gaia"]["match_radius_arcsec"]
        gaia["ra_roman_epoch"], gaia["dec_roman_epoch"] = g_ra, g_dec
        found = attach(master, "gaia", gaia, g_ra, g_dec, radius,
                       ["source_id", "phot_g_mean_mag", "bp_rp", "pmra", "pmdec", "pmra_error", "pmdec_error",
                        "parallax", "parallax_error", "ruwe", "classprob_dsc_combmod_star",
                        "classprob_dsc_combmod_galaxy", "classprob_dsc_combmod_quasar", "phot_variable_flag"])
        report["catalogs"]["gaia_dr3"] = {**info, "match_radius_arcsec": radius, "matched_master_rows": int(found.sum())}
        if log:
            log(f"gaia: {info['rows']} rows, offset {report['astrometry_vs_gaia']}")

    if "legacy" in surveys:
        legacy, info = query_legacy(cache_dir, refresh=refresh, log=log)
        radius = 0.5
        found = attach(master, "ls", legacy, legacy["ra"], legacy["dec"], radius,
                       ["ls_id", "type", "mag_g", "mag_r", "mag_i", "mag_z", "mag_w1", "mag_w2", "snr_r", "snr_z",
                        "maskbits", "shape_r", "nobs_g", "nobs_r", "nobs_z"])
        report["catalogs"]["legacy_dr10"] = {**info, "match_radius_arcsec": radius, "matched_master_rows": int(found.sum())}

    for name, query, radius, cols in (
        ("simbad", query_simbad, 1.0, ["main_id", "otype", "rvz_redshift", "morph_type", "galdim_majaxis", "nbref"]),
        ("ned", query_ned, 1.5, ["object_name", "type", "phys_type", "redshift", "cz", "z_flag"]),
    ):
        if name not in surveys:
            continue
        try:
            ext, info = query(cache_dir, refresh=refresh, log=log)
        except Exception as error:  # noqa: BLE001 - record an outage and continue
            report["catalogs"][name] = {"unavailable": f"{type(error).__name__}: {str(error)[:300]}",
                                        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            if log:
                log(f"{name} unavailable: {type(error).__name__}")
            continue
        ra_key = "ra" if "ra" in ext else "RA"
        found = attach(master, name, ext, ext[ra_key], ext["dec" if "dec" in ext else "DEC"], radius,
                       [c for c in cols if c in ext])
        report["catalogs"][name] = {**info, "match_radius_arcsec": radius, "matched_master_rows": int(found.sum())}

    if "vizier" in surveys:
        for name, result in query_vizier(cache_dir, refresh=refresh, log=log).items():
            if result is None or result[1]["rows"] == 0:
                report["catalogs"][f"vizier_{name}"] = {"skipped": True} if result is None else {**result[1]}
                continue
            ext, info = result
            id_cols = [c for c in VIZIER_COLUMNS.get(name, ()) if c in ext]
            found = attach(master, f"vz_{name}", ext, ext["ra"], ext["dec"], 1.5, id_cols)
            report["catalogs"][f"vizier_{name}"] = {**info, "match_radius_arcsec": 1.5,
                                                    "matched_master_rows": int(found.sum()), "columns": id_cols}

    out = catalog_dir / "master_l3_xmatch.parquet"
    write_parquet(master, out)
    with out.open("rb") as stream:
        report["output"] = {"filename": out.name, "bytes": out.stat().st_size,
                            "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    (catalog_dir / "master_l3_xmatch.json").write_text(json.dumps(report, indent=2, default=str) + "\n",
                                                        encoding="utf-8")
    if log:
        log(json.dumps(report["catalogs"], indent=1, default=str))
    return master, report
