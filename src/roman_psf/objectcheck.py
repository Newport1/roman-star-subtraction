"""Catalogue look-up around a single position: Gaia, CatWISE (with proper motion), unWISE, VHS,
Legacy Surveys DR10, SIMBAD and NED. Every response is cached with its URL, date and SHA-256."""

import csv
import io

import numpy as np

from .archival import Cache

TAP = {
    "gaia_dr3": ("https://datalab.noirlab.edu/tap/sync",
                 "SELECT source_id, ra, dec, phot_g_mean_mag, phot_rp_mean_mag, pmra, pmdec, parallax, parallax_error "
                 "FROM gaia_dr3.gaia_source WHERE 't' = Q3C_RADIAL_QUERY(ra, dec, {ra}, {dec}, {r_deg})"),
    "ls_dr10": ("https://datalab.noirlab.edu/tap/sync",
                "SELECT ls_id, ra, dec, type, mag_g, mag_r, mag_i, mag_z, flux_ivar_z, flux_z, pmra, pmdec, ref_cat "
                "FROM ls_dr10.tractor WHERE 't' = Q3C_RADIAL_QUERY(ra, dec, {ra}, {dec}, {r_deg})"),
    "catwise2020": ("https://irsa.ipac.caltech.edu/TAP/sync",
                    "SELECT source_name, ra, dec, w1mpro, w1sigmpro, w2mpro, w2sigmpro, pmra, pmdec, sigpmra, sigpmdec, "
                    "nb, ab_flags FROM catwise_2020 WHERE CONTAINS(POINT('ICRS', ra, dec), "
                    "CIRCLE('ICRS', {ra}, {dec}, {r_deg})) = 1"),
    "unwise": ("https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync",
               'SELECT * FROM "II/363/unwise" WHERE CONTAINS(POINT(\'ICRS\', RAJ2000, DEJ2000), '
               "CIRCLE('ICRS', {ra}, {dec}, {r_deg})) = 1"),
    "vhs_dr5": ("https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync",
                'SELECT * FROM "II/367/vhs_dr5" WHERE CONTAINS(POINT(\'ICRS\', RAJ2000, DEJ2000), '
                "CIRCLE('ICRS', {ra}, {dec}, {r_deg})) = 1"),
    "simbad": ("https://simbad.harvard.edu/simbad/sim-tap/sync",
               "SELECT main_id, ra, dec, otype FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), "
               "CIRCLE('ICRS', {ra}, {dec}, {r_deg})) = 1"),
    "ned": ("https://ned.ipac.caltech.edu/tap/sync",
            "SELECT prefname, ra, dec, pretype, z FROM NEDTAP.objdir WHERE CONTAINS(POINT('J2000', ra, dec), "
            "CIRCLE('J2000', {ra}, {dec}, {r_deg})) = 1"),
}


def _sep_arcsec(ra0, dec0, ra, dec):
    return float(np.hypot((ra - ra0) * np.cos(np.radians(dec0)), dec - dec0) * 3600)


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def lookup(cache_dir, key, ra, dec, *, radius_arcsec=5.0, services=tuple(TAP), log=print):
    """Rows within `radius_arcsec` from each service, with their separation; failures are recorded."""
    cache = Cache(cache_dir)
    out = {}
    for name in services:
        url, query = TAP[name]
        adql = query.format(ra=ra, dec=dec, r_deg=radius_arcsec / 3600)
        params = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
        if "tapvizier" in url or "simbad" in url or "ned" in url:
            params["FORMAT"] = "csv"
        try:
            path = cache.fetch(f"{key}/{name}_{radius_arcsec:g}arcsec.csv", url, params=params, timeout=300)
            text = path.read_text(encoding="utf-8", errors="replace")
            if text.lstrip().startswith("<"):
                raise ValueError(text[:300])
            rows = list(csv.DictReader(io.StringIO(text)))
        except Exception as error:  # a service down must not hide the others
            out[name] = {"status": f"failed: {type(error).__name__}: {str(error)[:200]}", "rows": []}
            if log:
                log(f"  {name}: {out[name]['status']}")
            continue
        for r in rows:
            rk = next((k for k in r if k.lower() in ("ra", "raj2000", "ra_icrs")), None)
            dk = next((k for k in r if k.lower() in ("dec", "dej2000", "de_icrs")), None)
            if rk and dk:
                r["sep_arcsec"] = round(_sep_arcsec(ra, dec, _float(r[rk]), _float(r[dk])), 2)
        rows.sort(key=lambda r: r.get("sep_arcsec", 99))
        out[name] = {"status": "ok", "rows": rows, "query": adql, "url": url}
        if log:
            log(f"  {name}: {len(rows)} within {radius_arcsec}″")
    return out


def vizier_lookup(cache_dir, key, ra, dec, *, radius_arcsec=5.0, catalogs=("II/367/vhs_dr5", "II/363/unwise"),
                  server="vizier.cfa.harvard.edu", log=print):
    """VizieR cone search through the ASU-TSV interface of a mirror (cached)."""
    cache = Cache(cache_dir)
    out = {}
    for cat in catalogs:
        params = {"-source": cat, "-c": f"{ra} {dec}", "-c.rs": radius_arcsec, "-out.all": "", "-out.add": "_r",
                  "-sort": "_r", "-out.max": 50}
        try:
            path = cache.fetch(f"{key}/vizier_{cat.replace('/', '_')}_{radius_arcsec:g}arcsec.tsv",
                               f"https://{server}/viz-bin/asu-tsv", params=params, timeout=300)
            lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
                     if line and not line.startswith("#")]
            rows = []
            if len(lines) > 3:  # header, units, dashes, rows
                head = [h.strip() for h in lines[0].split("\t")]
                rows = [dict(zip(head, (v.strip() for v in line.split("\t")))) for line in lines[3:]]
            for r in rows:
                r["sep_arcsec"] = _float(r.get("_r"))
            out[cat] = {"status": "ok", "rows": rows, "url": f"https://{server}/viz-bin/asu-tsv"}
        except Exception as error:
            out[cat] = {"status": f"failed: {type(error).__name__}: {str(error)[:200]}", "rows": []}
        if log:
            log(f"  VizieR {cat}: {out[cat]['status']} ({len(out[cat]['rows'])} rows)")
    return out


def ned_lookup(cache_dir, key, ra, dec, *, radius_arcsec=5.0, log=print):
    """NED near-position search (object list as pipe-separated text, cached)."""
    cache = Cache(cache_dir)
    params = {"search_type": "Near Position Search", "in_csys": "Equatorial", "in_equinox": "J2000",
              "lon": f"{ra}d", "lat": f"{dec}d", "radius": radius_arcsec / 60, "of": "ascii_bar", "img_stamp": "NO"}
    try:
        path = cache.fetch(f"{key}/ned_{radius_arcsec:g}arcsec.txt", "https://ned.ipac.caltech.edu/cgi-bin/objsearch",
                           params=params, timeout=300)
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = [line for line in text.splitlines() if "|" in line]
        rows = []
        if lines:
            head = [h.strip() for h in lines[0].split("|")]
            rows = [dict(zip(head, (v.strip() for v in line.split("|")))) for line in lines[1:]]
        result = {"status": "ok", "rows": rows,
                  "note": "no objects" if not rows and "No object found" in text else None}
    except Exception as error:
        result = {"status": f"failed: {type(error).__name__}: {str(error)[:200]}", "rows": []}
    if log:
        log(f"  NED: {result['status']} ({len(result['rows'])} rows)")
    return result