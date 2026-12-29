"""Transient Name Server (TNS) cross-match of the Fornax A leads, using only the public search pages.

The TNS API needs a registered bot key; this module does not use it. The public search returns CSV
without credentials, so responses are cached (URL, parameters, date, SHA-256) and requests are
spaced out; HTTP 429 (rate limit) is waited out and retried.

Reporting group 227 is "RAPID" (Roman Alerts Promptly from Image Differencing), group 228 is
"Roman", and discovery instrument 312 is "Roman - WFI" (ids read from the TNS search form).
"""

from __future__ import annotations

import csv
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .archival import Cache

SEARCH_URL = "https://www.wis-tns.org/search"
RAPID_GROUP_ID = 227
ROMAN_GROUP_ID = 228
ROMAN_WFI_INSTRUMENT_ID = 312
FIELD_CENTRE = (50.70, -37.28)
FIELD_RADIUS_ARCMIN = 45.0  # circle around the field box; rows are then cut to the box
MATCH_ARCSEC = 2.0
REPORT_ARCSEC = 5.0
PAGE = 500


def _search(cache, name, params, *, pause=8.0, attempts=5):
    """Cached TNS public search (CSV) with rate-limit back-off; returns the rows."""
    params = {"format": "csv", "num_page": PAGE, **params}
    for attempt in range(attempts):
        try:
            path = cache.fetch(name, SEARCH_URL, params=params, attempts=1, timeout=180)
            break
        except Exception as error:  # noqa: BLE001
            if "429" in str(error) and attempt < attempts - 1:
                time.sleep(60 * (attempt + 1))
                continue
            raise
    time.sleep(pause)
    text = path.read_text(encoding="utf-8-sig")
    if not text.lstrip().startswith('"ID"'):
        path.unlink(missing_ok=True)  # do not keep an error page in the cache
        path.with_name(path.name + ".json").unlink(missing_ok=True)
        raise ValueError(f"TNS returned something other than CSV for {name}: {text[:120]!r}")
    return list(csv.DictReader(io.StringIO(text)))


def _paged(cache, stem, params, max_pages=40):
    rows = []
    for page in range(max_pages):
        chunk = _search(cache, f"{stem}_p{page}.csv", {**params, "page": page})
        rows += chunk
        if len(chunk) < PAGE:
            break
    return rows


def sexagesimal_to_deg(ra_text, dec_text):
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    c = SkyCoord(ra_text, dec_text, unit=(u.hourangle, u.deg))
    return float(c.ra.deg), float(c.dec.deg)


def _with_degrees(rows):
    for r in rows:
        r["ra_deg"], r["dec_deg"] = sexagesimal_to_deg(r["RA"], r["DEC"])
    return rows


def in_box(rows, field):
    return [r for r in rows if field["ra_min"] <= r["ra_deg"] <= field["ra_max"]
            and field["dec_min"] <= r["dec_deg"] <= field["dec_max"]]


def query_tns(cache_dir, field):
    """All TNS objects in the field (any reporter) and every object reported by RAPID / Roman / Roman-WFI."""
    cache = Cache(cache_dir, pause=0)
    out = {"queried_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "failures": []}
    # Without an explicit date range some filtered searches return nothing (seen for the instrument
    # filter), so every query is run with an all-time range as well, and the results are merged.
    dates = {"date_start[date]": "1900-01-01", "date_end[date]": datetime.now(timezone.utc).strftime("%Y-%m-%d")}
    cone_params = {"ra": FIELD_CENTRE[0], "decl": FIELD_CENTRE[1], "radius": FIELD_RADIUS_ARCMIN,
                   "coords_unit": "arcmin"}
    # A 1900 start with the instrument filter returned no rows, so the Roman queries start in 2025
    # (before any Roman data exist).
    roman_dates = {**dates, "date_start[date]": "2025-01-01"}
    queries = (("field", [("field_cone", cone_params), ("field_cone_dated", {**cone_params, **dates})]),
               ("rapid", [("rapid", {"reporting_groupid[]": RAPID_GROUP_ID}),
                          ("rapid_dated", {"reporting_groupid[]": RAPID_GROUP_ID, **dates}),
                          ("rapid_internal_name", {"internal_name": "RAPID"}),
                          ("rapid_2025on", {"reporting_groupid[]": RAPID_GROUP_ID, **roman_dates})]),
               ("roman_group", [("roman_group_2025on", {"reporting_groupid[]": ROMAN_GROUP_ID, **roman_dates})]),
               ("roman_wfi", [("roman_wfi_2025on", {"discovery_instrument[]": ROMAN_WFI_INSTRUMENT_ID, **roman_dates})]))
    for key, variants in queries:
        merged = {}
        for stem, params in variants:
            try:
                for r in _paged(cache, stem, params):
                    merged.setdefault(r["Name"], r)
            except Exception as error:  # noqa: BLE001
                out["failures"].append({"query": stem, "error": str(error)[:300]})
        out[key] = _with_degrees(list(merged.values()))
    out["field_cone_rows"] = len(out["field"])
    out["field"] = in_box(out["field"], field)
    out["cache_files"] = sorted(str(p.relative_to(cache.root)).replace("\\", "/") for p in cache.root.glob("*.json"))
    return out


def match(points_ra, points_dec, tns_rows, radius_arcsec=REPORT_ARCSEC):
    """For each point: (index into tns_rows or -1, separation in arcsec) of the nearest TNS object within radius."""
    from .catalogs import separation_arcsec, unit_vectors

    index = np.full(len(points_ra), -1)
    sep = np.full(len(points_ra), np.nan)
    if not tns_rows or not len(points_ra):
        return index, sep
    ref = unit_vectors([r["ra_deg"] for r in tns_rows], [r["dec_deg"] for r in tns_rows])
    pts = unit_vectors(points_ra, points_dec)
    for k, p in enumerate(pts):
        s = separation_arcsec(ref, p)
        j = int(np.argmin(s))
        if s[j] <= radius_arcsec:
            index[k], sep[k] = j, float(s[j])
    return index, sep


TNS_COLUMNS = ["tns_name", "tns_sep_arcsec", "tns_reporter", "tns_discovery_date", "tns_discovery_mag",
               "tns_within_2arcsec"]


def annotate_lead_csvs(lead_dir, tns_rows):
    """Add/refresh TNS columns in every lead CSV (match radius 5 arcsec, `tns_within_2arcsec` flags the 2 arcsec ones)."""
    summary = {}
    for path in sorted(Path(lead_dir).glob("leads_*.csv")) + [Path(lead_dir) / "top_leads.csv"]:
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = [f for f in reader.fieldnames if f not in TNS_COLUMNS]
            rows = list(reader)
        ra = np.array([float(r["ra"]) for r in rows]) if rows else np.array([])
        dec = np.array([float(r["dec"]) for r in rows]) if rows else np.array([])
        index, sep = match(ra, dec, tns_rows)
        hits = []
        for r, j, s in zip(rows, index, sep):
            for c in TNS_COLUMNS:
                r.pop(c, None)
            if j >= 0:
                t = tns_rows[j]
                r.update({"tns_name": t["Name"], "tns_sep_arcsec": f"{s:.2f}", "tns_reporter": t["Reporting Group/s"]
                          or t.get("Sender", ""), "tns_discovery_date": t["Discovery Date (UT)"],
                          "tns_discovery_mag": f"{t['Discovery Mag/Flux']} {t['Discovery Filter']}".strip(),
                          "tns_within_2arcsec": s <= MATCH_ARCSEC})
                hits.append({"lead": r.get("source_id") or r.get("panel") or r.get("id"), **{c: r[c] for c in TNS_COLUMNS}})
            else:
                r.update({c: "" for c in TNS_COLUMNS})
                r["tns_within_2arcsec"] = False
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields + TNS_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        summary[path.name] = {"leads": len(rows), "tns_within_5arcsec": len(hits),
                              "tns_within_2arcsec": sum(h["tns_within_2arcsec"] for h in hits), "matches": hits}
    return summary


def why_missed(m, rows, near_star, in_ngc1316, lead_ids):
    """For TNS objects (e.g. RAPID) in the field: the nearest master source and why it is not a lead."""
    from .catalogs import separation_arcsec, unit_vectors
    from .firstlook import _f, good_band

    if not rows:
        return []
    from scipy.spatial import cKDTree

    tree = cKDTree(unit_vectors(m["ra"], m["dec"]))
    out = []
    for r in rows:
        p = unit_vectors([r["ra_deg"]], [r["dec_deg"]])[0]
        dist, i = tree.query(p)
        sep = float(separation_arcsec(unit_vectors([m["ra"][i]], [m["dec"][i]])[0], p))
        reasons = []
        sid = int(m["source_id"][i])
        if sep > 1.0:
            reasons.append(f"no Roman catalogue source within 1″ (nearest {sep:.1f}″): not in the 2026-11-10 coadd "
                           "catalogue at this position (faded, blended into a host, or outside coverage)")
        else:
            if sid in lead_ids:
                reasons.append("is one of our leads")
            if near_star[i]:
                reasons.append("inside a bright-star mask")
            if in_ngc1316[i]:
                reasons.append("inside the NGC 1316 body mask")
            if m["F158_is_extended"][i] or m["F062_is_extended"][i]:
                reasons.append("Roman source is extended (a host galaxy or blend): the unmatched/single-band lists "
                               "take compact sources only")
            if not good_band(m, "F062")[i] and not good_band(m, "F158")[i]:
                reasons.append("flagged or near a tile edge in F062 and F158")
            ext = [p_ for p_ in ("ls", "gaia", "ned", "simbad") if f"{p_}_sep" in m and np.isfinite(_f(m[f"{p_}_sep"])[i])]
            if ext:
                reasons.append(f"has an external counterpart ({', '.join(ext)}), so not 'unmatched'; "
                               "a transient on a known host stays matched")
            if not reasons:
                reasons.append("passes the masks but meets no list's thresholds (S/N, margin over Legacy depth, colours)")
        mags = {b: round(float(_f(m[f"{b}_kron_abmag"])[i]), 2) for b in ("F062", "F146", "F158", "F213")
                if np.isfinite(_f(m[f"{b}_kron_abmag"])[i])}
        out.append({"tns_name": r["Name"], "ra": r["ra_deg"], "dec": r["dec_deg"], "reporter": r["Reporting Group/s"],
                    "discovery_date": r["Discovery Date (UT)"], "discovery_mag": f"{r['Discovery Mag/Flux']} {r['Discovery Filter']}",
                    "type": r["Obj. Type"], "nearest_source_id": sid, "sep_arcsec": round(sep, 2), "roman_kron_abmag": mags,
                    "n_bands": int(m["n_bands"][i]), "why_not_a_lead": "; ".join(reasons)})
    return out


def run_tns(catalog_path, cache_dir, lead_dir, out_path, *, field, external_dir, log=print):
    from .firstlook import _context, bright_star_mask, load, ngc1316_mask

    result = query_tns(cache_dir, field)
    summary = annotate_lead_csvs(lead_dir, result["field"])
    m = load(catalog_path)
    s_ra, s_dec, s_mag = _context(m, external_dir)
    near_star = bright_star_mask(m["ra"], m["dec"], s_ra, s_dec, s_mag)
    in_ngc1316 = ngc1316_mask(m["ra"], m["dec"])
    lead_ids = set()
    for path in Path(lead_dir).glob("leads_*.csv"):
        with path.open(encoding="utf-8") as stream:
            lead_ids |= {int(r["source_id"]) for r in csv.DictReader(stream) if r.get("source_id", "").isdigit()}
    rapid_ids = {r["Name"] for r in result["rapid"]} | {r["Name"] for r in result["roman_wfi"]} | \
        {r["Name"] for r in result["roman_group"]}
    field_rapid = [r for r in result["field"] if r["Name"] in rapid_ids or "RAPID" in r["Reporting Group/s"]
                   or "Roman" in r.get("Disc. Instrument/s", "")]
    dates = sorted(r["Discovery Date (UT)"] for r in result["rapid"] if r["Discovery Date (UT)"])
    document = {
        "queried_utc": result["queried_utc"], "source": SEARCH_URL + " (public CSV search, no API key)",
        "group_ids": {"RAPID": RAPID_GROUP_ID, "Roman": ROMAN_GROUP_ID, "Roman - WFI instrument": ROMAN_WFI_INSTRUMENT_ID},
        "field": field, "failures": result["failures"],
        "rapid": {"objects": len(result["rapid"]), "first_discovery": dates[0] if dates else None,
                  "last_discovery": dates[-1] if dates else None,
                  "senders": sorted({r.get("Sender", "") for r in result["rapid"]}),
                  "instruments": sorted({r.get("Disc. Instrument/s", "") for r in result["rapid"]}),
                  "in_field": len([r for r in result["field"] if r["Name"] in {x['Name'] for x in result['rapid']}])},
        "roman_group_objects": len(result["roman_group"]), "roman_wfi_objects": len(result["roman_wfi"]),
        "field_objects": [{k: r[k] for k in ("Name", "ra_deg", "dec_deg", "Obj. Type", "Reporting Group/s",
                                             "Disc. Instrument/s", "Discovery Date (UT)", "Discovery Mag/Flux",
                                             "Discovery Filter", "Sender")} for r in result["field"]],
        "lead_matches": summary,
        "roman_reports_in_field_vs_leads": why_missed(m, field_rapid, near_star, in_ngc1316, lead_ids),
        "cache_files": result["cache_files"],
    }
    Path(out_path).write_text(json.dumps(document, indent=2, default=str) + "\n", encoding="utf-8")
    if log:
        log(f"TNS: {len(result['field'])} objects in the field; RAPID {len(result['rapid'])} worldwide, "
            f"{document['rapid']['in_field']} in the field; lead matches: "
            f"{sum(v['tns_within_5arcsec'] for v in summary.values())} within 5″")
    return document
