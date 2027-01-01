"""Archival images of lead positions and forced photometry on them.

Every download is cached once under ``cache_dir`` with a JSON sidecar (URL, parameters, UTC date,
SHA-256, size). A cached file whose bytes no longer match its sidecar is refused. Services that
are down or need an account are recorded as failures instead of stopping the run.

Photometry is aperture photometry at the fixed Roman position. Where a reference catalogue in
the same band exists (Legacy Surveys DR10 for g r i z and W1), the zero point is measured from
stars in the same cut-out with the same aperture, which takes care of units and aperture
corrections together. Otherwise the header zero point is used with a Gaussian aperture
correction; ``zp_source`` says which.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

USER_AGENT = "roman-star-subtraction/0.1 (archival cut-outs; research use)"
LEADS = {"34860": (51.2021108, -37.1518258), "449221": (50.8388965, -37.0127889)}
ROMAN_MJD = 61354.7  # 2026-11-10/11, the program 1060 visit
# Vega -> AB offsets (AB = Vega + offset): VISTA from Gonzalez-Fernandez et al. (2018, CASU),
# WISE from Jarrett et al. (2011).
VEGA_TO_AB = {"Z": 0.502, "Y": 0.600, "J": 0.916, "H": 1.366, "Ks": 1.827, "W1": 2.699, "W2": 3.339}
SETTINGS = {
    "aperture_radius_fwhm": 1.0,
    "annulus_fwhm": [2.5, 4.0],
    "min_aperture_radius_pix": 1.5,
    "detection_snr": 5.0,
    "calibration_mag_range": [16.5, 21.0],
    "calibration_min_stars": 5,
    "cutout_radius_arcsec": {"legacy_coadd": 63.0, "decam_ccd": 120.0, "skymapper": 60.0, "eso": 120.0, "unwise": 165.0},
    "decam_max_per_night_band": 1,
    "decam_max_images": 60,
}


# --------------------------------------------------------------------------- cache

class Cache:
    """Download-once cache with a provenance sidecar per file."""

    def __init__(self, root, *, session=None, pause=0.5):
        import requests

        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.pause = pause
        self.failures = []
        self.downloaded_bytes = 0

    def _meta(self, path):
        return path.with_name(path.name + ".json")

    def fetch(self, name, url, *, params=None, method="GET", json_body=None, timeout=600, attempts=3):
        """Return the cached file for `name`, downloading it first if needed (raises on failure)."""
        name = name.replace(":", "-")  # ESO product ids contain colons, which Windows file names cannot
        path = self.root / name
        meta_path = self._meta(path)
        if path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if sha256_file(path) != meta["sha256"]:
                raise ValueError(f"{path} no longer matches the digest recorded when it was downloaded")
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        last = None
        for attempt in range(attempts):
            try:
                started = datetime.now(timezone.utc)
                # Stream with an overall deadline: a server that trickles bytes would otherwise never hit
                # the per-read timeout.
                response = self.session.request(method, url, params=params, json=json_body,
                                                timeout=(30, min(timeout, 120)), stream=True)
                response.raise_for_status()
                chunks, deadline = [], time.monotonic() + timeout
                for chunk in response.iter_content(1 << 16):
                    chunks.append(chunk)
                    if time.monotonic() > deadline:
                        response.close()
                        raise TimeoutError(f"download took longer than {timeout} s")
                content = b"".join(chunks)
                response.raise_for_status()
                part = path.with_name(path.name + ".part")
                part.write_bytes(content)
                part.replace(path)
                meta = {"url": response.url, "request_url": url, "params": params, "method": method,
                        "json": json_body, "date_utc": started.isoformat(timespec="seconds"),
                        "seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 1),
                        "status": response.status_code, "content_type": response.headers.get("content-type"),
                        "bytes": len(content), "sha256": sha256_bytes(content)}
                meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                self.downloaded_bytes += len(content)
                time.sleep(self.pause)
                return path
            except Exception as error:  # noqa: BLE001 - retried, then reported
                last = error
                time.sleep(5 * (attempt + 1))
        raise last

    def fail(self, source, what, error):
        self.failures.append({"source": source, "what": what, "error": f"{type(error).__name__}: {error}"[:500],
                              "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})

    def provenance(self, path):
        return json.loads(self._meta(Path(path)).read_text(encoding="utf-8"))


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# --------------------------------------------------------------------------- images and photometry

@dataclass
class Epoch:
    """One archival image at a lead position."""

    survey: str
    band: str
    mjd: float | None
    path: Path
    hdu: int | str | None = None
    pixscale: float | None = None  # arcsec/pixel (taken from the WCS when None)
    fwhm_arcsec: float | None = None
    zp: float | None = None  # header zero point for the image units, if any
    system: str = "AB"  # photometric system of zp and of the reference catalogue
    calibrate_with: str | None = None  # Legacy DR10 band used for star calibration (g, r, i, z, w1)
    label: str = ""
    extra: dict = field(default_factory=dict)


def load_image(epoch):
    """(2-D float array, celestial WCS, header) for an epoch's image."""
    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(epoch.path, memmap=False) as hdul:
        if epoch.hdu is not None:
            hdu = hdul[epoch.hdu]
        else:
            hdu = next(h for h in hdul if getattr(h, "data", None) is not None and np.ndim(h.data) >= 2)
        data = np.asarray(hdu.data, dtype=float)
        header = hdu.header.copy()
        primary = hdul[0].header.copy()
    while data.ndim > 2:
        data = data[0]
    merged = primary.copy()
    merged.update(header)
    wcs = WCS(header).celestial
    return data, wcs, merged


def pixel_scale(wcs):
    from astropy.wcs.utils import proj_plane_pixel_scales

    return float(np.mean(proj_plane_pixel_scales(wcs)) * 3600)


def aperture_flux(data, x, y, radius, annulus):
    """Background-subtracted aperture sum and its 1-sigma error from the annulus scatter.

    Returns (flux, error, n_bad) where n_bad counts non-finite pixels inside the aperture.
    """
    from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry

    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    finite = np.isfinite(data)
    clean = np.where(finite, data, 0.0)
    apertures = CircularAperture(np.column_stack([x, y]), r=radius)
    raw = aperture_photometry(clean, apertures)["aperture_sum"].data.astype(float)
    bad = aperture_photometry((~finite).astype(float), apertures)["aperture_sum"].data
    flux, error = np.empty(len(x)), np.empty(len(x))
    for k, (xi, yi) in enumerate(zip(x, y)):
        mask = CircularAnnulus((xi, yi), r_in=annulus[0], r_out=annulus[1]).to_mask(method="center")
        values = mask.get_values(data)
        values = values[np.isfinite(values)]
        if len(values) < 10:
            flux[k], error[k] = np.nan, np.nan
            continue
        centre = np.median(values)
        for _ in range(3):  # sigma-clip away neighbours in the annulus
            spread = 1.4826 * np.median(np.abs(values - centre))
            keep = np.abs(values - centre) < 3 * max(spread, 1e-30)
            values = values[keep] if keep.sum() > 10 else values
            centre = np.median(values)
        spread = 1.4826 * np.median(np.abs(values - centre))
        area = np.pi * radius ** 2
        flux[k] = raw[k] - centre * area
        # Resampled coadds and cut-outs have correlated pixel noise, so per-pixel scatter * sqrt(area)
        # underestimates the error; take the larger of that and the scatter of blank-sky apertures.
        error[k] = max(spread * np.sqrt(area), random_aperture_sigma(data, xi, yi, radius, annulus[1]))
    return flux, error, bad


def random_aperture_sigma(data, x, y, radius, exclude, n=200, seed=0):
    """Robust scatter of aperture sums at random places in the image, away from (x, y) (0 if too few)."""
    from photutils.aperture import CircularAperture, aperture_photometry

    rng = np.random.default_rng(seed)
    ny, nx = data.shape
    margin = radius + 1
    if nx <= 2 * margin + 1 or ny <= 2 * margin + 1:
        return 0.0
    px = rng.uniform(margin, nx - margin - 1, 4 * n)
    py = rng.uniform(margin, ny - margin - 1, 4 * n)
    keep = np.hypot(px - x, py - y) > exclude
    px, py = px[keep][:n], py[keep][:n]
    finite = np.isfinite(data)
    clean = np.where(finite, data, 0.0)
    apertures = CircularAperture(np.column_stack([px, py]), r=radius)
    sums = aperture_photometry(clean, apertures)["aperture_sum"].data.astype(float)
    bad = aperture_photometry((~finite).astype(float), apertures)["aperture_sum"].data
    sums = sums[bad == 0]
    if len(sums) < 30:
        return 0.0
    centre = np.median(sums)
    return float(1.4826 * np.median(np.abs(sums - centre)))  # MAD: stars in some apertures do not inflate it


def gaussian_enclosed(radius_arcsec, fwhm_arcsec):
    sigma = fwhm_arcsec / 2.3548
    return 1.0 - np.exp(-radius_arcsec ** 2 / (2 * sigma ** 2))


def star_zero_point(data, wcs, refs, band, radius, annulus, *, mag_range=None, min_stars=None):
    """Aperture zero point from reference stars in the cut-out: median(mag + 2.5 log10(aperture flux))."""
    mag_range = mag_range or SETTINGS["calibration_mag_range"]
    min_stars = min_stars or SETTINGS["calibration_min_stars"]
    if refs is None:
        return None, 0
    mag = np.asarray(refs[f"mag_{band}"], dtype=float)
    ok = (np.char.strip(np.asarray(refs["type"]).astype(str)) == "PSF") & np.isfinite(mag) & (mag > mag_range[0]) & (mag < mag_range[1])
    if "maskbits" in refs:
        ok &= np.asarray(refs["maskbits"]) == 0
    if not ok.any():
        return None, 0
    x, y = wcs.world_to_pixel_values(np.asarray(refs["ra"], float)[ok], np.asarray(refs["dec"], float)[ok])
    ny, nx = data.shape
    inside = (x > annulus[1] + 1) & (x < nx - annulus[1] - 2) & (y > annulus[1] + 1) & (y < ny - annulus[1] - 2)
    if inside.sum() < min_stars:
        return None, int(inside.sum())
    flux, error, bad = aperture_flux(data, x[inside], y[inside], radius, annulus)
    good = np.isfinite(flux) & (flux > 0) & (bad == 0) & (flux > 20 * error)
    if good.sum() < min_stars:
        return None, int(good.sum())
    zps = mag[ok][inside][good] + 2.5 * np.log10(flux[good])
    centre = np.median(zps)
    clipped = zps[np.abs(zps - centre) < 0.3]
    return float(np.median(clipped)), int(len(clipped))


def measure(epoch, ra, dec, refs=None):
    """Forced photometry of one epoch at (ra, dec): a result row (dict)."""
    data, wcs, header = load_image(epoch)
    scale = epoch.pixscale or pixel_scale(wcs)
    fwhm = epoch.fwhm_arcsec or 1.2
    radius = max(SETTINGS["aperture_radius_fwhm"] * fwhm / scale, SETTINGS["min_aperture_radius_pix"])
    annulus = [a * fwhm / scale for a in SETTINGS["annulus_fwhm"]]
    annulus = [max(annulus[0], radius + 2), max(annulus[1], radius + 6)]
    x, y = wcs.world_to_pixel_values(ra, dec)
    ny, nx = data.shape
    row = {"survey": epoch.survey, "band": epoch.band, "mjd": epoch.mjd, "label": epoch.label,
           "file": epoch.path.name, "aperture_radius_arcsec": radius * scale, "fwhm_arcsec": fwhm,
           "x": float(x), "y": float(y), **epoch.extra}
    if not (annulus[1] < x < nx - annulus[1] - 1 and annulus[1] < y < ny - annulus[1] - 1):
        return {**row, "status": "position off image or too near its edge"}
    flux, error, bad = aperture_flux(data, x, y, radius, annulus)
    flux, error, bad = float(flux[0]), float(error[0]), float(bad[0])
    if bad > 0:
        return {**row, "status": f"{bad:.2f} masked/non-finite pixels in aperture", "flux": flux, "flux_err": error}
    zp, nstars = (star_zero_point(data, wcs, refs, epoch.calibrate_with, radius, annulus)
                  if epoch.calibrate_with else (None, 0))
    if zp is not None:
        source = f"Legacy DR10 {epoch.calibrate_with} stars (n={nstars})"
        offset = 0.0  # the reference magnitudes are AB already
    elif epoch.zp is not None:
        zp = epoch.zp + 2.5 * np.log10(gaussian_enclosed(radius * scale, fwhm))  # aperture -> total for a point source
        source = "header zero point + Gaussian aperture correction"
        if epoch.system == "Vega" and epoch.band not in VEGA_TO_AB:
            return {**row, "status": f"no Vega->AB offset for band {epoch.band}", "flux": flux, "flux_err": error}
        offset = VEGA_TO_AB[epoch.band] if epoch.system == "Vega" else 0.0
    else:
        return {**row, "status": "no zero point", "flux": flux, "flux_err": error}
    snr = flux / error if error > 0 else np.nan
    limit = zp - 2.5 * np.log10(SETTINGS["detection_snr"] * error) + offset
    out = {**row, "status": "ok", "flux": flux, "flux_err": error, "snr": snr, "zp_ab": zp + offset,
           "zp_source": source, "limit5_ab": limit}
    if snr >= SETTINGS["detection_snr"]:
        out["mag_ab"] = zp - 2.5 * np.log10(flux) + offset
        out["mag_err"] = 1.0857 / snr
    return out


# --------------------------------------------------------------------------- sources

def legacy_bricks(cache):
    path = cache.fetch("legacy/survey-bricks-dr10.fits.gz",
                       "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/survey-bricks.fits.gz")
    import gzip

    from astropy.io import fits

    return fits.getdata(io.BytesIO(gzip.decompress(path.read_bytes())))


def legacy_sources(cache, lead, ra, dec, bricks):
    """Legacy DR10 coadd cut-outs (g r i z) and the list of DECam CCDs that went into the brick."""
    from astropy.io import fits

    epochs, ccds = [], None
    size = int(2 * SETTINGS["cutout_radius_arcsec"]["legacy_coadd"] / 0.262)
    for band in "griz":
        try:
            path = cache.fetch(f"{lead}/legacy_dr10_coadd_{band}.fits", "https://www.legacysurvey.org/viewer/fits-cutout",
                               params={"ra": ra, "dec": dec, "layer": "ls-dr10", "pixscale": 0.262, "bands": band,
                                       "size": size})
            epochs.append(Epoch("Legacy DR10 coadd", band, None, path, pixscale=0.262, fwhm_arcsec=1.3, zp=22.5,
                                calibrate_with=band, label=f"LS DR10 {band}"))
        except Exception as error:  # noqa: BLE001
            cache.fail("legacy_dr10_coadd", band, error)
    k = np.flatnonzero((bricks["ra1"] <= ra) & (bricks["ra2"] > ra) & (bricks["dec1"] <= dec) & (bricks["dec2"] > dec))
    if len(k):
        brick = str(bricks["brickname"][k[0]]).strip()
        try:
            path = cache.fetch(f"{lead}/legacy_dr10_{brick}_ccds.fits",
                               f"https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/south/coadd/{brick[:3]}/{brick}/"
                               f"legacysurvey-{brick}-ccds.fits")
            ccds = fits.getdata(path)
        except Exception as error:  # noqa: BLE001
            cache.fail("legacy_dr10_ccds", brick, error)
    return epochs, ccds


def ccds_covering(ccds, ra, dec):
    """Rows of a Legacy CCD table whose CCD contains (ra, dec), from each CCD's TAN WCS."""
    from astropy.wcs import WCS

    keep = []
    for k, row in enumerate(ccds):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [row["crval1"], row["crval2"]]
        w.wcs.crpix = [row["crpix1"], row["crpix2"]]
        w.wcs.cd = [[row["cd1_1"], row["cd1_2"]], [row["cd2_1"], row["cd2_2"]]]
        x, y = w.world_to_pixel_values(ra, dec)
        if 0 <= x < row["width"] and 0 <= y < row["height"]:
            keep.append(k)
    return ccds[keep]


def decam_sources(cache, lead, ra, dec, *, today_mjd, legacy_ccds=None):
    """Single DECam CCDs (NOIRLab Astro Data Archive, community-pipeline instcal) covering the position.

    The archive's HDU-level search lists one HDU per exposure, but its CCD centres are not reliable:
    the HDUs it names were checked against the retrieved headers and many are a neighbouring CCD. So
    the CCD to fetch comes from the Legacy Surveys DR10 CCD table (`legacy_ccds`, the CCDs whose WCS
    contains the position: exposure number, CCD name, HDU index), matched to the archive file by
    exposure number. The retrieved HDU's EXTNAME must equal the CCD name. One image per night and
    filter (the longest exposure); proprietary files are skipped; only the one CCD HDU is retrieved.
    Archive exposures not in the Legacy table are listed but not fetched.
    """
    from astropy.io.votable import parse_single_table
    from astropy.time import Time

    path = cache.fetch(f"{lead}/noirlab_decam_hdus.xml", "https://astroarchive.noirlab.edu/api/sia/vohdu",
                       params={"POS": f"{ra},{dec}", "SIZE": 0.0005, "VERB": 3, "limit": 5000, "instrument": "decam",
                               "proc_type": "instcal", "prod_type": "image"}, timeout=1200)
    table = parse_single_table(str(path)).to_table()
    rows = []
    for r in table:
        released = str(r["file_release_date"])[:10]
        try:
            public = Time(released).mjd <= today_mjd
        except ValueError:
            public = False
        rows.append({"md5": str(r["md5sum"]), "hdu": int(r["hdu_idx"]), "ccdname": None, "filter": str(r["filter"]).split()[0],
                     "date": str(r["file_dateobs"]), "caldat": str(r["file_caldat"]), "exposure": float(r["exposure"]),
                     "proposal": str(r["proposal"]), "file": str(r["original_filename"]).split("/")[-1],
                     "url": str(r["url"]), "public": public, "release": released})
    listing = {"total": len(rows), "public": sum(r["public"] for r in rows),
               "filters": sorted({r["filter"] for r in rows}), "proposals": sorted({r["proposal"] for r in rows})}
    by_expnum = {}
    for r in rows:
        digits = "".join(ch for ch in r["file"].split(".")[0] if ch.isdigit())
        if digits:
            by_expnum[int(digits)] = r
    usable = []
    for c in legacy_ccds if legacy_ccds is not None else ():
        r = by_expnum.get(int(c["expnum"]))
        if r is not None:
            usable.append({**r, "hdu": int(c["image_hdu"]), "ccdname": str(c["ccdname"]).strip()})
    listing["matched_to_legacy_ccds"] = len(usable)
    best = {}
    for r in usable:
        if not r["public"]:
            continue
        key = (r["caldat"], r["filter"])
        if key not in best or r["exposure"] > best[key]["exposure"]:
            best[key] = r
    chosen = sorted(best.values(), key=lambda r: r["date"])
    if len(chosen) > SETTINGS["decam_max_images"]:  # keep the date range evenly
        pick = np.unique(np.linspace(0, len(chosen) - 1, SETTINGS["decam_max_images"]).round().astype(int))
        chosen = [chosen[i] for i in pick]
    band_map = {"g": "g", "r": "r", "i": "i", "z": "z"}
    epochs = []
    for r in chosen:
        name = f"{lead}/decam/{r['file'].replace('.fits.fz', '')}_{r['ccdname']}.fits"
        try:
            path = cache.fetch(name, f"https://astroarchive.noirlab.edu/api/retrieve/{r['md5']}/",
                               params={"hdus": f"0,{r['hdu']}"}, timeout=900)
        except Exception as error:  # noqa: BLE001
            cache.fail("noirlab_decam", r["file"], error)
            continue
        from astropy.io import fits

        with fits.open(path) as hdul:
            names = [h.name for h in hdul]
        if r["ccdname"] not in names:
            cache.fail("noirlab_decam", r["file"], ValueError(f"retrieved HDUs {names}, expected {r['ccdname']}"))
            continue
        band = r["filter"]
        epochs.append(Epoch("DECam", band, Time(r["date"].replace(" ", "T")[:23]).mjd if r["date"] else None, path,
                            hdu=r["ccdname"], fwhm_arcsec=None, zp=None, calibrate_with=band_map.get(band),
                            label=f"DECam {band} {r['caldat']}",
                            extra={"proposal": r["proposal"], "exposure_s": r["exposure"]}))
    return epochs, listing, rows


def decam_header_zero_point(epoch):
    """CP instcal MAGZERO (for counts in EXPTIME) and seeing, used when no star calibration exists."""
    _, wcs, header = load_image(epoch)
    zp = header.get("MAGZERO")
    seeing = header.get("FWHM")  # pixels in CP headers
    scale = pixel_scale(wcs)
    return (float(zp) if zp is not None else None), (float(seeing) * scale if seeing else None)


def skymapper_sources(cache, lead, ra, dec):
    import csv

    size = 2 * SETTINGS["cutout_radius_arcsec"]["skymapper"] / 3600
    listing = cache.fetch(f"{lead}/skymapper_dr4_siap.csv", "https://api.skymapper.nci.org.au/public/siap/dr4/query",
                          params={"POS": f"{ra},{dec}", "SIZE": size, "FORMAT": "image/fits", "INTERSECT": "covers",
                                  "RESPONSEFORMAT": "CSV"})
    rows = list(csv.DictReader(io.StringIO(listing.read_text(encoding="utf-8"))))
    epochs = []
    for r in rows:
        url = r["get_image"]
        image_id = url.split("image=")[1].split("&")[0]
        try:
            path = cache.fetch(f"{lead}/skymapper/{image_id}_{r['band']}.fits", url)
        except Exception as error:  # noqa: BLE001
            cache.fail("skymapper_dr4", image_id, error)
            continue
        band = r["band"]
        from astropy.io import fits

        zp = fits.getheader(path).get("ZPAPPROX")
        epochs.append(Epoch("SkyMapper DR4", band, float(r["mjd_obs"]), path, fwhm_arcsec=2.5,
                            zp=float(zp) if zp is not None else None,
                            calibrate_with=band if band in ("g", "r", "i", "z") else None, label=f"SkyMapper {band}",
                            extra={"exposure_s": float(r["exptime"])}))
    return epochs


def eso_sources(cache, lead, ra, dec):
    """ESO Phase 3 images (VST ATLAS, FDS, VHS ...) covering the position, as SODA cut-outs."""
    import csv

    query = ("SELECT obs_collection, instrument_name, filter, dp_id, t_min, t_exptime, abmaglim, s_pixel_scale "
             f"FROM ivoa.ObsCore WHERE dataproduct_type='image' AND CONTAINS(POINT('ICRS',{ra},{dec}), s_region)=1")
    listing = cache.fetch(f"{lead}/eso_obscore.csv", "https://archive.eso.org/tap_obs/sync",
                          params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query})
    rows = list(csv.DictReader(io.StringIO(listing.read_text(encoding="utf-8"))))
    radius = SETTINGS["cutout_radius_arcsec"]["eso"] / 3600
    epochs = []
    for r in rows:
        band = {"J": "J", "H": "H", "Ks": "Ks", "Y": "Y"}.get(r["filter"], r["filter"].replace("_SDSS", ""))
        try:
            path = cache.fetch(f"{lead}/eso/{r['dp_id']}.fits", "https://dataportal.eso.org/dataPortal/soda/sync",
                               params={"ID": f"ivo://eso.org/ID?{r['dp_id']}", "CIRCLE": f"{ra} {dec} {radius}"},
                               timeout=120, attempts=3)  # a cut-out normally takes ~3 s; a stalled one is retried
        except Exception as error:  # noqa: BLE001
            cache.fail("eso_soda", r["dp_id"], error)
            continue
        epochs.append(Epoch(r["obs_collection"], band, float(r["t_min"]) if r["t_min"] else None, path,
                            zp=None, system="AB", calibrate_with=band if band in ("g", "r", "i", "z") else None,
                            label=f"{r['obs_collection']} {band}",
                            extra={"dp_id": r["dp_id"], "exposure_s": float(r["t_exptime"] or 0),
                                   "archive_abmaglim": float(r["abmaglim"]) if r["abmaglim"] else None}))
    return epochs


def eso_header_calibration(epoch):
    """PHOTZP / PHOTSYS / PSF_FWHM from an ESO Phase 3 image (fills the epoch in place)."""
    _, _, header = load_image(epoch)
    if header.get("PHOTZP") is not None:
        epoch.zp = float(header["PHOTZP"])
    epoch.system = "Vega" if str(header.get("PHOTSYS", "AB")).strip().upper().startswith("VEGA") else "AB"
    fwhm = header.get("PSF_FWHM") or header.get("SEEING")
    if fwhm and float(fwhm) > 0:
        epoch.fwhm_arcsec = float(fwhm)
    if epoch.mjd is None and header.get("MJD-OBS"):
        epoch.mjd = float(header["MJD-OBS"])
    return epoch


def eso_raw_vircam(cache, lead, ra, dec):
    """Every raw VIRCAM science frame near the position, summarised by programme and filter."""
    import csv

    query = ("SELECT prog_id, filter_path, exposure, mjd_obs, ra, dec, dp_id FROM dbo.raw WHERE instrument='VIRCAM' "
             f"AND dp_cat='SCIENCE' AND ra BETWEEN {ra - 0.8} AND {ra + 0.8} AND dec BETWEEN {dec - 0.6} AND {dec + 0.6}")
    listing = cache.fetch(f"{lead}/eso_raw_vircam.csv", "https://archive.eso.org/tap_obs/sync",
                          params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query})
    rows = list(csv.DictReader(io.StringIO(listing.read_text(encoding="utf-8"))))
    summary = {}
    for r in rows:
        key = (r["prog_id"], r["filter_path"])
        s = summary.setdefault(key, {"programme": r["prog_id"], "filter": r["filter_path"], "frames": 0,
                                     "exposure_s": 0.0, "mjd_first": 1e9, "mjd_last": 0.0})
        s["frames"] += 1
        s["exposure_s"] += float(r["exposure"] or 0)
        s["mjd_first"] = min(s["mjd_first"], float(r["mjd_obs"]))
        s["mjd_last"] = max(s["mjd_last"], float(r["mjd_obs"]))
    return sorted(summary.values(), key=lambda s: (s["programme"], s["filter"]))


def unwise_sources(cache, lead, ra, dec):
    import tarfile

    size = int(2 * SETTINGS["cutout_radius_arcsec"]["unwise"] / 2.75)
    path = cache.fetch(f"{lead}/unwise_neo7.tar.gz", "https://unwise.me/cutout_fits",
                       params={"version": "neo7", "ra": ra, "dec": dec, "size": size, "bands": "12"})
    out = path.parent / "unwise"
    out.mkdir(exist_ok=True)
    epochs = []
    with tarfile.open(path) as tar:
        for member in tar.getmembers():
            if not member.name.endswith("-img-m.fits"):
                continue
            target = out / Path(member.name).name
            if not target.exists():
                target.write_bytes(tar.extractfile(member).read())
            band = "W1" if "-w1-" in member.name else "W2"
            epochs.append(Epoch("unWISE neo7", band, None, target, pixscale=2.75,
                                fwhm_arcsec=6.1 if band == "W1" else 6.4, zp=22.5, system="Vega",
                                calibrate_with="w1" if band == "W1" else None, label=f"unWISE {band}",
                                extra={"tile": Path(member.name).name.split("-")[1]}))
    return epochs


def neowise_lightcurve(cache, lead, ra, dec, radius_arcsec=3.0):
    """NEOWISE-R single-exposure detections near the position (IRSA)."""
    query = ("SELECT ra, dec, mjd, w1mpro, w1sigmpro, w2mpro, w2sigmpro, qual_frame, cc_flags, ph_qual "
             f"FROM neowiser_p1bs_psd WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, "
             f"{radius_arcsec / 3600}))=1")
    path = cache.fetch(f"{lead}/neowise_p1bs_psd.csv", "https://irsa.ipac.caltech.edu/TAP/sync",
                       params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}, timeout=900)
    import csv

    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))


def galex_sources(cache, lead, ra, dec, radius_arcsec=5.0):
    """GALEX GR6/7 catalogue entries near the position (MAST)."""
    query = {"service": "Mast.Catalogs.Filtered.Galex.Position", "format": "json",
             "params": {"columns": "*", "filters": [], "ra": ra, "dec": dec, "radius": radius_arcsec / 3600}}
    path = cache.fetch(f"{lead}/galex_mast.json", "https://mast.stsci.edu/api/v0/invoke",
                       params={"request": json.dumps(query)}, method="POST")
    document = json.loads(path.read_text(encoding="utf-8"))
    return document.get("data", [])


# --------------------------------------------------------------------------- Roman stamps

def roman_stamps(raw_dir, ra, dec, cutout_dir, *, digests=None, bands=("F062", "F146", "F158", "F213"),
                 size_arcsec=45.0):
    """{band: (pixels, world_to_pixel function, mosaic name, provenance)} from the L3 coadd containing the position.

    Each stamp is written as an ASDF cut-out product by `firstlook.cutout_product`: the science plane and
    every ancillary plane the mosaic has (error, weight, context ...) copied unchanged, the cut-out GWCS,
    the mosaic's SHA-256 (checked against the download receipts when they list it) and the pixel bounds.
    The panel shows exactly the science pixels of that product.
    """
    import asdf

    from .catalogs import verified_digest
    from .firstlook import _best_mosaic, cutout_product, mosaic_footprints

    out = {}
    for band in bands:
        mosaic = _best_mosaic(mosaic_footprints(raw_dir, band.lower()), ra, dec)
        if mosaic is None:
            continue
        digest, source = verified_digest(mosaic, digests or {})
        with asdf.open(mosaic, lazy_load=True, memmap=True) as af:
            roman = af["roman"]
            wcs = roman["meta"]["wcs"]
            px, py = wcs.world_to_pixel_values(ra, dec)
            qx, qy = wcs.pixel_to_world_values(float(px) + 1, float(py))
            scale = float(np.hypot((qx - ra) * np.cos(np.radians(dec)), qy - dec) * 3600)
            size = 2 * int(np.ceil(size_arcsec / scale / 2))
            cut, prov = cutout_product(roman, mosaic.name, digest, ra, dec, Path(cutout_dir) / f"roman_{band}.asdf",
                                       size=size, target={"panel": f"Roman {band}"}, digest_source=source)
        if cut is None:
            continue
        x0, y0 = prov["pixel_bounds"]["x0"], prov["pixel_bounds"]["y0"]

        def to_pixel(r, d, wcs=wcs, x0=x0, y0=y0):
            px, py = wcs.world_to_pixel_values(r, d)
            return np.asarray(px) - x0, np.asarray(py) - y0

        out[band] = (np.asarray(cut[0], dtype=float), to_pixel, mosaic.name, prov)
    return out


def survey_cutout(epoch, ra, dec, out_path, *, size_arcsec=45.0, cache_root=None):
    """FITS cut-out of an archival image around (ra, dec): unstretched pixels of the measured HDU plus every
    other image HDU of the same shape in the file (weight, mask, ...), each with the cut-out WCS and the
    original header. The primary header records the source file, its SHA-256 (from the cache sidecar), the
    HDU and the pixel bounds. Returns the provenance dict, or None when the position is off the image."""
    from astropy.io import fits
    from astropy.nddata import Cutout2D
    from astropy.nddata.utils import NoOverlapError
    from astropy.wcs import WCS

    _, wcs, _ = load_image(epoch)
    side = size_arcsec / pixel_scale(wcs)
    x, y = wcs.world_to_pixel_values(ra, dec)
    with fits.open(epoch.path, memmap=False) as hdul:
        main = hdul[epoch.hdu] if epoch.hdu is not None else next(
            h for h in hdul if getattr(h, "data", None) is not None and np.ndim(h.data) >= 2)
        shape = np.shape(main.data)
        try:
            cut = Cutout2D(np.asarray(main.data)[(0,) * (len(shape) - 2)] if len(shape) > 2 else main.data,
                           (float(x), float(y)), (side, side), wcs=wcs, mode="partial", fill_value=np.nan)
        except NoOverlapError:
            return None
        (y0, y1), (x0, x1) = cut.bbox_original[0], cut.bbox_original[1]
        sidecar = Path(f"{epoch.path}.json")
        meta = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        rel = (str(Path(epoch.path).relative_to(cache_root)) if cache_root else str(epoch.path)).replace("\\", "/")
        provenance = {"cutout": str(out_path).replace("\\", "/"), "survey": epoch.survey, "band": epoch.band,
                      "mjd": epoch.mjd, "source_file": rel, "source_sha256": meta.get("sha256"),
                      "source_url": meta.get("request_url") or meta.get("url"), "source_hdu": main.name,
                      "pixel_bounds": {"x0": int(x0), "x1": int(x1 + 1), "y0": int(y0), "y1": int(y1 + 1),
                                       "convention": "0-based, end-exclusive, [y0:y1, x0:x1]"},
                      "planes": []}
        primary = fits.PrimaryHDU(header=hdul[0].header.copy())
        primary.header["SRCFILE"] = (Path(epoch.path).name[:68], "archival file (cached unmodified)")
        primary.header["SRCSHA"] = (meta.get("sha256") or "")[:64]  # a 64-character value leaves no room for a comment
        primary.header["SRCHDU"] = (str(main.name), "measured HDU")
        primary.header["CUTX0"], primary.header["CUTY0"] = int(x0), int(y0)
        out = [primary]
        for h in hdul:
            data = getattr(h, "data", None)
            if data is None or np.shape(data)[-2:] != shape[-2:]:
                continue
            plane = np.asarray(data)
            while plane.ndim > 2:
                plane = plane[0]
            block = plane[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
            header = h.header.copy()
            for key in ("ZIMAGE", "ZBITPIX", "ZNAXIS", "ZNAXIS1", "ZNAXIS2", "ZTILE1", "ZTILE2", "ZCMPTYPE",
                        "ZQUANTIZ", "ZDITHER0", "ZSIMPLE", "ZEXTEND", "ZHECKSUM", "ZDATASUM"):
                header.remove(key, ignore_missing=True, remove_all=True)
            header.update(WCS(header).celestial.slice((slice(int(y0), int(y1) + 1),
                                                       slice(int(x0), int(x1) + 1))).to_header(relax=True))
            out.append(fits.ImageHDU(block, header=header, name=h.name if h.name != "PRIMARY" else "SCI"))
            provenance["planes"].append(h.name if h.name != "PRIMARY" else "SCI")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(out).writeto(out_path, overwrite=True, output_verify="silentfix")
    return provenance


# Ancillary planes each survey offers but this run did not fetch, so the gap is recorded, not hidden.
ANCILLARY_NOT_FETCHED = {
    "Legacy DR10 coadd": "per-brick invvar and maskbits images (not in the cut-out service)",
    "DECam": "CP dqmask (ood) and weight (oow) files, separate archive products",
    "SkyMapper DR4": "mask and weight images (separate products)",
    "VST-ATLAS": "confidence maps (separate ESO products)",
    "FDS": "weight images (separate ESO products)",
    "VHS": "confidence maps (separate ESO products)",
    "unWISE neo7": "invvar/std/n images (separate files in the tile directory)",
}


def resample(data, to_pixel, ra, dec, *, size_arcsec=30.0, scale=0.2):
    """Bilinear resampling onto a north-up, east-left grid centred on (ra, dec)."""
    from scipy.ndimage import map_coordinates

    n = int(round(size_arcsec / scale))
    offsets = (np.arange(n) - (n - 1) / 2) * scale / 3600
    dy, dx = np.meshgrid(offsets, offsets, indexing="ij")
    grid_dec = dec + dy
    grid_ra = ra - dx / np.cos(np.radians(dec))  # east (larger RA) to the left
    px, py = to_pixel(grid_ra.ravel(), grid_dec.ravel())
    out = map_coordinates(np.nan_to_num(data, nan=np.nanmedian(data)), [np.asarray(py), np.asarray(px)], order=1,
                          cval=np.nan)
    return out.reshape(n, n)


# --------------------------------------------------------------------------- figures

def panel(lead, ra, dec, images, path, *, size_arcsec=30.0, columns=6):
    """Grid of north-up cut-outs (title, data, to_pixel) at a common scale with the position marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not images:
        return None
    rows = int(np.ceil(len(images) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.0, rows * 2.2), dpi=110)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (title, data, to_pixel) in zip(axes, images):
        stamp = resample(data, to_pixel, ra, dec, size_arcsec=size_arcsec)
        finite = stamp[np.isfinite(stamp)]
        if finite.size:
            lo, hi = np.percentile(finite, [5, 99.5])
            ax.imshow(np.arcsinh(np.clip((stamp - lo) / max(hi - lo, 1e-12), -0.1, None) * 8), origin="lower",
                      cmap="gray_r")
            c = (stamp.shape[0] - 1) / 2
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ax.plot([c + dx * 6, c + dx * 14], [c + dy * 6, c + dy * 14], color="#d62728", lw=0.8)
        ax.set_title(title, fontsize=6.5)
    fig.suptitle(f"Lead #{lead}  RA {ra:.5f}  Dec {dec:.5f}  —  {size_arcsec:.0f}″ boxes, north up, east left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def lightcurve(lead, rows, roman_rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.time import Time

    colours = {"u": "#7b3294", "v": "#5e3c99", "g": "#1f77b4", "r": "#2ca02c", "i": "#ff7f0e", "z": "#d62728",
               "Y": "#8c564b", "J": "#e377c2", "H": "#7f7f7f", "Ks": "#17becf", "W1": "#bcbd22", "W2": "#9467bd",
               "F062": "#2ca02c", "F146": "#e377c2", "F158": "#7f7f7f", "F213": "#17becf"}
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
    for r in rows:
        if r.get("mjd") in (None, "") or r.get("status") != "ok":
            continue
        year = Time(float(r["mjd"]), format="mjd").decimalyear
        c = colours.get(r["band"], "k")
        if "mag_ab" in r:
            ax.errorbar(year, r["mag_ab"], yerr=r["mag_err"], fmt="o", ms=3.5, color=c)
        else:
            ax.plot(year, r["limit5_ab"], "v", ms=4, color=c, alpha=0.55)
    for band, mag in roman_rows:
        ax.plot(Time(ROMAN_MJD, format="mjd").decimalyear, mag, "*", ms=11, color=colours.get(band, "k"),
                markeredgecolor="k", markeredgewidth=0.4)
    handles = [plt.Line2D([], [], color=c, marker="o", ls="", ms=4, label=b) for b, c in colours.items()
               if any(r["band"] == b for r in rows) or any(b == rb for rb, _ in roman_rows)]
    ax.legend(handles=handles, fontsize=6, ncol=8, loc="lower left")
    ax.invert_yaxis()
    ax.set_xlabel("year")
    ax.set_ylabel("AB magnitude (▼ = 5σ upper limit, ★ = Roman)")
    ax.set_title(f"Lead #{lead}: forced photometry at the Roman position", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- driver

def _legacy_refs(legacy_path, ra, dec, radius_deg=0.1):
    import pyarrow.parquet as pq

    table = pq.read_table(legacy_path, columns=["ra", "dec", "type", "maskbits", "mag_g", "mag_r", "mag_i", "mag_z",
                                                "mag_w1"])
    cols = {c: table[c].to_numpy(zero_copy_only=False) for c in table.column_names}
    near = (np.abs(cols["dec"] - dec) < radius_deg) & (np.abs(cols["ra"] - ra) < radius_deg / np.cos(np.radians(dec)))
    return {c: v[near] for c, v in cols.items()}


def _roman_mags(catalog_path, source_id):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    names = ["source_id"] + [f"{b}_kron_abmag" for b in ("F062", "F146", "F158", "F213")] + \
            [f"{b}_kron_abmag_err" for b in ("F062", "F146", "F158", "F213")]
    table = pq.read_table(catalog_path, columns=names, filters=[("source_id", "=", int(source_id))])
    if table.num_rows == 0:
        return []
    row = table.to_pylist()[0]
    return [(b, row[f"{b}_kron_abmag"]) for b in ("F062", "F146", "F158", "F213")
            if row.get(f"{b}_kron_abmag") is not None and np.isfinite(row[f"{b}_kron_abmag"])]


def run_archival(leads, cache_dir, raw_dir, out_dir, *, legacy_path, catalog_path, receipts=(), log=print):
    """Fetch archival images of each lead, measure forced photometry and write tables and figures."""
    import csv
    import platform
    from importlib import metadata

    from astropy.time import Time

    cache = Cache(cache_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    today = Time.now().mjd
    bricks = legacy_bricks(cache)
    manifest = {"schema_version": 1, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "settings": SETTINGS, "vega_to_ab": VEGA_TO_AB, "roman_mjd": ROMAN_MJD,
                "software": {"python": platform.python_version(),
                             **{n: _version(metadata, n) for n in ("numpy", "astropy", "photutils", "requests", "scipy")}},
                "leads": {}}
    for lead, (ra, dec) in leads.items():
        if log:
            log(f"lead {lead}: {ra:.6f} {dec:.6f}")
        info = {"ra": ra, "dec": dec}
        epochs = []
        legacy_epochs, ccds = legacy_sources(cache, lead, ra, dec, bricks)
        epochs += legacy_epochs
        covering = None
        if ccds is not None:
            covering = ccds_covering(ccds, ra, dec)
            info["legacy_dr10_ccds"] = [{"expnum": int(r["expnum"]), "ccdname": str(r["ccdname"]).strip(),
                                         "filter": str(r["filter"]).strip(), "mjd": float(r["mjd_obs"]),
                                         "exptime": float(r["exptime"]), "fwhm_arcsec": float(r["fwhm"]) * 0.262,
                                         "propid": str(r["propid"]).strip()} for r in covering]
        for name, call in (("decam", lambda: decam_sources(cache, lead, ra, dec, today_mjd=today, legacy_ccds=covering)),
                           ("skymapper", lambda: skymapper_sources(cache, lead, ra, dec)),
                           ("eso", lambda: eso_sources(cache, lead, ra, dec)),
                           ("unwise", lambda: unwise_sources(cache, lead, ra, dec))):
            try:
                result = call()
            except Exception as error:  # noqa: BLE001
                cache.fail(name, "listing", error)
                continue
            if name == "decam":
                result, info["decam_archive"], _ = result
                for epoch in result:
                    try:
                        zp, fwhm = decam_header_zero_point(epoch)
                        epoch.zp, epoch.fwhm_arcsec = zp, fwhm or 1.2
                    except Exception as error:  # noqa: BLE001
                        cache.fail("decam_header", epoch.path.name, error)
            if name == "eso":
                for epoch in result:
                    try:
                        eso_header_calibration(epoch)
                    except Exception as error:  # noqa: BLE001
                        cache.fail("eso_header", epoch.path.name, error)
            epochs += result
        for name, call in (("eso_raw_vircam", lambda: eso_raw_vircam(cache, lead, ra, dec)),
                           ("neowise", lambda: neowise_lightcurve(cache, lead, ra, dec)),
                           ("galex", lambda: galex_sources(cache, lead, ra, dec))):
            try:
                info[name] = call()
            except Exception as error:  # noqa: BLE001
                cache.fail(name, lead, error)
        refs = _legacy_refs(legacy_path, ra, dec)
        rows = []
        for epoch in epochs:
            try:
                rows.append(measure(epoch, ra, dec, refs))
            except Exception as error:  # noqa: BLE001
                cache.fail("photometry", epoch.path.name, error)
        lead_dir = out_dir / lead
        lead_dir.mkdir(exist_ok=True)
        columns = ["survey", "band", "mjd", "label", "status", "mag_ab", "mag_err", "limit5_ab", "snr", "flux",
                   "flux_err", "zp_ab", "zp_source", "aperture_radius_arcsec", "fwhm_arcsec", "file", "proposal",
                   "exposure_s", "dp_id", "archive_abmaglim", "x", "y"]
        with (lead_dir / "archival_photometry.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in sorted(rows, key=lambda r: (r.get("mjd") or 0, r["survey"], r["band"])):
                writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        roman = _roman_mags(catalog_path, lead)
        from .catalogs import receipt_digests

        cutout_dir = lead_dir / "cutouts"
        stamps = roman_stamps(raw_dir, ra, dec, cutout_dir, digests=receipt_digests(receipts))
        images = [(f"Roman {b} 2026", data, fn) for b, (data, fn, _, _) in stamps.items()]
        tiles = [{"title": title, **prov} for (title, *_), (_, _, _, prov) in zip(images, stamps.values())]
        survey_images, survey_epochs = _panel_choices(epochs, rows)
        for (title, *_), epoch in zip(survey_images, survey_epochs):
            name = "".join(ch if ch.isalnum() else "_" for ch in title).strip("_")
            try:
                prov = survey_cutout(epoch, ra, dec, cutout_dir / f"{name}.fits", cache_root=cache.root)
            except Exception as error:  # noqa: BLE001
                cache.fail("cutout", epoch.path.name, error)
                prov = None
            tiles.append({"title": title, **(prov or {"cutout": None, "source_file": str(epoch.path)}),
                          "ancillary_not_fetched": ANCILLARY_NOT_FETCHED.get(epoch.survey)})
        images += survey_images
        panel(lead, ra, dec, images, lead_dir / "archival_panel.png")
        (lead_dir / "archival_panel.json").write_text(json.dumps(
            {"panel": "archival_panel.png", "display": "bilinear resampling to north-up 0.2\u2033 pixels, "
             "arcsinh stretch; measurements use the original pixels", "tiles": tiles},
            indent=2, default=_json_default) + "\n", encoding="utf-8")
        lightcurve(lead, rows, roman, lead_dir / "archival_lightcurve.png")
        info.update({"roman_kron_abmag": dict(roman), "roman_mosaics": {b: m for b, (_, _, m, _) in stamps.items()},
                     "measurements": len(rows), "detections": sum("mag_ab" in r for r in rows),
                     "summary": summarise(rows)})
        manifest["leads"][lead] = info
    manifest["failures"] = cache.failures
    manifest["downloaded_bytes_this_run"] = cache.downloaded_bytes
    manifest["cache_files"] = sorted(str(p.relative_to(cache.root)).replace("\\", "/")
                                     for p in cache.root.rglob("*.json"))
    (out_dir / "archival.json").write_text(json.dumps(manifest, indent=2, default=_json_default) + "\n",
                                           encoding="utf-8")
    return manifest


def _version(metadata, name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _panel_choices(epochs, rows):
    """Archival images for the panel: every coadd/survey tile, and the deepest DECam/SkyMapper image per band."""
    from astropy.time import Time

    by_file = {r["file"]: r for r in rows}
    best, chosen = {}, []
    for epoch in epochs:
        row = by_file.get(epoch.path.name, {})
        if row.get("status") != "ok":
            continue
        if epoch.survey in ("DECam", "SkyMapper DR4"):
            key = (epoch.survey, epoch.band)
            if key not in best or row["limit5_ab"] > best[key][1]["limit5_ab"]:
                best[key] = (epoch, row)
        else:
            chosen.append((epoch, row))
    chosen += list(best.values())
    images = []
    for epoch, row in chosen:
        data, wcs, _ = load_image(epoch)
        year = f" {Time(epoch.mjd, format='mjd').decimalyear:.1f}" if epoch.mjd else ""
        depth = f" (5σ {row['limit5_ab']:.1f})" if np.isfinite(row.get("limit5_ab", np.nan)) else ""
        images.append((f"{epoch.label}{year}{depth}", data, lambda r, d, wcs=wcs: wcs.world_to_pixel_values(r, d)))
    order = {"Legacy DR10 coadd": 0, "FDS": 1, "VST-ATLAS": 2, "DECam": 3, "SkyMapper DR4": 4, "VHS": 5, "unWISE neo7": 6}
    keyed = sorted(zip(chosen, images), key=lambda item: (order.get(item[0][0].survey, 9), item[0][0].band))
    return [image for _, image in keyed], [epoch for (epoch, _), _ in keyed]


def summarise(rows):
    """Per survey and band: deepest 5-sigma limit, brightest detection, numbers measured and detected."""
    out = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        key = f"{r['survey']} {r['band']}"
        s = out.setdefault(key, {"measured": 0, "detected": 0, "deepest_limit5_ab": None, "detections_ab": []})
        s["measured"] += 1
        if s["deepest_limit5_ab"] is None or r["limit5_ab"] > s["deepest_limit5_ab"]:
            s["deepest_limit5_ab"] = round(float(r["limit5_ab"]), 2)
        if "mag_ab" in r:
            s["detected"] += 1
            s["detections_ab"].append([round(float(r["mjd"]), 2) if r.get("mjd") else None,
                                       round(float(r["mag_ab"]), 2), round(float(r["mag_err"]), 2)])
    return out