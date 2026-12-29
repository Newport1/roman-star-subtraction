"""Is a detection's light at more than one detector position?

Each band of this field was taken at the same pointings, dithered by less than a pixel, so a hot pixel
lands on the same sky position in every band and passes a test across bands (336716, 206865). A real
source moves on the detector between pointings. This module groups each target's L2 exposures (all
bands, F158 included) by detector position and asks whether the light is at two or more of them.

Inputs are the vetting run's per-exposure forced photometry (`forced.parquet`), so no image is read
again. Run as `python -m roman_psf.detpos`.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from . import newzone as N
from . import spikes as S

SETTINGS = {"link_px": 3.0, "signal_snr": 3.0, "absent_sigma": 3.0, "cat_neighbours": 12}
CLASSES = ("two or more positions", "one position only", "one position, absent at others",
           "one position, others too shallow", "no position reaches the signal level")
SHORTLIST = ("26077", "257708", "271107", "192921")


def sca_of(exposure):
    return re.search(r"_(wfi\d\d)_", exposure).group(1).upper()


def position_groups(rows, link_px=SETTINGS["link_px"]):
    """Group label for every row: same detector and within `link_px` of another row of the group."""
    labels = [-1] * len(rows)
    n = 0
    for i, r in enumerate(rows):
        if labels[i] >= 0:
            continue
        labels[i] = n
        stack = [i]
        while stack:
            a = stack.pop()
            for j, q in enumerate(rows):
                if labels[j] < 0 and sca_of(q["exposure"]) == sca_of(rows[a]["exposure"]) \
                        and np.hypot(q["x"] - rows[a]["x"], q["y"] - rows[a]["y"]) <= link_px:
                    labels[j] = n
                    stack.append(j)
        n += 1
    return labels


def _mean(rows):
    f = np.array([r["flux_njy"] for r in rows], float)
    e = np.array([r["flux_err_njy"] for r in rows], float)
    w = 1 / e ** 2
    return float(np.sum(w * f) / np.sum(w)), float(np.sqrt(1 / np.sum(w)))


def error_scale(snr, band, empty):
    """Per band, the robust scatter of the per-exposure aperture S/N at the `empty` positions.

    It holds everything that scatters an aperture flux there: pixel noise, the noise of the sky
    annulus, faint sources below detection and, near bright stars, their light. Errors are multiplied by
    it so that S/N 3 means the same at every position. It is not shown to be a fault of the L2 `err`
    arrays."""
    out = {}
    for b in sorted(set(band[empty])):
        x = snr[empty & (band == b)]
        x = x[np.isfinite(x)]
        out[b] = float(1.4826 * np.median(np.abs(x - np.median(x))))
    return out


def assess(rows, settings=SETTINGS, scale=None):
    """Class of one target from its usable per-exposure rows, and the positions behind it. `scale`
    multiplies the errors of each band (see `error_scale`)."""
    rows = [dict(r, flux_err_njy=r["flux_err_njy"] * (scale or {}).get(r["band"], 1.0)) for r in rows if N.usable(r)]
    if not rows:
        return {"class": None, "positions": []}
    labels = position_groups(rows, settings["link_px"])
    positions = []
    for g in sorted(set(labels)):
        members = [r for r, lab in zip(rows, labels) if lab == g]
        bands = {}
        for b in sorted({r["band"] for r in members}):
            f, e = _mean([r for r in members if r["band"] == b])
            bands[b] = {"flux": f, "err": e, "snr": f / e, "n": sum(r["band"] == b for r in members)}
        positions.append({"sca": sca_of(members[0]["exposure"]), "x": float(np.mean([r["x"] for r in members])),
                          "y": float(np.mean([r["y"] for r in members])), "bands": bands,
                          "signal": any(v["snr"] >= settings["signal_snr"] for v in bands.values())})
    sig = [p for p in positions if p["signal"]]
    absent = []
    if len(sig) == 1:
        s = sig[0]
        for p in positions:
            if p is s:
                continue
            for b, v in p["bands"].items():
                w = s["bands"].get(b)
                if w and w["snr"] >= settings["signal_snr"] and (w["flux"] - v["flux"]) / np.hypot(w["err"], v["err"]) >= settings["absent_sigma"]:
                    absent.append((p["sca"], round(p["x"]), round(p["y"]), b))
    if len(positions) == 1:
        cls = CLASSES[1]
    elif len(sig) >= 2:
        cls = CLASSES[0]
    elif len(sig) == 1:
        cls = CLASSES[2] if absent else CLASSES[3]
    else:
        cls = CLASSES[4]
    return {"class": cls, "n_positions": len(positions), "n_signal": len(sig), "absent_at": absent, "positions": positions}


def predict_xy(cat_path, ra, dec, k=SETTINGS["cat_neighbours"]):
    """Detector position of (ra, dec) in an exposure whose image is not on disk: an affine fit to the
    nearest catalogue sources of that exposure."""
    import pyarrow.parquet as pq
    t = pq.read_table(cat_path, columns=["ra", "dec", "x_centroid", "y_centroid"])
    a = {c: np.asarray(t[c].to_numpy(zero_copy_only=False), float) for c in t.column_names}
    ok = np.isfinite(a["ra"]) & np.isfinite(a["x_centroid"])
    e = (a["ra"][ok] - ra) * np.cos(np.radians(dec)) * 3600
    n = (a["dec"][ok] - dec) * 3600
    near = np.argsort(np.hypot(e, n))[:k]
    if len(near) < 4:
        return None
    A = np.c_[e[near], n[near], np.ones(len(near))]
    cx = np.linalg.lstsq(A, a["x_centroid"][ok][near], rcond=None)[0]
    cy = np.linalg.lstsq(A, a["y_centroid"][ok][near], rcond=None)[0]
    return float(cx[2]), float(cy[2])


def download_needs(raw, cases, coverage, positions, link_px=SETTINGS["link_px"]):
    """For targets that cannot be tested: the exposures not on disk that would put them at a new
    detector position, with their sizes estimated from the cal files on disk."""
    need = {}
    for key in cases:
        have = positions[key]
        for band, names in coverage.get(key, {}).items():
            for name, local in names:
                if local:
                    continue
                cat = Path(raw) / f"{name}_cat.parquet"
                ra, dec = cases[key]
                xy = predict_xy(cat, ra, dec) if cat.exists() else None
                if xy is None:
                    continue
                sca = sca_of(name)
                if all(p["sca"] != sca or np.hypot(p["x"] - xy[0], p["y"] - xy[1]) > link_px for p in have):
                    need.setdefault(key, []).append(name)
    sizes = [p.stat().st_size for p in Path(raw).glob("*_cal.asdf")]
    files = sorted({n for v in need.values() for n in v})
    return {"targets_helped": len(need), "files": files, "n_files": len(files),
            "size_gb_estimate": round(len(files) * float(np.median(sizes)) / 1e9, 1) if sizes else None}, need


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vet = {r["key"]: r for r in N_read(args.vetting)}
    forced = S._table_read(args.forced)
    cols = list(forced)
    by = {}
    leads = np.asarray(forced["lead"]).astype(str)
    want = set(vet) | {k for k in set(leads) if k.split(":")[0] in ("real", "blank", "random")}
    for i in np.flatnonzero(np.isin(leads, list(want))):
        by.setdefault(leads[i], []).append({c: forced[c][i] for c in cols})
    for rs in by.values():
        for r in rs:
            r["exposure"], r["band"], r["status"] = str(r["exposure"]), str(r["band"]), str(r["status"])
    ok = np.asarray(forced["status"]).astype(str) == "ok"
    light = S._table_read(Path(args.work) / "confirmed_light_targets.parquet")
    dth = {str(k): float(d) for k, d in zip(light["key"], light["dtheta_spike"])}
    empty = ok & np.char.startswith(leads, "random:") & ~np.char.endswith(leads, "~m")
    off = empty & np.array([dth.get(k, np.nan) >= 3.0 for k in leads])
    snr, band = np.asarray(forced["snr"], float), np.asarray(forced["band"]).astype(str)
    scale = error_scale(snr, band, empty)
    scales = {"all empty positions (used)": scale, "empty positions off spikes": error_scale(snr, band, off), "none": None}
    res = {k: assess(v, scale=scale) for k, v in by.items()}
    targets = json.loads((Path(args.vetting).parent / "targets.json").read_text())
    coverage, sets = targets["coverage"], {t["key"]: t for t in targets["targets"]}

    def tally(keys, res=res):
        c = {cls: 0 for cls in CLASSES}
        for k in keys:
            if res.get(k, {}).get("class"):
                c[res[k]["class"]] += 1
        c["no usable exposure"] = sum(1 for k in keys if not res.get(k, {}).get("class"))
        return c

    tests = list(vet)
    real = [k for k in tests if vet[k]["class"] in N.REAL]
    confirmed = [k for k in real if vet[k]["confirmed"] == "True"]  # the 217 real ones seen in other bands
    controls = {s: [k for k in res if k.startswith(s + ":") and "~m" not in k] for s in ("real", "blank", "random")}
    controls["random_off_spike"] = [k for k in controls["random"] if dth.get(k, np.nan) >= 3.0]
    controls["random_on_spike"] = [k for k in controls["random"] if dth.get(k, np.nan) < 2.0]
    defects = [k for k in tests if res.get(k, {}).get("class") == CLASSES[2]]
    untested = [k for k in confirmed if res.get(k, {}).get("class") in (CLASSES[1], CLASSES[3], CLASSES[4], None)]
    needs, per = download_needs(args.raw, {k: (float(vet[k]["ra"]), float(vet[k]["dec"])) for k in untested},
                                coverage, {k: res.get(k, {}).get("positions", []) for k in untested})
    rows = []
    for k in tests:
        r = res.get(k, {"positions": []})
        for p in r["positions"]:
            for b, v in p["bands"].items():
                rows.append({"id": vet[k]["id"], "key": k, "first_class": vet[k]["class"], "confirmed": vet[k]["confirmed"],
                             "position_class": r.get("class"), "sca": p["sca"], "x": round(p["x"], 1), "y": round(p["y"], 1),
                             "band": b, "n_exposures": v["n"], "flux_njy": v["flux"], "err_njy": v["err"], "snr": v["snr"],
                             "signal_here": p["signal"]})
    S._table_write(rows, out / "positions.parquet")
    with open(out / "positions.csv", "w", encoding="utf-8", newline="") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    real_after = [k for k in real if k not in defects]
    conf_after = [k for k in confirmed if res.get(k, {}).get("class") != CLASSES[2]]

    def item(k):
        r = res[k]
        return {"id": vet[k]["id"], "first_class": vet[k]["class"], "confirmed": vet[k]["confirmed"], "class": r["class"],
                "absent_at": r["absent_at"],
                "positions": [{"sca": p["sca"], "x": round(p["x"]), "y": round(p["y"]), "signal": p["signal"],
                               "snr": {b: round(v["snr"], 1) for b, v in p["bands"].items()}} for p in r["positions"]]}

    summary = {
        "settings": SETTINGS, "error_scale": scale,
        "inputs": {"forced_sha256": S.sha256(args.forced), "vetting_sha256": S.sha256(args.vetting)},
        "confirmed_217": tally(confirmed) | {"n": len(confirmed)}, "all_293": tally(tests), "real_232": tally(real),
        "controls": {s: tally(v) | {"n": len(v)} for s, v in controls.items()},
        "defects": [item(k) for k in defects],
        "sensitivity": {name: {"scale": sc, "confirmed_217": tally(confirmed, alt), "real_232": tally(real, alt),
                               "random_off_spike": tally(controls["random_off_spike"], alt),
                               "absent_at_others": sorted(vet[k]["id"] for k in tests if alt[k]["class"] == CLASSES[2]),
                               "absent_at_others_detail": [{"id": vet[k]["id"], "first_class": vet[k]["class"],
                                                            "absent_at": alt[k]["absent_at"]}
                                                           for k in tests if alt[k]["class"] == CLASSES[2]]}
                        for name, sc in scales.items()
                        for alt in [{k: (res[k] if sc is scale else assess(by[k], scale=sc)) for k in by}]},
        "shortlist": [item(k) for k in tests if vet[k]["id"] in SHORTLIST],
        "real_share": {"before": len(real) / len(tests), "after": len(real_after) / len(tests), "n_after": len(real_after)},
        "confirmed_in_other_bands": {"before": len(confirmed), "after": len(conf_after)},
        "no_usable_exposure": sorted(vet[k]["id"] for k in tests if not res.get(k, {}).get("class")),
        "untested_confirmed": len(untested), "download_to_settle": needs,
        "untested_ids": sorted(vet[k]["id"] for k in untested),
    }
    Path(args.report).write_text(json.dumps(S._jsonable(summary), indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: summary[k] for k in ("error_scale", "confirmed_217", "all_293", "controls", "real_share", "confirmed_in_other_bands",
                                              "untested_confirmed")}, indent=1, default=float))
    print("defects:", [d["id"] for d in summary["defects"]])
    print(json.dumps({n: {k: v[k] for k in ("scale", "confirmed_217", "random_off_spike", "absent_at_others_detail")}
                      for n, v in summary["sensitivity"].items()}, indent=1, default=float))
    print("download:", {k: v for k, v in needs.items() if k != "files"})


def N_read(path):
    import csv
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m roman_psf.detpos")
    base = Path("data/processed/fornax-a/newzone-vetting/_long-spikes")
    p.add_argument("--vetting", default=base / "vetting.csv", type=Path)
    p.add_argument("--forced", default=base / "forced.parquet", type=Path)
    p.add_argument("--raw", default=Path("data/raw/fornax-a"), type=Path)
    p.add_argument("--work", default=Path("data/processed/fornax-a/spikes-detector-long-spikes"), type=Path)
    p.add_argument("--out", default=base / "positions", type=Path)
    p.add_argument("--report", default=Path("reports/fornax-a-spikes/summary_detector_positions.json"), type=Path)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
