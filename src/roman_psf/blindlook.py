"""A blind second look at the uncatalogued new-zone detections (protocol: reports/fornax-a-newzone-blind-look.md).

`build` draws the hidden controls, renders one anonymous panel per item, shuffles them into batches and
writes the key apart from the set. `score` reads the reviewers' answers and compares them with the first
labels. Run as `python -m roman_psf.blindlook build|third|score`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import string
from pathlib import Path

import numpy as np

from . import newzone as N
from . import spikes as S

SEED = 20261229
REAL = N.REAL
CLASSES = {
    "distinct faint source": "a separate compact or small source at the centre",
    "galaxy or part of one": "a galaxy, or a knot, arm, companion or edge of one, at the centre",
    "spike of a very bright star outside its model": "a straight streak at the centre that continues in the 13\" view, "
                                                     "from a star outside the image",
    "spike residual": "light left on a diffraction spike: a streak, or a piece of one, at the centre",
    "unmodelled star": "the rays or the core of a star",
    "smooth halo": "no separate source: smooth light of a bright galaxy",
    "bright galaxy core": "pieces of the bright core of a large galaxy",
    "detector defect": "hot or bad pixels: sharp single pixels, columns or rows",
    "nothing at the centre": "no source and no feature at the centre",
    "unclear": "cannot be decided",
}
CONTROLS = {"catalogued": 20, "empty_off_spike": 20, "empty_on_spike": 20}
EXPECT_REAL = {"catalogued": True, "empty_off_spike": False, "empty_on_spike": False}
BATCH_SIZE = 50
HALF_SMALL, HALF_LARGE = 2.2, 6.5  # arcsec: panels 4.4" and 13" wide
PIXEL = 0.055


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def is_real(label):
    return label in REAL


# ---------------------------------------------------------------- drawing the items

def draw_controls(test_mags, real_mags, light, rng, counts=CONTROLS):
    """Indices of the controls: catalogued sources matched to `test_mags` in equal-count bins, and random empty
    positions off (>= 3 deg) and on (< 2 deg) spikes. `light` holds the confirmed-light target table. Returns
    ({kind: [row index of light]}, notes on shortfalls)."""
    sets = np.asarray(light["set"]).astype(str)
    dth = np.asarray(light["dtheta_spike"], float)
    real = np.flatnonzero(sets == "real")
    out, notes = {}, []
    edges = np.quantile(test_mags, np.linspace(0, 1, counts["catalogued"] + 1))
    edges[-1] = np.nextafter(edges[-1], np.inf)  # bins span exactly the range of the test magnitudes
    used, pick = set(), []
    for lo, hi in zip(edges[:-1], edges[1:]):
        pool = [k for k in real if lo <= real_mags[k] < hi and k not in used and np.isfinite(real_mags[k])]
        if not pool:
            notes.append(f"no catalogued source between F158 {lo:.2f} and {hi:.2f}")
            continue
        k = int(rng.choice(pool))
        used.add(k)
        pick.append(k)
    out["catalogued"] = pick
    rand = np.flatnonzero(sets == "random")
    for kind, ok in (("empty_off_spike", dth[rand] >= 3.0), ("empty_on_spike", dth[rand] < 2.0)):
        pool = rand[ok]
        n = counts[kind]
        if len(pool) < n:
            notes.append(f"{kind}: only {len(pool)} candidates")
        out[kind] = [int(k) for k in rng.choice(pool, min(n, len(pool)), replace=False)]
    return out, notes


def codes(n, rng, length=6):
    """`n` distinct random lower-case codes."""
    letters = np.array(list(string.ascii_lowercase))
    got = []
    seen = set()
    while len(got) < n:
        c = "".join(rng.choice(letters, length))
        if c not in seen:
            seen.add(c)
            got.append(c)
    return got


def batches(kinds, rng, size=BATCH_SIZE):
    """Batch number of every item: each kind is shuffled and dealt round-robin, so every batch gets its share of
    each kind; the order within a batch is shuffled later."""
    n = len(kinds)
    n_batches = max(1, int(round(n / size)))
    out = np.empty(n, int)
    start = 0
    for kind in sorted(set(kinds)):
        idx = np.flatnonzero(np.asarray(kinds) == kind)
        idx = idx[rng.permutation(len(idx))]
        out[idx] = (start + np.arange(len(idx))) % n_batches
        start += len(idx)
    return out, n_batches


# ---------------------------------------------------------------- rendering

def _stretch(im):
    med = np.nanmedian(im)
    sig = 1.4826 * np.nanmedian(np.abs(im - med))
    return np.arcsinh((im - med) / (2 * sig if sig > 0 else 1.0))


def _cut(image, x, y, half):
    """A (2 half + 1)^2 window centred on the nearest pixel to (x, y), NaN outside the image."""
    image = np.asarray(image, float)
    xi, yi = int(round(x)), int(round(y))
    out = np.full((2 * half + 1, 2 * half + 1), np.nan)
    y0, x0 = yi - half, xi - half
    ys, xs = slice(max(y0, 0), min(y0 + 2 * half + 1, image.shape[0])), slice(max(x0, 0), min(x0 + 2 * half + 1, image.shape[1]))
    if ys.start < ys.stop and xs.start < xs.stop:
        out[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = image[ys, xs]
    return out


def panel(path, f158, bands):
    """One anonymous panel: `f158` = (residual 4.4", residual 13", data 4.4"); `bands` = {band: image or None}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("gray_r").copy()
    cmap.set_bad("#d8d8e8")
    fig, axes = plt.subplots(2, 3, figsize=(7.8, 5.3))
    images = [*f158, *(bands.get(b) for b in ("F062", "F146", "F213"))]
    titles = ("F158 star-subtracted 4.4\"", "F158 star-subtracted 13\"", "F158 not subtracted 4.4\"",
              "F062 4.4\" (north up)", "F146 4.4\" (north up)", "F213 4.4\" (north up)")
    for ax, im, title in zip(axes.flat, images, titles):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=8, pad=2)
        if im is None or not np.isfinite(im).any():
            ax.text(0.5, 0.5, "no image", ha="center", va="center", fontsize=9, transform=ax.transAxes)
            continue
        ax.imshow(np.ma.masked_invalid(_stretch(im)), origin="lower", cmap=cmap, vmin=-1, vmax=3.5)
        c, n = (im.shape[0] - 1) / 2, im.shape[0]
        a, b = 0.22 * n, 0.12 * n
        ax.plot([c - a, c - b], [c, c], "r-", lw=1)
        ax.plot([c, c], [c + b, c + a], "r-", lw=1)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.95, 0.03, 0.12)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def coverage_of(raw, items):
    """{key: {band: [(exposure, on disk)]}} for every item, from the exposure footprints, as `newzone.measure` does."""
    from matplotlib.path import Path as MPath
    from . import l2vet
    ra, dec = np.array([it["ra"] for it in items]), np.array([it["dec"] for it in items])
    out = {it["key"]: {} for it in items}
    for e in l2vet.read_exposures(raw):
        c = e.polygon.mean(axis=0)
        px, py = l2vet._tangent(e.polygon[:, 0], e.polygon[:, 1], *c)
        x, y = l2vet._tangent(ra, dec, *c)
        local = (Path(raw) / f"{e.name}_cal.asdf").exists()
        for k in np.flatnonzero(MPath(np.c_[px, py]).contains_points(np.c_[x, y], radius=0.0)):
            out[items[k]["key"]].setdefault(e.filter_name, []).append((e.name, local))
    return out


def band_stacks(raw, items, coverage, workers=2):
    """Inverse-variance mean L2 stamp per (item, band), north up, 4.4" wide."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = {}
    for it in items:
        for band, names in coverage[it["key"]].items():
            if band == "F158":
                continue
            for name, local in names:
                if local:
                    jobs.setdefault(name, []).append((it["key"], it["ra"], it["dec"]))
    got = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(N._stamp_worker, [(str(Path(raw) / f"{n}_cal.asdf"), t, HALF_SMALL, PIXEL) for n, t in jobs.items()]):
            for key, name, s, e in res:
                if np.isfinite(s).mean() > 0.5 and np.isfinite(e) and e > 0:
                    got.setdefault((key, name.replace("_cal.asdf", "")[-4:].upper()), []).append((s - np.nanmedian(s), e))
    out = {}
    for k, v in got.items():
        w = np.array([1 / e ** 2 for _, e in v])[:, None, None]
        s = np.array([s for s, _ in v])
        ok = np.isfinite(s)
        out[k] = np.where(ok.any(0), np.nansum(w * np.where(ok, s, 0), 0) / np.maximum((w * ok).sum(0), 1e-30), np.nan)
    return out


def items_from_run(work, vetting_csv, master_path, rng):
    """The 293 detections plus the controls, each with mosaic, star, cut-out position, sky position and kind."""
    det = S._table_read(Path(work) / "residual_detections.parquet")
    light = S._table_read(Path(work) / "confirmed_light_targets.parquet")
    rows = read_rows(vetting_csv)
    test_mags = np.array([float(r["f158_mag_seg"]) for r in rows])
    keys = np.asarray(light["key"]).astype(str)
    real_mags = np.full(len(keys), np.nan)
    sets = np.asarray(light["set"]).astype(str)
    for j, k in enumerate(keys):
        if sets[j] == "real":
            real_mags[j] = float(S.data_flux_to_mag(det["flux"][int(k.split(":")[1])]))
    picked, notes = draw_controls(test_mags, real_mags, light, rng)
    items = [{"kind": "test", "key": r["key"], "ra": float(r["ra"]), "dec": float(r["dec"]), "mosaic": r["mosaic"],
              "star_id": r["star_id"], "x": float(r["x"]), "y": float(r["y"])} for r in rows]
    for kind, idx in picked.items():
        for j in idx:
            k = int(keys[j].split(":")[1])  # the detection the control was drawn from (its own row for "real")
            it = {"kind": kind, "key": str(keys[j]), "ra": float(light["ra"][j]), "dec": float(light["dec"][j]),
                  "mosaic": str(det["mosaic"][k]), "star_id": str(light["star_id"][j])}
            if kind == "catalogued":
                it |= {"x": float(det["x"][k]), "y": float(det["y"][k])}
            items.append(it)
    return items, notes


def render(work, raw, items, coverage, out_dir, codes_, workers=2, log=print):
    """Write `<code>.png` for every item into out_dir/<batch folder> (item["folder"])."""
    import asdf
    stacks = band_stacks(raw, items, coverage, workers)
    small, large = int(round(HALF_SMALL / PIXEL)), int(round(HALF_LARGE / PIXEL))
    by_cut = {}
    for it, code in zip(items, codes_):
        by_cut.setdefault(N.cutout_path(work, it["mosaic"], it["star_id"]), []).append((it, code))
    done = 0
    for path, group in by_cut.items():
        with asdf.open(path, lazy_load=True, memmap=False) as af:
            b = af["provenance"]["pixel_bounds"]
            res, data = np.asarray(af["residual"], float), np.asarray(af["data"], float)
            wcs = af["wcs"]
            for it, code in group:
                if "x" in it:
                    x, y = it["x"] - b["x0"], it["y"] - b["y0"]
                else:
                    x, y = (float(v) for v in wcs.invert(it["ra"], it["dec"], with_bounding_box=False))
                f158 = (_cut(res, x, y, small), _cut(res, x, y, large), _cut(data, x, y, small))
                folder = Path(out_dir) / it["folder"]
                folder.mkdir(parents=True, exist_ok=True)
                panel(folder / f"{code}.png", f158, {band: stacks.get((it["key"], band)) for band in ("F062", "F146", "F213")})
                done += 1
        log(f"  {done}/{len(items)} panels")


def instructions(n_images):
    """The text every reviewer gets, the same for all."""
    table = "\n".join(f"- {k}: {v}" for k, v in CLASSES.items())
    return f"""Each PNG in this folder shows one position in a Roman Space Telescope image, marked by two short red
ticks at the centre of every view. Top row: F158 (1.58 micron) with the nearby bright stars subtracted, at two
scales, and the same F158 before subtraction. The three F158 views share one orientation. Bottom row: the
F062, F146 and F213 bands, north up, where images exist. Some positions show nothing at all.

For each of the {n_images} images, decide what is at the centre, in exactly one of these classes:
{table}

Answer with one line per image and nothing else:
code, class, confidence, reason
where code is the file name without .png, class is one of the names above, confidence is 1 (a guess),
2 (likely) or 3 (sure), and reason is a few words. Add "odd" to the reason if anything looks unusual."""


def build(args):
    rng = np.random.default_rng(SEED)
    out, key_dir = Path(args.out), Path(args.key)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: the set is built once")
    items, notes = items_from_run(args.work, args.vetting, args.master, rng)
    kinds = [it["kind"] for it in items]
    batch, n_batches = batches(kinds, rng)
    codes_ = codes(len(items), rng)
    for it, b in zip(items, batch):
        it["folder"] = f"batch_{b + 1:02d}"
    coverage = coverage_of(args.raw, items)
    render(args.work, args.raw, items, coverage, out, codes_, workers=args.workers)
    for b in range(n_batches):
        folder = out / f"batch_{b + 1:02d}"
        (folder / "INSTRUCTIONS.txt").write_text(instructions(len(list(folder.glob("*.png")))) + "\n", encoding="utf-8")
    key_dir.mkdir(parents=True, exist_ok=True)
    key = {"seed": SEED, "notes": notes, "items": {c: {k: it[k] for k in ("kind", "key", "folder")} for c, it in zip(codes_, items)}}
    path = key_dir / "key.json"
    path.write_text(json.dumps(key, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"items": len(items), "batches": n_batches, "notes": notes,
                      "per_batch": {f"batch_{b + 1:02d}": dict(zip(*np.unique(np.asarray(kinds)[batch == b], return_counts=True)))
                                    for b in range(n_batches)},
                      "key_sha256": S.sha256(path)}, default=int, indent=1))


# ---------------------------------------------------------------- answers and scoring

LINE = re.compile(r"^\s*[`*-]*\s*([a-z]{6})[`*]*\s*[,;|]\s*([^,;|]+?)\s*[,;|]\s*([123])\s*(?:[,;|]\s*(.*))?$")


def parse_answers(text, valid_codes):
    """{code: {class, confidence, reason}} from a reviewer's text; unreadable lines and unknown classes are left out.
    Returns (answers, problems)."""
    names = {k.lower(): k for k in CLASSES}
    out, problems = {}, []
    for line in text.splitlines():
        m = LINE.match(line.strip())
        if not m:
            if line.strip():
                problems.append(line.strip()[:80])
            continue
        code, cls, conf, reason = m.groups()
        cls = names.get(cls.strip().strip('"').lower())
        if code not in valid_codes or cls is None or code in out:
            problems.append(line.strip()[:80])
            continue
        out[code] = {"class": cls, "confidence": int(conf), "reason": (reason or "").strip()}
    return out, problems


def kappa(a, b):
    """Cohen's kappa of two label lists."""
    a, b = list(a), list(b)
    if not a:
        return np.nan
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in labels)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def by_star(rows, stat, n_boot=1000, seed=SEED):
    """`stat(rows)` and its 95% range from resampling the stars the rows belong to."""
    stars = {}
    for r in rows:
        stars.setdefault(r["star_id"], []).append(r)
    groups = list(stars.values())
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = [r for j in rng.integers(0, len(groups), len(groups)) for r in groups[j]]
        draws.append(stat(pick))
    draws = np.array(draws, float)
    draws = draws[np.isfinite(draws)]
    return {"value": float(stat(rows)), "ci95": [float(v) for v in np.percentile(draws, [2.5, 97.5])] if len(draws) else None}


def agreement(rows, first="first", second="blind"):
    """Percent agreement and kappa on real against not real and on the full classes."""
    out = {}
    for name, f in (("real_vs_not", lambda rs: ([is_real(r[first]) for r in rs], [is_real(r[second]) for r in rs])),
                    ("classes", lambda rs: ([r[first] for r in rs], [r[second] for r in rs]))):
        out[name] = {"agreement": by_star(rows, lambda rs, f=f: np.mean([x == y for x, y in zip(*f(rs))])),
                     "kappa": by_star(rows, lambda rs, f=f: kappa(*f(rs)))}
    return out


def majority(row):
    """Real by the majority of the first, blind and (where given) third looks. None for a disputed row
    without a third look: one vote each way decides nothing."""
    if is_real(row["first"]) != is_real(row["blind"]) and not row.get("third"):
        return None
    votes = [is_real(row["first"]), is_real(row["blind"])] + ([is_real(row["third"])] if row.get("third") else [])
    return sum(votes) * 2 > len(votes)


def control_errors(controls):
    """Share of controls answered on the wrong side of real against not real, per kind."""
    out = {}
    for kind in CONTROLS:
        c = [r for r in controls if r["kind"] == kind]
        wrong = [r for r in c if is_real(r["blind"]) != EXPECT_REAL[kind]]
        out[kind] = {"n": len(c), "wrong": len(wrong), "share": len(wrong) / len(c) if c else None,
                     "answers": dict(zip(*np.unique([r["blind"] for r in c], return_counts=True))) if c else {}}
    empty = [r for r in controls if r["kind"].startswith("empty")]
    out["empty_all"] = {"n": len(empty), "wrong": sum(is_real(r["blind"]) for r in empty)}
    out["empty_all"]["share"] = out["empty_all"]["wrong"] / len(empty) if empty else None
    return out


def verdict(errors, revised, kappa_real, first_range=(0.71, 0.86)):
    """The decision fixed in the protocol."""
    cat, emp = errors["catalogued"]["share"], errors["empty_all"]["share"]
    if (cat is not None and cat > 0.2) or (emp is not None and emp > 0.2):
        return "failed: the reviewers missed too many controls; the 79% stays as one unblinded look"
    v = revised["value"]
    if not first_range[0] <= v <= first_range[1] or kappa_real < 0.6:
        return "replace: quote the revised real share and its disagreement range instead of 79%"
    return "keep: the 79% stays, quoted with the blind kappa and the disagreement range"


def score(args):
    key = json.loads(Path(args.key).read_text())["items"]
    rows = {r["key"]: r for r in read_rows(args.vetting)}
    blind, problems = {}, {}
    for f in sorted(Path(args.answers).glob("batch_*.txt")):
        a, p = parse_answers(f.read_text(encoding="utf-8"), set(key))
        blind |= a
        problems[f.name] = p
    third = {}
    if args.third_key and Path(args.third_key).exists():
        tkey = json.loads(Path(args.third_key).read_text())["items"]
        for f in sorted(Path(args.answers).glob("third_*.txt")):
            a, p = parse_answers(f.read_text(encoding="utf-8"), set(tkey))
            problems[f.name] = p
            for code, ans in a.items():
                third[tkey[code]["key"]] = ans
    tests, controls, missing, missing_tests = [], [], [], []
    for code, k in key.items():
        if code not in blind:
            missing.append(code)
            if k["kind"] == "test":
                missing_tests.append(rows[k["key"]]["id"])
            continue
        if k["kind"] == "test":
            r = rows[k["key"]]
            row = {"code": code, "key": k["key"], "id": r["id"], "star_id": r["star_id"], "first": r["class"],
                   "blind": blind[code]["class"], "confidence": blind[code]["confidence"], "reason": blind[code]["reason"]}
            if k["key"] in third:
                row["third"] = third[k["key"]]["class"]
                row["third_reason"] = third[k["key"]]["reason"]
            tests.append(row)
        else:
            controls.append({"code": code, "kind": k["kind"], "key": k["key"], "blind": blind[code]["class"],
                             "reason": blind[code]["reason"]})
    disputed = [r for r in tests if is_real(r["first"]) != is_real(r["blind"])]
    n = len(tests)
    lacking = sorted(r["id"] for r in disputed if not r.get("third"))
    revised = None if lacking or missing_tests else by_star(tests, lambda rs: np.mean([majority(r) for r in rs]))
    errs = control_errors(controls)
    agree = agreement(tests)
    out = {
        "answered": {"tests": n, "controls": len(controls), "missing": missing, "unreadable": problems},
        "first_real_share": float(np.mean([is_real(r["first"]) for r in tests])),
        "blind_real_share": by_star(tests, lambda rs: np.mean([is_real(r["blind"]) for r in rs])),
        "agreement": agree,
        "disputed": len(disputed), "third_looks": sum("third" in r for r in disputed),
        "revised_real_share": revised,
        "disagreement_range": [float(np.mean([is_real(r["first"]) and is_real(r["blind"]) for r in tests])),
                               float(np.mean([is_real(r["first"]) or is_real(r["blind"]) for r in tests]))],
        "control_errors": errs,
        "changed": [r for r in tests if r["first"] != r["blind"]],
        "shortlist": [r for r in tests if r["id"] in ("26077", "257708", "271107", "192921")],
        "odd": [r for r in tests + controls if "odd" in r["reason"].lower() or "odd" in r.get("third_reason", "").lower()],
    }
    if args.third_key and Path(args.third_key).exists():
        tkey = json.loads(Path(args.third_key).read_text())["items"]
        tc = []
        for f in sorted(Path(args.answers).glob("third_*.txt")):
            a, _ = parse_answers(f.read_text(encoding="utf-8"), set(tkey))
            tc += [{"kind": tkey[c]["kind"], "blind": v["class"]} for c, v in a.items() if tkey[c]["kind"] != "test"]
        out["third_control_errors"] = control_errors(tc)
    out["inputs"] = {"key_sha256": S.sha256(args.key), "vetting_sha256": S.sha256(args.vetting),
                     "third_key_sha256": S.sha256(args.third_key) if args.third_key and Path(args.third_key).exists() else None,
                     "answers_sha256": {f.name: S.sha256(f) for f in sorted(Path(args.answers).glob("*.txt"))}}
    out["third_look_missing"] = lacking
    out["blind_answer_missing"] = sorted(missing_tests)  # detections only; a missing control does not block
    if missing_tests or lacking:
        out["verdict"] = "incomplete: " + "; ".join(
            t for t in (f"{len(missing_tests)} detections have no readable blind answer" if missing_tests else "",
                        f"{len(lacking)} disputed detections have no readable third answer" if lacking else "") if t)
    else:
        out["verdict"] = verdict(errs, revised, agree["real_vs_not"]["kappa"]["value"])
    target = Path(args.report)
    target.write_text(json.dumps(S._jsonable(out), indent=1, default=int) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("answered", "first_real_share", "blind_real_share", "revised_real_share",
                                          "disagreement_range", "disputed", "third_looks", "verdict")}, indent=1, default=int))


def third(args):
    """A third-look set: the disputed detections plus `n_controls` controls, re-coded and shuffled."""
    rng = np.random.default_rng(SEED + 3)
    key = json.loads(Path(args.key).read_text())["items"]
    rows = {r["key"]: r for r in read_rows(args.vetting)}
    blind = {}
    for f in sorted(Path(args.answers).glob("batch_*.txt")):
        blind |= parse_answers(f.read_text(encoding="utf-8"), set(key))[0]
    disputed = [c for c, k in key.items() if k["kind"] == "test" and c in blind
                and is_real(rows[k["key"]]["class"]) != is_real(blind[c]["class"])]
    ctrl = [c for c, k in key.items() if k["kind"] != "test"]
    pick = disputed + [str(c) for c in rng.choice(ctrl, min(args.n_controls, len(ctrl)), replace=False)]
    pick = [pick[i] for i in rng.permutation(len(pick))]
    new = codes(len(pick), rng)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    src = Path(args.set)
    n_batches = max(1, int(round(len(pick) / BATCH_SIZE)))
    items = {}
    for j, (old, code) in enumerate(zip(pick, new)):
        folder = out / f"third_{j % n_batches + 1:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{code}.png").write_bytes((src / key[old]["folder"] / f"{old}.png").read_bytes())
        items[code] = {"kind": key[old]["kind"], "key": key[old]["key"], "folder": folder.name}
    for folder in sorted(out.iterdir()):
        (folder / "INSTRUCTIONS.txt").write_text(instructions(len(list(folder.glob("*.png")))) + "\n", encoding="utf-8")
    path = Path(args.third_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": SEED + 3, "items": items}, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"disputed": len(disputed), "controls": len(pick) - len(disputed), "batches": n_batches,
                      "key_sha256": S.sha256(path)}))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m roman_psf.blindlook")
    p.add_argument("step", choices=("build", "third", "score"))
    base = Path("data/processed/fornax-a")
    p.add_argument("--work", default=base / "spikes-detector-long-spikes", type=Path)
    p.add_argument("--raw", default=Path("data/raw/fornax-a"), type=Path)
    p.add_argument("--master", default=base / "catalog/master_l3.parquet", type=Path)
    p.add_argument("--vetting", default=base / "newzone-vetting/_long-spikes/vetting.csv", type=Path)
    p.add_argument("--out", default=base / "newzone-blind/set", type=Path)
    p.add_argument("--set", default=base / "newzone-blind/set", type=Path)
    p.add_argument("--key", default=base / "newzone-blind/key/key.json", type=Path)
    p.add_argument("--third-key", default=base / "newzone-blind/key/third_key.json", type=Path)
    p.add_argument("--answers", default=base / "newzone-blind/answers", type=Path)
    p.add_argument("--report", default=Path("reports/fornax-a-spikes/summary_blind_look.json"), type=Path)
    p.add_argument("--n-controls", default=10, type=int)
    p.add_argument("--workers", default=2, type=int)
    args = p.parse_args(argv)
    if args.step == "build":
        args.key = args.key.parent
    {"build": build, "third": third, "score": score}[args.step](args)


if __name__ == "__main__":
    main()
