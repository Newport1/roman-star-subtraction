"""Roman WFI archive, validation, and optics commands."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import tomllib


def _json_path(value):
    path = Path(value)
    if path.suffix.lower() != ".json":
        raise argparse.ArgumentTypeError("Use a .json path for metadata output")
    return path


def _parser():
    parser = argparse.ArgumentParser(prog="python -m roman_psf", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    archive = commands.add_parser("archive", help="List public products or fetch one exact file")
    archive_commands = archive.add_subparsers(dest="archive_command", required=True)
    find = archive_commands.add_parser("list", help="Query metadata only")
    find.add_argument("--program", type=int, default=1060)
    find.add_argument("--filter", default="F158")
    find.add_argument("--limit", type=int, default=None,
                      help="Optional cap on datasets per category; by default every page is listed")
    find.add_argument("--page-size", type=int, default=500, help="Datasets per MAST search request")
    find.add_argument("--manifest", type=_json_path, required=True)
    fetch = archive_commands.add_parser("fetch", help="Download exactly one file from a product manifest")
    fetch.add_argument("--manifest", type=Path, required=True)
    fetch.add_argument("--filename", required=True)
    fetch.add_argument("--raw", type=Path, default=Path("data/raw"))
    fetch.add_argument("--receipt", type=_json_path, required=True)
    bulk = archive_commands.add_parser("bulk", help="Resumably download every selected product in a manifest")
    bulk.add_argument("--manifest", type=Path, action="append", required=True,
                      help="Product manifest from archive list; can be repeated")
    bulk.add_argument("--kind", action="append", choices=["cal", "mosaic", "catalog", "segmentation"],
                      required=True, help="Product kind to download; can be repeated")
    bulk.add_argument("--level", action="append", choices=["L2", "L3"],
                      help="Restrict to L2 detector or L3 skycell products; can be repeated")
    bulk.add_argument("--raw", type=Path, default=Path("data/raw"))
    bulk.add_argument("--receipts", type=_json_path, required=True)
    bulk.add_argument("--workers", type=int, default=4)
    bulk.add_argument("--retries", type=int, default=4)
    bulk.add_argument("--min-free-gb", type=float, default=150.0,
                      help="Refuse to start if the download would leave less free space than this")
    bulk.add_argument("--dry-run", action="store_true", help="Report the selection and size only")

    catalog = commands.add_parser("catalog", help="Build and cross-match the field source catalog")
    catalog_commands = catalog.add_subparsers(dest="catalog_command", required=True)
    build = catalog_commands.add_parser("build", help="Deduplicate L3 skycell catalogs and merge the bands")
    build.add_argument("--raw", type=Path, default=Path("data/raw/fornax-a"))
    build.add_argument("--output", type=Path, default=Path("data/processed/fornax-a/catalog"))
    build.add_argument("--receipts", type=Path, action="append", default=[],
                       help="Download receipts providing input SHA-256 digests; can be repeated")
    build.add_argument("--program", type=int, default=1060)
    build.add_argument("--dedupe-radius", type=float, default=0.15, help="arcsec")
    build.add_argument("--band-radius", type=float, default=0.2, help="arcsec")
    build.add_argument("--band", action="append", help="Bands to merge (default all four); can be repeated")
    xmatch = catalog_commands.add_parser("xmatch", help="Query external catalogs and match them to the master")
    xmatch.add_argument("--catalog", type=Path, default=Path("data/processed/fornax-a/catalog"))
    xmatch.add_argument("--cache", type=Path, default=Path("data/external/fornax-a"))
    xmatch.add_argument("--survey", action="append",
                        choices=["gaia", "simbad", "ned", "legacy", "vizier"],
                        help="Limit to these services; default all")
    xmatch.add_argument("--refresh", action="store_true", help="Query again instead of using the cache")
    xmatch.add_argument("--field", help="Query box ra_min,ra_max,dec_min,dec_max in deg (default: Fornax A, program 1060)")
    report = catalog_commands.add_parser("report", help="First-look statistics, figures, leads and stamps")
    report.add_argument("--catalog", type=Path, default=Path("data/processed/fornax-a/catalog"))
    report.add_argument("--cache", type=Path, default=Path("data/external/fornax-a"))
    report.add_argument("--raw", type=Path, default=Path("data/raw/fornax-a"))
    report.add_argument("--output", type=Path, default=Path("reports/fornax-a-firstlook"))
    report.add_argument("--receipts", type=Path, action="append",
                        help="Download receipts with the F158 mosaic digests (default: the Fornax A mosaic receipts; "
                             "mosaics they do not list are hashed)")
    digests = catalog_commands.add_parser("digests", help="Verify and label input digests of an existing manifest")
    digests.add_argument("--catalog", type=Path, default=Path("data/processed/fornax-a/catalog"))
    digests.add_argument("--raw", type=Path, default=Path("data/raw/fornax-a"))
    digests.add_argument("--receipts", type=Path, action="append", default=[])
    tns = catalog_commands.add_parser("tns", help="Cross-match the leads and the field with TNS (public search)")
    tns.add_argument("--catalog", type=Path, default=Path("data/processed/fornax-a/catalog/master_l3_xmatch.parquet"))
    tns.add_argument("--cache", type=Path, default=Path("data/external/fornax-a/tns"))
    tns.add_argument("--external", type=Path, default=Path("data/external/fornax-a"))
    tns.add_argument("--leads", type=Path, default=Path("reports/fornax-a-firstlook/leads"))
    tns.add_argument("--output", type=Path, default=Path("reports/fornax-a-firstlook/tns.json"))
    l2vet = catalog_commands.add_parser("l2vet", help="Vet every lead in the individual L2 exposures")
    l2vet.add_argument("--leads", type=Path, default=Path("reports/fornax-a-firstlook/leads"))
    l2vet.add_argument("--raw", type=Path, default=Path("data/raw/fornax-a"))
    l2vet.add_argument("--catalog", type=Path, default=Path("data/processed/fornax-a/catalog/master_l3_xmatch.parquet"))
    l2vet.add_argument("--output", type=Path, default=Path("reports/fornax-a-firstlook/l2vet"))
    l2vet.add_argument("--cal-rows", type=Path, default=None,
                       help="CSV of image-stage (forced photometry on _cal) rows to use where available")
    l2cal = catalog_commands.add_parser(
        "l2cal", help="Download _cal images for the top leads (budgeted) and run forced photometry with DQ")
    l2cal.add_argument("--leads", type=Path, default=Path("reports/fornax-a-firstlook/leads"))
    l2cal.add_argument("--raw", type=Path, default=Path("data/raw/fornax-a"))
    l2cal.add_argument("--rows", type=Path, default=Path("reports/fornax-a-firstlook/l2vet/per_exposure_catalogue.csv"))
    l2cal.add_argument("--manifest", type=Path, action="append",
                       default=[Path(f"data/processed/fornax-a/mast-1060-{b}.json") for b in ("f062", "f146", "f158", "f213")])
    l2cal.add_argument("--receipts", type=Path, default=Path("data/processed/fornax-a/receipts-l2-cal.json"))
    l2cal.add_argument("--output", type=Path, default=Path("reports/fornax-a-firstlook/l2vet/per_exposure_image.csv"))
    l2cal.add_argument("--budget-gb", type=float, default=55.0)
    l2cal.add_argument("--min-free-gb", type=float, default=150.0)
    l2cal.add_argument("--include", default="", help="Comma-separated extra lead keys checked on a subset of exposures")
    l2cal.add_argument("--per-band", type=int, default=6)
    l2cal.add_argument("--include-all", default="", help="Comma list of leads to measure in every exposure")
    l2cal.add_argument("--subset-budget-gb", type=float, default=40.0)
    drop = catalog_commands.add_parser("dropouts", help="Four-band matched photometry of band-dropout leads")
    drop.add_argument("--target", action="append", default=[], metavar="ID:RA:DEC")
    drop.add_argument("--raw", type=Path, default=Path("data/raw/fornax-a"))
    drop.add_argument("--catalog", type=Path, default=Path("data/processed/fornax-a/catalog/master_l3_xmatch.parquet"))
    drop.add_argument("--cal-rows", type=Path, default=Path("reports/fornax-a-firstlook/l2vet/per_exposure_image.csv"))
    drop.add_argument("--output", type=Path, default=Path("reports/fornax-a-firstlook/dropouts"))
    drop.add_argument("--no-population", action="store_true", help="Skip the forced count of similar sources")
    cand = catalog_commands.add_parser("candidates", help="Pixel-level light curves and motion of variable/moving leads")
    cand.add_argument("--lead-key", action="append", default=[], help="Lead key; can be repeated")
    cand.add_argument("--solar-system", action="append", default=[], help="Lead key to check against SkyBoT/Horizons")
    cand.add_argument("--leads", type=Path, default=Path("reports/fornax-a-firstlook/leads"))
    cand.add_argument("--raw", type=Path, default=Path("data/raw/fornax-a"))
    cand.add_argument("--cal-rows", type=Path, default=Path("reports/fornax-a-firstlook/l2vet/per_exposure_image.csv"))
    cand.add_argument("--cache", type=Path, default=Path("data/external/fornax-a/solar-system"))
    cand.add_argument("--output", type=Path, default=Path("reports/fornax-a-firstlook/candidates"))
    archival = catalog_commands.add_parser(
        "archival", help="Archival cut-outs and forced photometry at lead positions (cached downloads)")
    archival.add_argument("--lead", action="append", default=[], metavar="ID:RA:DEC",
                          help="Lead as source_id:ra:dec (default: the two Fornax A leads); can be repeated")
    archival.add_argument("--cache", type=Path, default=Path("data/external/fornax-a/archival"))
    archival.add_argument("--legacy", type=Path, default=Path("data/external/fornax-a/legacy_dr10.parquet"))
    archival.add_argument("--catalog", type=Path, default=Path("data/processed/fornax-a/catalog/master_l3_xmatch.parquet"))
    archival.add_argument("--raw", type=Path, default=Path("data/raw/fornax-a"))
    archival.add_argument("--output", type=Path, default=Path("reports/fornax-a-archival"))

    inspect = commands.add_parser("inspect", help="Validate an L2 ASDF and summarize its DQ and GWCS")
    inspect.add_argument("exposure", type=Path)
    inspect.add_argument("--output", type=_json_path, required=True)

    grid = commands.add_parser("grid", help="Simulate the configured filters and detector positions")
    compare = commands.add_parser("compare", help="Compare STPSF against stars in one native L2 exposure")
    compare.add_argument("exposure", type=Path)
    compare.add_argument("--source-kind", choices=["commissioning", "simulated"], required=True)
    compare.add_argument("--center", nargs=2, type=float, action="append", metavar=("X", "Y"),
                         help="Override selection with a zero-based L2 coordinate. Can be repeated.")
    for command in (grid, compare):
        command.add_argument("--output", type=Path, required=True,
                             help="New directory to publish the completed run")
        command.add_argument("--config", type=Path, default=Path("configs/fornax-a.toml"))
        command.add_argument("--reference", type=Path, help="Unpacked STPSF data, defaults to STPSF_PATH")

    spikes = commands.add_parser("spikes", help="Bright-star PSF and diffraction-spike subtraction (F158 L3)")
    spikes_commands = spikes.add_subparsers(dest="spikes_command", required=True)
    steps = {
        "model": "Build the STPSF sky model, the empirical stack, the smooth correction and the hold-out test",
        "fit": "Fit every bright star in every F158 mosaic",
        "validate": "Injection-recovery and false-positive checks; derive the trust-radius rule",
        "validate-sparse": "Injection-recovery with at most 2 injected sources per realisation (writes *_sparse)",
        "geometry": "Sample every mosaic's old-mask geometry on a 5 px grid (for usable area under any rule)",
        "confirmed-light": "Share of the new-zone detections whose light is seen in F146/F213 (not a purity)",
        "confirmed-light-estimate": "Recompute that share from the stored forced photometry",
        "baseline": "Hold-out test of a detector-dependent, drizzled STPSF baseline against the hybrid model",
        "detector-holdout": "Build the model on the detector-dependent STPSF from half A and test it on half B",
        "detector-model": "Production detector-STPSF model in a new --work, from the run in --transfer-from",
        "transfer": "Hold-out stars fitted with another field's correction and stack (--transfer-from)",
        "stats": "Independent trust-radius test (hash split of stars) and bootstrap by star",
        "products": "Write star-subtracted cut-outs, detect sources in the newly usable zones, list leads",
        "newzone": "Vet the uncatalogued new-zone detections: all bands, streaks, classes, shortlist",
        "report": "Write the report figures, tables and numbers",
        "all": "Run every step in order",
    }
    for name, text in steps.items():
        step = spikes_commands.add_parser(name, help=text)
        step.add_argument("--raw", type=Path, default=Path("data/raw/fornax-a"))
        step.add_argument("--master", type=Path, default=Path("data/processed/fornax-a/catalog/master_l3.parquet"))
        step.add_argument("--external", type=Path, default=Path("data/external/fornax-a"))
        step.add_argument("--work", type=Path, default=Path("data/processed/fornax-a/spikes"),
                          help="Large outputs (outside Git)")
        step.add_argument("--report", type=Path, default=Path("reports/fornax-a-spikes"))
        step.add_argument("--receipts", type=Path, action="append",
                          default=[Path("data/processed/fornax-a/receipts-f158-mosaics.json")])
        step.add_argument("--reference", type=Path, help="Unpacked STPSF data, defaults to STPSF_PATH")
        step.add_argument("--workers", type=int, default=6)
        step.add_argument("--n-boot", type=int, default=500, help="Bootstrap resamples (stats step)")
        step.add_argument("--transfer-from", type=Path, default=Path("data/processed/fornax-a/spikes"),
                          help="Work directory of the field whose model is transferred (transfer step)")
        step.add_argument("--min-free-gb", type=float, default=100.0,
                          help="Refuse to write cut-outs if less free space would remain")
        if name == "newzone":
            step.add_argument("--newzone-output", type=Path, default=Path("data/processed/fornax-a/newzone-vetting"))
            step.add_argument("--classes", type=Path, default=Path("configs/fornax-a-newzone-classes.json"),
                              help="Visual class of every detection, and the shortlist")
            step.add_argument("--remeasure", action="store_true", help="Repeat the photometry even if it is stored")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "archive":
            _run_archive(args)
        elif args.command == "catalog":
            _run_catalog(args)
        elif args.command == "spikes":
            from .spikes import run_cli
            run_cli(args)
        else:
            _run_workflow(args)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"roman_psf: {error}", file=sys.stderr)
        return 1
    return 0


def _run_archive(args):
    from .archive import (bulk_download, download_product, query_field, read_manifest, select_products,
                          write_manifest)

    if args.archive_command == "list":
        field = query_field(args.program, filter_name=args.filter, limit=args.limit, page_size=args.page_size)
        products = field["products"]
        write_manifest(products, args.manifest, extra={
            "query": {"program": args.program, "filter": args.filter.upper(), "limit": args.limit},
            "dataset_count": len(field["datasets"]),
            "datasets_without_products": field["datasets_without_products"],
        })
        print(f"{len(products)} products from {len(field['datasets'])} datasets written to {args.manifest}; "
              f"{len(field['datasets_without_products'])} datasets have no listed products")
    elif args.archive_command == "bulk":
        products = [product for manifest in args.manifest for product in read_manifest(manifest)]
        selected = select_products(products, kinds=args.kind, levels=args.level)
        total = sum(product.size_bytes or 0 for product in selected)
        print(f"{len(selected)} products selected, {total / 1e9:.2f} GB reported")
        if args.dry_run:
            return
        summary = bulk_download(selected, args.raw, args.receipts, workers=args.workers, retries=args.retries,
                                min_free_bytes=int(args.min_free_gb * 1e9))
        print(f"{summary['ok']} verified, {len(summary['failed'])} failed; receipts in {summary['receipts']}")
        if summary["failed"]:
            raise RuntimeError("Some products failed: " + ", ".join(summary["failed"]))
    else:
        import json

        products = [product for product in read_manifest(args.manifest)
                    if product.filename == args.filename]
        if len(products) != 1:
            raise ValueError(f"Manifest must contain one exact match for {args.filename!r}")
        receipt = download_product(products[0], args.raw)
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(receipt["path"])


def _run_catalog(args):
    if args.catalog_command == "build":
        from .catalogs import build_master

        extra = {"bands": tuple(b.upper() for b in args.band)} if args.band else {}
        build_master(args.raw, args.output, receipts=args.receipts, dedupe_radius=args.dedupe_radius,
                     band_radius=args.band_radius, program=args.program, **extra)
    elif args.catalog_command == "report":
        from .firstlook import run_firstlook

        receipts = args.receipts
        if receipts is None:
            default = Path("data/processed/fornax-a/receipts-f158-mosaics.json")
            receipts = [default] if default.exists() else []
        run_firstlook(args.catalog, args.cache, args.raw, args.output, receipts=receipts)
    elif args.catalog_command == "tns":
        from .external import FIELD
        from .tns import run_tns

        run_tns(args.catalog, args.cache, args.leads, args.output, field=FIELD, external_dir=args.external)
    elif args.catalog_command == "l2vet":
        from .l2vet import read_cal_rows, run_l2vet

        cal_rows = read_cal_rows(args.cal_rows) if args.cal_rows else None
        summary = run_l2vet(args.leads, args.raw, args.output, catalog_path=args.catalog, cal_rows=cal_rows)
        for name, counts in summary["counts_by_list"].items():
            print(name, counts)
    elif args.catalog_command == "l2cal":
        from .l2vet import run_cal_stage

        print(run_cal_stage(args.leads, args.raw, args.rows, args.manifest, args.receipts, args.output,
                            budget_gb=args.budget_gb, min_free_gb=args.min_free_gb,
                            include=[k for k in args.include.split(",") if k], per_band=args.per_band, include_all=[k for k in args.include_all.split(",") if k],
                            subset_budget_gb=args.subset_budget_gb))
    elif args.catalog_command == "dropouts":
        from .dropouts import run_dropouts
        from .l2vet import read_cal_rows

        targets = [(t.split(":")[0], float(t.split(":")[1]), float(t.split(":")[2])) for t in args.target] or [
            ("1944921", 50.603252100153725, -37.60190311545539), ("1944946", 50.58396278194158, -37.60428549794824)]
        rows = read_cal_rows(args.cal_rows) if args.cal_rows.exists() else None
        results, _ = run_dropouts(targets, args.raw, args.catalog, args.output, cal_rows=rows,
                                  receipts=sorted(Path("data/processed/fornax-a").glob("receipts-*mosaics.json")),
                                  population=not args.no_population)
        print(json.dumps({k: {b: v.get("mag_ab", v.get("limit5_ab")) for b, v in t["bands"].items()}
                          for k, t in results["targets"].items()}, default=float))
    elif args.catalog_command == "candidates":
        from .candidates import run_candidates
        from .l2vet import read_cal_rows

        results = run_candidates(args.leads, read_cal_rows(args.cal_rows), args.raw, args.output, args.lead_key,
                                 cache_dir=args.cache, check_solar_system_for=set(args.solar_system),
                                 receipts=sorted(Path("data/processed/fornax-a").glob("receipts-l2-cal*.json")))
        for key, r in results.items():
            print(key, r["variability"]["verdict"], "|", r["motion"].get("rate_arcsec_per_hour"),
                  r["motion"].get("significance"))
    elif args.catalog_command == "archival":
        from .archival import LEADS, run_archival

        leads = LEADS
        if args.lead:
            leads = {}
            for text in args.lead:
                ident, ra, dec = text.split(":")
                leads[ident] = (float(ra), float(dec))
        manifest = run_archival(leads, args.cache, args.raw, args.output, legacy_path=args.legacy,
                                catalog_path=args.catalog,
                                receipts=sorted(Path("data/processed/fornax-a").glob("receipts-*mosaics.json")))
        for lead, info in manifest["leads"].items():
            print(lead, f"{info['measurements']} measurements, {info['detections']} detections")
        print(f"{len(manifest['failures'])} failures; {manifest['downloaded_bytes_this_run'] / 1e6:.0f} MB downloaded")
    elif args.catalog_command == "digests":
        from .catalogs import refresh_manifest_digests

        manifest = refresh_manifest_digests(args.catalog / "master_l3.json", args.raw, receipts=args.receipts)
        sources = [entry["sha256_source"] for entry in manifest["inputs"]]
        print(f"{len(sources)} inputs: {sources.count('receipt')} verified against receipts, "
              f"{sources.count('computed')} hashed without a receipt; output digest unchanged")
    else:
        from .external import FIELD, crossmatch_field

        if args.field:
            ra0, ra1, d0, d1 = (float(v) for v in args.field.split(","))
            # FIELD is the module's query box; every query reads it at call time.
            FIELD.update(ra_min=ra0, ra_max=ra1, dec_min=d0, dec_max=d1)
        crossmatch_field(args.catalog, args.cache, surveys=args.survey, refresh=args.refresh)


def _run_workflow(args):
    from .workflows import compare_l2, inspect_l2, run_grid

    if args.command == "inspect":
        inspect_l2(args.exposure, args.output)
        print(args.output)
        return
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    target = args.output
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Choose a new run output directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".roman-psf-", dir=target.parent) as directory:
        staged = Path(directory) / "output"
        if args.command == "grid":
            run_grid(config, staged, args.reference)
        else:
            result = compare_l2(args.exposure, config, staged, source_kind=args.source_kind,
                                centers=args.center, reference=args.reference)
        staged.rename(target)
    if args.command == "grid":
        print(args.output / "grid.json")
    else:
        print(f"{len(result['stars'])} stellar fits written to {args.output / 'comparison.json'}")


if __name__ == "__main__":
    raise SystemExit(main())
