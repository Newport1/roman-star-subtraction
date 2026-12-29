"""Bounded Roman WFI product discovery and single-file acquisition from MAST."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


_SUFFIXES = {
    "cal": "_cal.asdf",
    "mosaic": "_coadd.asdf",
    "catalog": "_cat.parquet",
    "segmentation": "_segm.asdf",
}
_KIND_ORDER = {kind: order for order, kind in enumerate(_SUFFIXES)}
_FILTERS = frozenset({"F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"})
_FILENAME = re.compile(r"r[0-9][a-z0-9_-]*\.(?:asdf|parquet)", re.IGNORECASE)
_DETECTOR = re.compile(r"_(wfi(?:0[1-9]|1[0-8]))_", re.IGNORECASE)
_FILTER = re.compile(r"_(f[0-9]{3})_", re.IGNORECASE)


@dataclass(frozen=True)
class Product:
    """One exact science product and its archive metadata."""

    dataset_id: str
    filename: str
    kind: str
    size_bytes: int | None = None
    filter_name: str | None = None
    detector: str | None = None
    sha256: str | None = None

    def __post_init__(self):
        suffix = _SUFFIXES.get(self.kind)
        if not suffix or not _FILENAME.fullmatch(self.filename) or not self.filename.lower().endswith(suffix):
            raise ValueError(f"Invalid Roman {self.kind} product filename: {self.filename!r}")
        if self.size_bytes is not None and self.size_bytes <= 0:
            raise ValueError("Archive size must be positive when supplied.")
        if self.sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("Expected SHA-256 must be 64 lowercase hexadecimal digits.")

    @property
    def stem(self) -> str:
        return self.filename[: -len(_SUFFIXES[self.kind])].lower()


def _mast():
    from astroquery.mast import MastMissions

    return MastMissions(mission="roman_wfi")


def _fields(row):
    keys = row.colnames if hasattr(row, "colnames") else row.keys()
    return {str(key).lower(): row[key] for key in keys if row[key] is not None}


def _value(row, *names):
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip() not in {"", "--"}:
            return value
    return None


def _archive_size(row):
    raw_size = _value(row, "size_bytes", "size", "filesize", "file_size")
    try:
        size = int(raw_size)
    except (TypeError, ValueError):
        return None
    return size if size > 0 else None


def _rank(product):
    return (_KIND_ORDER[product.kind], product.size_bytes is None, product.size_bytes or 0, product.filename)


def _decode_product(row):
    fields = _fields(row)
    filename = str(_value(fields, "filename", "productfilename") or "")
    kind = next((kind for kind, suffix in _SUFFIXES.items() if filename.lower().endswith(suffix)), None)
    if kind is None or not _FILENAME.fullmatch(filename):
        return None

    detector_match = _DETECTOR.search(filename)
    filter_match = _FILTER.search(filename)
    dataset_id = str(_value(fields, "dataset", "fileset", "filesetname", "dataset_id") or "")
    return Product(
        dataset_id=dataset_id or filename[: -len(_SUFFIXES[kind])],
        filename=filename,
        kind=kind,
        size_bytes=_archive_size(fields),
        filter_name=filter_match.group(1).upper() if filter_match else None,
        detector=detector_match.group(1).upper() if detector_match else None,
    )


def _paged_dataset_ids(mast, pattern, *, page_size, limit):
    """Page through every dataset matching `pattern`, up to an optional `limit`."""
    dataset_ids = []
    offset = 0
    while limit is None or offset < limit:
        size = page_size if limit is None else min(page_size, limit - offset)
        rows = list(mast.query_criteria(
            fileSetName=pattern,
            limit=size,
            offset=offset,
            sort_by=["fileSetName"],
            select_cols=["fileSetName", "access"],
            skip_count=True,
        ) or [])
        dataset_ids.extend(str(row["fileSetName"]) for row in rows if row["access"] == "PUBLIC")
        offset += len(rows)
        if len(rows) < size:
            break
    return dataset_ids


def query_field(program=1060, *, filter_name="F158", limit=None, page_size=500, mission=None) -> dict:
    """List every public prompt product of one program and filter.

    Detector and skycell dataset searches are paged until MAST runs out of
    rows, or until the optional per-category `limit`. Returns the decoded
    products and the public datasets for which MAST listed no products.
    This query never transfers science payloads.
    """
    if not 1 <= program <= 99999 or not 1 <= page_size <= 5000 or (limit is not None and limit < 1):
        raise ValueError("Use a valid Roman program number, a page size of 1-5000 and a positive limit.")
    filter_name = filter_name.upper()
    if filter_name not in _FILTERS:
        raise ValueError(f"Unknown WFI imaging filter: {filter_name!r}")

    mast = mission if mission is not None else _mast()
    prefix = f"r{program:05d}"
    filter_token = filter_name.lower()
    patterns = (f"{prefix}*_wfi*_{filter_token}", f"{prefix}_p*_{filter_token}")
    dataset_ids = []
    for pattern in patterns:
        dataset_ids.extend(_paged_dataset_ids(mast, pattern, page_size=page_size, limit=limit))
    dataset_ids = list(dict.fromkeys(dataset_ids))
    if not dataset_ids:
        return {"products": [], "datasets": [], "datasets_without_products": []}

    products = {}
    for row in mast.get_product_list(dataset_ids, batch_size=50):
        product = _decode_product(row)
        if product is None or product.filter_name != filter_name:
            continue
        key = product.filename.lower()
        previous = products.get(key)
        if previous and previous.size_bytes and product.size_bytes and previous.size_bytes != product.size_bytes:
            raise RuntimeError(f"MAST returned conflicting size metadata for {product.filename}.")
        if previous is None or previous.size_bytes is None:
            products[key] = product
    listed = {product.stem for product in products.values()} | {product.dataset_id.lower() for product in products.values()}
    return {
        "products": sorted(products.values(), key=_rank),
        "datasets": dataset_ids,
        "datasets_without_products": sorted(d for d in dataset_ids if d.lower() not in listed),
    }


def query_products(program=1060, *, filter_name="F158", limit=50, page_size=500, mission=None) -> list[Product]:
    """List public prompt products for up to `limit` detector and skycell datasets each (None for all).

    Ranking is by product kind and reported size within the returned sample.
    This query never transfers science payloads.
    """
    return query_field(program, filter_name=filter_name, limit=limit, page_size=page_size, mission=mission)["products"]


def companion_products(primary: Product, products) -> list[Product]:
    """Return the catalog and segmentation map for this exact image stem."""
    return sorted(
        (
            product
            for product in products
            if product.kind in {"catalog", "segmentation"} and product.stem == primary.stem
        ),
        key=_rank,
    )


def write_manifest(products, path: str | Path, *, extra: dict | None = None) -> None:
    """Write a reproducible product manifest independently of archive payloads.

    `extra` adds informational keys, such as the query and the datasets MAST
    listed without products; readers ignore them.
    """
    document = {"schema_version": 1, **(extra or {}),
                "products": [asdict(product) for product in sorted(products, key=_rank)]}
    _write_json_atomic(document, path)


def _write_json_atomic(document, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            json.dump(document, temporary, indent=2)
            temporary.write("\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def read_manifest(path: str | Path) -> list[Product]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError("Unsupported archive product manifest schema.")
    return [Product(**row) for row in document["products"]]


def _fingerprint(path: Path, product: Product) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular archive file at {path}.")
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if product.size_bytes is not None and size != product.size_bytes:
            raise ValueError(f"{product.filename}: expected {product.size_bytes} bytes, found {size}.")
        signature = b"PAR1" if product.kind == "catalog" else b"#ASDF "
        if stream.read(len(signature)) != signature:
            raise ValueError(f"{product.filename}: invalid science file signature.")
        stream.seek(0)
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if product.sha256 is not None and sha256 != product.sha256:
        raise ValueError(f"{product.filename}: SHA-256 differs from the pinned archive manifest.")
    return {"sha256": sha256, "bytes": size}


def download_product(product: Product, raw_dir: str | Path, *, mission=None) -> dict:
    """Download one exact archive filename and never overwrite an existing file."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / product.filename
    record = {**asdict(product), "path": str(target.resolve())}
    if target.exists() or target.is_symlink():
        return {**record, **_fingerprint(target, product), "reused": True}

    mast = mission if mission is not None else _mast()
    with TemporaryDirectory(prefix="mast-", dir=raw_dir) as staging_dir:
        temporary = Path(staging_dir) / product.filename
        status, message, _ = mast.download_file(product.filename, local_path=temporary, cache=False, verbose=False)
        if status != "COMPLETE":
            raise RuntimeError(f"MAST failed to download {product.filename}: {message or status}")
        fingerprint = _fingerprint(temporary, product)
        try:
            if os.name == "nt":
                temporary.rename(target)  # Windows rejects an existing destination.
            else:
                os.link(temporary, target)  # Atomic, no-clobber publication on POSIX.
        except FileExistsError:
            if _fingerprint(target, product) != fingerprint:
                raise ValueError(f"Archive path already exists with different bytes: {target}") from None
            return {**record, **fingerprint, "reused": True}
    return {**record, **fingerprint, "reused": False}


def product_level(product: Product) -> str:
    """L2 for per-detector products, L3 for skycell products."""
    return "L2" if product.detector else "L3"


def select_products(products, *, kinds=None, levels=None) -> list[Product]:
    kinds = {kind.lower() for kind in kinds} if kinds else None
    levels = {level.upper() for level in levels} if levels else None
    return [
        product for product in products
        if (kinds is None or product.kind in kinds) and (levels is None or product_level(product) in levels)
    ]


def _read_receipts(path: Path) -> dict:
    if not path.exists():
        return {}
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 1:
        raise ValueError("Unsupported receipts schema.")
    # A failure keeps the digest it was checked against, so a later run still verifies against it.
    entries = {entry["filename"].lower(): entry for entry in document.get("failures", []) if entry.get("sha256")}
    entries.update({entry["filename"].lower(): entry for entry in document.get("files", [])})
    return entries


def _merge_duplicates(products) -> list[Product]:
    """One product per filename, keeping every size and digest constraint given for it."""
    merged = {}
    for product in products:
        key = product.filename.lower()
        kept = merged.get(key)
        if kept is None:
            merged[key] = product
            continue
        fields = asdict(kept)
        for name in ("size_bytes", "sha256"):
            ours, theirs = fields[name], getattr(product, name)
            if isinstance(ours, str) and isinstance(theirs, str):
                ours, theirs = ours.lower(), theirs.lower()
            if ours is not None and theirs is not None and ours != theirs:
                raise ValueError(f"Manifests disagree on {name} for {product.filename}.")
            if fields[name] is None:
                fields[name] = getattr(product, name)
        merged[key] = Product(**fields)
    return list(merged.values())


def bulk_download(products, raw_dir: str | Path, receipts_path: str | Path, *, workers=4, retries=4,
                  backoff_seconds=5.0, min_free_bytes=0, mission_factory=None, sleep=None, log=print) -> dict:
    """Download many exact products, resumably, and record a receipt for each.

    A file already on disk is kept and verified: against the SHA-256 in an
    earlier receipt when there is one, otherwise against the reported size
    and file signature. New transfers are verified the same way before they
    are published. Transient failures are retried with exponential backoff.
    The receipts manifest is rewritten after every file, so an interrupted
    run resumes where it stopped. Failures are recorded, not raised.
    """
    import shutil
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from datetime import datetime, timezone

    raw_dir = Path(raw_dir)
    receipts_path = Path(receipts_path)
    raw_dir.mkdir(parents=True, exist_ok=True)
    sleep = sleep or time.sleep
    mission_factory = mission_factory or _mast
    previous = _read_receipts(receipts_path)
    products = _merge_duplicates(products)

    pending_bytes = sum(product.size_bytes or 0 for product in products
                        if not (raw_dir / product.filename).exists())
    free = shutil.disk_usage(raw_dir).free
    if free - pending_bytes < min_free_bytes:
        raise RuntimeError(
            f"Download needs {pending_bytes / 1e9:.1f} GB with {free / 1e9:.1f} GB free; "
            f"that would leave less than the {min_free_bytes / 1e9:.1f} GB floor."
        )

    local = threading.local()
    lock = threading.Lock()
    results = {key: entry for key, entry in previous.items() if entry.get("status") == "ok"}
    # Records for files outside this selection are carried over, digests included.
    selected = {product.filename.lower() for product in products}
    failures = {key: entry for key, entry in previous.items()
                if entry.get("status") == "failed" and key not in selected}

    def mission():
        if not hasattr(local, "mast"):
            local.mast = mission_factory()
        return local.mast

    def save():
        files = sorted(results.values(), key=lambda entry: entry["filename"])
        _write_json_atomic({
            "schema_version": 1,
            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "raw_dir": str(raw_dir.resolve()),
            "files": files,
            "failures": sorted(failures.values(), key=lambda entry: entry["filename"]),
        }, receipts_path)

    def fetch(product):
        key = product.filename.lower()
        earlier = previous.get(key)
        pinned = product
        if product.sha256 is None and earlier and earlier.get("sha256"):
            pinned = Product(**{**asdict(product), "sha256": earlier["sha256"]})
        target = raw_dir / product.filename
        for attempt in range(retries + 1):
            existed = target.exists()
            try:
                record = download_product(pinned, raw_dir, mission=mission())
                return {**record, "level": product_level(product), "status": "ok", "attempts": attempt + 1}
            except Exception as error:  # noqa: BLE001 - recorded per file
                if existed or attempt == retries:
                    return {**asdict(pinned), "status": "failed", "attempts": attempt + 1,
                            "error": f"{type(error).__name__}: {error}"}
                sleep(backoff_seconds * 2 ** attempt)

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, product) for product in products]
        for future in as_completed(futures):
            entry = future.result()
            with lock:
                key = entry["filename"].lower()
                done += 1
                if entry["status"] == "ok":
                    results[key] = entry
                    failures.pop(key, None)
                else:
                    results.pop(key, None)  # a stale success must not outlive a failed check
                    failures[key] = entry
                save()
            if log:
                state = "reused" if entry.get("reused") else entry["status"]
                log(f"[{done}/{len(products)}] {state} {entry['filename']}")
    with lock:
        save()
    return {"ok": len([p for p in products if p.filename.lower() in results]),
            "failed": sorted(key for key in failures if key in selected), "receipts": str(receipts_path)}
