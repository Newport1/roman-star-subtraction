"""Skip archive-scale tests unless the Fornax A products are on disk."""

from pathlib import Path

import pytest

DATA_ROOT = Path("data/raw/fornax-a")
SKIP_DATA = pytest.mark.skip(
    reason=(
        "Needs Fornax A catalogs and mosaics (~13 GB catalogs + ~47 GB mosaics). "
        "These products are not in Git. CI runs the synthetic tests only."
    )
)


def pytest_collection_modifyitems(config, items):
    have_data = DATA_ROOT.is_dir() and any(DATA_ROOT.iterdir())
    for item in items:
        if "data" in item.keywords:
            if not have_data:
                item.add_marker(SKIP_DATA)
        elif "synthetic" not in item.keywords:
            item.add_marker(pytest.mark.synthetic)
