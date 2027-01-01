"""Full Fornax A reproduction. Not part of the synthetic unit suite."""

import pytest


@pytest.mark.data
def test_fornax_a_subtraction_requires_archive_products():
    """The published Fornax A numbers need catalogs and mosaics that are not in Git.

    Marked ``data`` so CI and a fresh clone skip this check instead of deleting
    it. A clone of this repository cannot rebuild the published subtraction
    result. See CONTRIBUTING.md for the manual workflow.
    """
    pytest.skip(
        "Full Fornax A reproduction is a manual workflow that needs ~13 GB of "
        "catalogs and ~47 GB of mosaics. This snapshot has no automated check "
        "that rebuilds the published numbers."
    )
