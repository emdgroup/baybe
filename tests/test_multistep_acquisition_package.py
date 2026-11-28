"""Structural tests for the acquisition package."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_acquisition_package_has_focused_modules():
    """Each acquisition concern lives in its own module."""
    from baybe.multistep import acquisition

    package_dir = Path(acquisition.__file__).parent
    assert package_dir.name == "acquisition"
    for module in ("base", "graph_aware", "scoring", "stock"):
        assert (package_dir / f"{module}.py").exists()
    for package in ("kgfn", "mrei"):
        assert (package_dir / package / "__init__.py").exists()
    assert not (package_dir.parent / "acquisition.py").exists()
    assert not (package_dir.parent / "kgfn").exists()
    assert not (package_dir.parent / "mrei").exists()


def test_acquisition_package_exposes_its_public_contract():
    """The package re-exports the acquisition API used by the campaign."""
    from baybe.multistep.acquisition import (
        CostMode,
        GraphAwareAcquisitionProtocol,
        ScoreScale,
        recommend_graph_aware,
        recommend_stock,
        select_scored_actions,
    )

    assert GraphAwareAcquisitionProtocol.__module__ == (
        "baybe.multistep.acquisition.base"
    )
    assert recommend_graph_aware.__module__ == (
        "baybe.multistep.acquisition.graph_aware"
    )
    assert select_scored_actions.__module__ == (
        "baybe.multistep.acquisition.graph_aware"
    )
    assert recommend_stock.__module__ == "baybe.multistep.acquisition.stock"
    assert CostMode is not None
    assert ScoreScale is not None


def test_acquisition_package_imports_first_without_a_cycle():
    """A fresh interpreter can import the acquisition package on its own."""
    result = subprocess.run(
        [sys.executable, "-c", "import baybe.multistep.acquisition"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
