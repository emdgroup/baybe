"""Structural tests for the consolidated KGFN package."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_gain_module_exposes_the_pkgfn_core():
    """The gain mathematics lives in exactly one importable module."""
    from baybe.multistep.acquisition.kgfn.gain import (
        _GainContext,
        _make_gain_context,
        _validate_gain_models,
        compute_pkgfn_gain,
    )

    assert callable(_make_gain_context)
    assert callable(_validate_gain_models)
    assert _GainContext.__module__ == "baybe.multistep.acquisition.kgfn.gain"
    assert compute_pkgfn_gain.__module__ == "baybe.multistep.acquisition.kgfn.gain"


def test_reference_module_exposes_sampling_and_seeding():
    """The paper search set and its deterministic seed live together."""
    from baybe.multistep.acquisition.kgfn.references import (
        _derive_seed,
        _make_paper_search_set,
    )

    assert _derive_seed(0, "references") == _derive_seed(0, "references")
    assert (
        _make_paper_search_set.__module__
        == "baybe.multistep.acquisition.kgfn.references"
    )


def test_search_profile_lives_in_one_configuration_module():
    """The numerical pKGFN settings live in a dedicated module."""
    from baybe.multistep.acquisition.kgfn.config import TerminalSearchProfile

    assert TerminalSearchProfile.__module__ == "baybe.multistep.acquisition.kgfn.config"
    assert TerminalSearchProfile().reference_num_samples == 512


def test_gain_has_no_clamping_switch():
    """The removed legacy path leaves no clamping option in the gain API."""
    import inspect

    from baybe.multistep.acquisition.kgfn.gain import (
        _make_gain_context,
        compute_pkgfn_gain,
    )

    assert "clamp_nonnegative" not in inspect.signature(compute_pkgfn_gain).parameters
    assert "clamp_nonnegative" not in inspect.signature(_make_gain_context).parameters


def test_direct_module_lives_in_the_kgfn_package():
    """The direct policy has one location and the old module is gone."""
    import baybe.multistep
    from baybe.multistep.acquisition.kgfn import direct as kgfn_direct

    assert (
        kgfn_direct.recommend_direct.__module__
        == "baybe.multistep.acquisition.kgfn.direct"
    )
    assert (
        kgfn_direct._GainContext.__module__ == "baybe.multistep.acquisition.kgfn.gain"
    )
    assert kgfn_direct._make_paper_search_set.__module__ == (
        "baybe.multistep.acquisition.kgfn.references"
    )
    from baybe.multistep import acquisition

    package_dir = Path(baybe.multistep.__file__).parent
    acquisition_dir = Path(acquisition.__file__).parent
    assert not (package_dir / "kgfn").exists()
    assert (acquisition_dir / "kgfn" / "direct.py").exists()


def test_kgfn_direct_imports_first_without_a_cycle():
    """A fresh interpreter can import the direct module without a partial package."""
    result = subprocess.run(
        [sys.executable, "-c", "import baybe.multistep.acquisition.kgfn.direct"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
