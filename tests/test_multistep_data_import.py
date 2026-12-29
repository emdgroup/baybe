"""Smoke test for the multi-step data entry point."""


def test_multistep_data_imports_and_starts_empty() -> None:
    """The multi-step data module is importable and can create an empty store."""
    from baybe.multistep.data import MultiStepData

    assert MultiStepData.empty().measurements == ()
