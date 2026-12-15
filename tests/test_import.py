"""Smoke test: the package is importable."""


def test_import() -> None:
    import eegfm

    assert eegfm.__version__
