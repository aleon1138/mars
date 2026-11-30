"""Fail fast if the tests do not exercise this checkout.

The setting `pythonpath = ["."]` in pyproject.toml puts the repo root first on
sys.path, so `mars` and `marslib` should resolve here. One case still slips
through without a warning: the local marslib*.so is missing (a fresh clone, or
after `make clean`). Then the local mars.py imports fine, and its
`import marslib` falls back to a site-packages copy. So check both modules
explicitly.
"""

import os

import pytest

import mars
import marslib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pytest_configure(config):
    for mod in (mars, marslib):
        path = os.path.abspath(mod.__file__)
        if not path.startswith(ROOT + os.sep):
            raise pytest.UsageError(
                f"{mod.__name__} imported from {path}, not from this checkout "
                f"({ROOT}). Run `make` to build the local marslib, or uninstall "
                f"the site-packages copy (`pip uninstall mars`)."
            )
