"""Keep the original command-line launcher out of pytest collection."""
from pathlib import Path
import sys

import pytest

RUN = Path(__file__).parent / "20261228_140015_p0"
collect_ignore = ["20261228_140015_p0/src/test_run.py"]


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """Resolve the archived scripts' sibling imports only while collecting tests."""
    if collector.path.parent != RUN / "tests":
        yield
        return
    source = str(RUN / "src")
    sys.path.insert(0, source)
    try:
        yield
    finally:
        sys.path.remove(source)
