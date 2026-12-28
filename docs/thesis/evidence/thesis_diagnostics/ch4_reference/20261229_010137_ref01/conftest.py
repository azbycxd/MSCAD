"""Public checks do not access private data or the original study worktree."""
import sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
LOCAL = {
    "test_pairs_and_contact": "Endpoint and shared-row masks are local only.",
    "test_cap_hashes_and_counts": "Requires private error matrices and raw test scores.",
    "test_swat_partition": "Hourly SWaT audit and distributions are local only.",
    "test_all_events_and_steps": "Full HAI per-event ledgers are local only.",
}


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    if collector.path.parent != HERE / "tests":
        yield
        return
    prior = sys.path[:]
    sys.path.insert(0, str(HERE / "src"))
    try:
        yield
    finally:
        sys.path[:] = prior


@pytest.fixture(autouse=True)
def publication_assets(request):
    if request.node.name in LOCAL:
        pytest.skip(LOCAL[request.node.name])
