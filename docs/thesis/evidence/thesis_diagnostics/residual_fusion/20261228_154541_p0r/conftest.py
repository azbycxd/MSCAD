"""Run the archived checks against public evidence without accessing the original machine."""
from pathlib import Path
import sys

import pytest

RUN = Path(__file__).resolve().parent
SCRIPTS = RUN.parents[5] / "scripts" / "thesis"


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    if collector.path.parent != RUN / "tests":
        yield
        return
    saved = sys.path[:]
    sys.path.insert(0, str(RUN / "src"))
    try:
        yield
    finally:
        sys.path[:] = saved


@pytest.fixture(autouse=True)
def publication_inputs(request, monkeypatch):
    name = request.node.name
    if name == "test_original_git_index":
        pytest.skip("Checks the original private worktree index and its exact local state.")
    if name == "test_normal_rebuild_and_joint_pairing" and not (RUN / "hai_normal_only.npz").is_file():
        pytest.skip("The four HAI normal prediction and reference arrays are local only.")
    if name == "test_formal_prediction_definition":
        monkeypatch.setattr(request.module, "CO", SCRIPTS / "02_collaboration")
        monkeypatch.setattr(request.module, "VA", SCRIPTS / "06_validity")
