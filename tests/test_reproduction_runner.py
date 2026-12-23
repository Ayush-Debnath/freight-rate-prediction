"""Exercise the orchestration with isolated folders and simulated subprocesses."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return import_module("reproduce")


def setup_files(root, runner):
    for name in [*(s[0] for s in runner.workflow()), *(f"data/{n}.csv" for n in runner.DATA)]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def test_plan(runner, tmp_path, capsys):
    assert runner.main(["--plan"], tmp_path) == 0
    assert not list(tmp_path.iterdir())
    output = capsys.readouterr().out
    assert output.index("shortlist_models.py") < output.index("check_selection.py")
    assert output.index("refit_final.py") < output.index("save_final_models.py --verify")
    assert output.index("audit_predictions.py") < output.index("score.py --predictions")


@pytest.mark.parametrize(
    "name",
    [
        "validation_predictions.csv",
        "artifacts/metrics/old.csv",
        "artifacts/models/fr008/model.joblib",
        "scorer_results/candidate_december.png",
    ],
)
def test_existing_outputs_preserved(runner, tmp_path, name):
    setup_files(tmp_path, runner)
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"keep")
    with pytest.raises(SystemExit, match="Preserving"):
        runner.main([], tmp_path)
    assert path.read_bytes() == b"keep"


def test_missing_scorer(runner, tmp_path):
    setup_files(tmp_path, runner)
    (tmp_path / "score.py").unlink()
    with pytest.raises(SystemExit, match="score.py"):
        runner.main([], tmp_path)


@pytest.mark.parametrize("mode", [[], ["--verify"]])
def test_sequence(runner, tmp_path, monkeypatch, mode):
    setup_files(tmp_path, runner)
    calls = []

    def simulate(command, cwd, check):
        assert cwd == tmp_path and not check
        assert command[0] == runner.sys.executable
        calls.append(tuple(command[1:]))
        if command[1] == "score.py":
            exports()
        return SimpleNamespace(returncode=0)

    def exports():
        for name in runner.EXPORTS:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    if mode:
        exports()
    monkeypatch.setattr(runner.subprocess, "run", simulate)
    assert runner.main(mode, tmp_path) == 0
    assert calls == runner.workflow(bool(mode))
    assert calls[-1] == ("scripts/check_calibration_protocol.py", "--verify-exports")
    if mode:
        assert all(
            c[0].startswith("scripts/check_")
            or c[0] == "scripts/validate_data.py"
            or c[-1] == "--verify"
            for c in calls
        )


def test_failure_stops_execution(runner, tmp_path, monkeypatch):
    setup_files(tmp_path, runner)
    calls = []

    def fail(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(runner.subprocess, "run", fail)
    assert runner.main([], tmp_path) == 7
    assert len(calls) == 1
