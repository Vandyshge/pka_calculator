from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from pka_calculator.models import MoleculeState
from pka_calculator.prediction import runs
from pka_calculator.prediction.api import PredictionPlan


def test_retry_schedule_contains_only_invalid_inputs(tmp_path, monkeypatch):
    states = [MoleculeState("m1", f"neutral_c{i}", "neutral", tmp_path / "geometry.xyz", 0, 1)
              for i in range(2)]
    plan = PredictionPlan("pka", "hybrid", True, ["CC(=O)O"], {}, {}, ["CC(=O)O"], "")
    runs._write(tmp_path / "request.json", {
        "plan": asdict(plan), "profile": "[execution]\nretries = 1",
    })
    runs._write(tmp_path / "stage.json", {
        "name": "neutral", "attempt": 0, "project": str(tmp_path), "rows": [],
        "identifiers": {"CC(=O)O": "m1"}, "errors": {},
        "states": [state.to_record() for state in states],
    })
    monkeypatch.setattr(runs.OrcaXTB, "collect_stage", staticmethod(lambda project: [
        {"molecule_id": "m1", "state_id": state.state_id, "valid": bool(i)}
        for i, state in enumerate(states)
    ]))
    submitted = []
    monkeypatch.setattr(runs, "_schedule", lambda run: submitted.append(runs._read(run / "stage.json")))
    runs._advance(tmp_path)
    assert submitted[0]["attempt"] == 1
    assert [row["state_id"] for row in submitted[0]["states"]] == ["neutral_c0"]
    assert any(row["valid"] for row in submitted[0]["rows"])
    assert "project" not in submitted[0]


@pytest.mark.skipif(not hasattr(runs.os, "getuid"), reason="Slurm is Linux-only")
def test_callback_is_submitted_with_afterany(tmp_path, monkeypatch):
    runs._write(tmp_path / "request.json", {"import_root": "/module", "python": "/venv/bin/python"})
    monkeypatch.setattr(runs, "_job_query", lambda *args: set())
    submitted = []

    def fake_run(command, **kwargs):
        submitted.extend(command)
        return SimpleNamespace(returncode=0, stdout="123;cluster\n", stderr="")

    monkeypatch.setattr(runs.subprocess, "run", fake_run)
    config = SimpleNamespace(slurm=SimpleNamespace(
        partition="compute", account="research", extra_sbatch_lines=(),
    ))
    assert runs._callback(tmp_path, {"name": "ions", "attempt": 1}, config, ["21", "22"]) == "123"
    assert "--dependency=afterany:21:22" in submitted
    assert "--partition=compute" in submitted
    assert "pka_calculator.prediction.runs" in submitted[-1]


def test_ml_run_result_reconnects_without_loading_models(tmp_path, monkeypatch):
    from pka_calculator import Predictor
    from pka_calculator.prediction.bundle import ModelBundle, ModelSpec, TargetModels

    model = ModelSpec("fake", "fake", "pka", Path("unused"), "")
    predictor = Predictor(ModelBundle("fixture", {"pka": TargetModels((model,), None, None)}),
                          run_dir=tmp_path)
    monkeypatch.setattr(predictor, "_infer", lambda *args: [4.5])
    monkeypatch.setattr("pka_calculator.prediction.api.canonical_parent", lambda s: s)
    run_id = predictor.submit("CC(=O)O", target="pka", mode="ml")
    assert runs.status(tmp_path, run_id).state == "complete"
    assert runs.result(tmp_path, run_id)[0].value == 4.5
    assert runs.resume(tmp_path, run_id).state == "complete"
