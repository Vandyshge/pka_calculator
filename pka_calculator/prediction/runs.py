"""Persistent prediction runs. Slurm schedules each transition with afterany."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import isfinite
import os
from os import environ
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from uuid import uuid4

from filelock import FileLock

from ..config import ProjectConfig
from ..models import MoleculeState
from ..schedulers.slurm import submit_batches
from .api import PredictionPlan, Predictor
from .bundle import ModelBundle, ModelSpec, TargetModels
from .contracts import Prediction, QCFeatures
from .qc import ClusterProfile, LEVEL, OrcaXTB


@dataclass(frozen=True)
class RunStatus:
    run_id: str
    state: str
    stage: str | None = None
    job_ids: tuple[str, ...] = ()
    error: str | None = None


def _write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, default=str, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _path(root, run_id):
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError(f"Invalid prediction run ID: {run_id!r}")
    path = Path(root).resolve() / "jobs" / run_id
    if not (path / "request.json").is_file():
        raise FileNotFoundError(f"Unknown prediction run: {run_id}")
    return path


def _restore(request):
    target = request["plan"]["target"]
    models = request["models"]

    def spec(item):
        return ModelSpec(**{**item, "checkpoint": Path(item["checkpoint"])})

    hybrid = spec(models["hybrid"])
    bundle = ModelBundle(request["bundle_id"], {target: TargetModels(
        tuple(spec(item) for item in models["structural"]), hybrid,
        models["threshold"], models["replaces"],
    )})
    return Predictor(bundle), PredictionPlan(**request["plan"])


def submit(predictor, plan):
    provider = predictor._provider(plan.target) if plan.selected else None
    if provider and (not isinstance(provider, OrcaXTB) or provider.profile.backend != "slurm"
                     or predictor._custom_loader):
        raise ValueError("Persistent QC submission requires the Slurm profile and built-in adapters")
    run = predictor.run_dir / "jobs" / uuid4().hex
    run.mkdir(parents=True)
    if not provider:
        _write(run / "request.json", {"plan": asdict(plan)})
        _write(run / "result.json", [x.to_dict() for x in predictor._finish(plan, {}, run)])
        return run.name
    _write(run / "request.json", {
        "plan": asdict(plan), "bundle_id": predictor.bundle.id,
        "models": asdict(predictor.bundle.targets[plan.target]),
        "profile": provider.profile.source, "python": sys.executable,
        "import_root": str(Path(__file__).resolve().parents[2]),
    })
    with FileLock(str(run / "lock")):
        _initialize(run, provider, plan)
        _schedule(run)
    return run.name


def _initialize(run, provider, plan):
    if (run / "stage.json").exists() or (run / "result.json").exists():
        return
    identifiers, states, errors = provider.prepare_neutrals(plan.selected, run)
    _write(run / "stage.json", {
        "name": "neutral", "attempt": 0, "rows": [], "identifiers": identifiers,
        "states": [state.to_record() for state in states], "errors": errors,
    })


def _job_query(*options):
    response = subprocess.run(
        ["squeue", "--noheader", *options, "--format", "%A"],
        text=True, capture_output=True, timeout=30,
    )
    if response.returncode:
        if "invalid job id" in response.stderr.lower():
            return set()
        raise RuntimeError(response.stderr.strip())
    return set(response.stdout.split())


def _active(ids):
    return {i for i in ids if _job_query("--jobs", i)}


def _callback(run, state, config, dependencies):
    request = _read(run / "request.json")
    name = f"pkaflow-{run.name[:16]}-{state['name']}-{state['attempt']}"
    # Recover a callback accepted by Slurm before its ID was persisted.
    existing = _job_query("--name", name, "--user", str(os.getuid()))
    if existing:
        return sorted(existing)[0]
    slurm = config.slurm
    command = [
        "sbatch", "--parsable", f"--job-name={name}", "--ntasks=1", "--cpus-per-task=1",
        "--time=00:20:00", "--mem=4G",
        f"--output={run}/callback-%j.out", f"--error={run}/callback-%j.err",
    ]
    for key, value in (("partition", slurm.partition), ("account", slurm.account)):
        if value:
            command.append(f"--{key}={value}")
    command.extend(line.removeprefix("#SBATCH ").strip() for line in slurm.extra_sbatch_lines
                   if line.startswith(("#SBATCH --qos=", "#SBATCH --constraint=")))
    if dependencies:
        command.append("--dependency=afterany:" + ":".join(dependencies))
    command.extend(["--wrap", shlex.join([
        "env", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1",
        f"PYTHONPATH={request['import_root']}", request["python"], "-m",
        "pka_calculator.prediction.runs", str(run),
    ])])
    response = subprocess.run(command, cwd=run, text=True, capture_output=True, timeout=30)
    if response.returncode:
        raise RuntimeError(f"Could not submit follow-up for {run.name}: {response.stderr.strip()}")
    job = response.stdout.strip().split(";")[0]
    if not job.isdecimal():
        raise RuntimeError(f"Unexpected Slurm callback job ID: {job!r}")
    return job


def _schedule(run):
    state = _read(run / "stage.json")
    request = _read(run / "request.json")
    profile = ClusterProfile.parse(request["profile"])
    provider = OrcaXTB(profile)
    states = [MoleculeState(**row) for row in state["states"]]
    if not state.get("project") and states:
        project = provider.prepare_stage(run, f"{state['name']}-r{state['attempt']}", states)
        state["project"] = str(project)
        _write(run / "stage.json", state)
    if state.get("project"):
        project = Path(state["project"])
        config = ProjectConfig.from_toml(project / "config.toml")
        # A previous caller may have submitted some of these batches already.
        batches = submit_batches(project, env={**environ, "PYTHON_EXE": request["python"]})
        ids = sorted({str(value) for value in batches.job_id if str(value)})
        if not ids or not all(i.isdecimal() for i in ids):
            raise RuntimeError(f"No valid calculation jobs for {run.name}")
    else:
        snapshot = run / "config.toml"
        snapshot.write_text(profile.source + "\n" + LEVEL, encoding="utf-8")
        config = ProjectConfig.from_toml(snapshot)
        ids = []
    state["job_ids"] = ids
    _write(run / "stage.json", state)
    try:
        state["callback"] = _callback(run, state, config, sorted(_active(ids)))
    except RuntimeError as exc:
        # The last parent can finish between squeue and sbatch.
        if "dependency" not in str(exc).lower():
            raise
        state["callback"] = _callback(run, state, config, sorted(_active(ids)))
    state.pop("error", None)
    state["history"] = {
        **state.get("history", {}),
        f"{state['name']}-r{state['attempt']}": {"calculations": ids, "callback": state["callback"]},
    }
    _write(run / "stage.json", state)


def _advance(run):
    state = _read(run / "stage.json")
    request = _read(run / "request.json")
    plan = PredictionPlan(**request["plan"])
    profile = ClusterProfile.parse(request["profile"])
    provider = OrcaXTB(profile)
    keys = {(r["molecule_id"], r["state_id"]): r for r in state["rows"]}
    if state.get("project"):
        for row in provider.collect_stage(Path(state["project"])):
            # pandas represents missing result data as NaN.
            clean = {k: (None if isinstance(v, float) and not isfinite(v)
                         else v) for k, v in row.items()}
            keys[row["molecule_id"], row["state_id"]] = clean
    pending = [row for row in state["states"]
               if not keys[row["molecule_id"], row["state_id"]]["valid"]]
    next_state = {k: state[k] for k in ("name", "attempt", "identifiers", "errors", "history")
                  if k in state}
    if pending and state["attempt"] < profile.retries:
        next_state.update(attempt=state["attempt"] + 1, states=pending, rows=list(keys.values()))
        if "parents" in state:
            next_state.update(parents=state["parents"], ions=state["ions"])
    elif state["name"] == "neutral":
        ions, parents = provider.prepare_ions(
            state["identifiers"], list(keys.values()), plan.target, run, next_state["errors"],
        )
        records = [ion.to_record() for ion in ions]
        next_state.update(name="ions", attempt=0, states=records, ions=records, rows=[],
                          parents=[[m, s, e] for (m, s), e in parents.items()])
    else:
        ions = [MoleculeState(**row) for row in state["ions"]]
        parents = {(m, s): energy for m, s, energy in state["parents"]}
        outcome = provider.features(
            state["identifiers"], ions, list(keys.values()), parents, plan.target, state["errors"],
        )
        predictor, plan = _restore(request)
        _write(run / "result.json", [row.to_dict() for row in predictor._finish(plan, outcome, run)])
        return
    _write(run / "stage.json", next_state)
    _schedule(run)


def status(root, run_id):
    run = _path(root, run_id)
    if (run / "result.json").is_file():
        return RunStatus(run_id, "complete")
    if not (run / "stage.json").exists():
        return RunStatus(run_id, "interrupted", error="Run setup did not finish")
    stage = _read(run / "stage.json")
    ids = tuple(stage.get("job_ids", []))
    callback = stage.get("callback")
    if callback:
        ids = (*ids, callback)
    if stage.get("error"):
        return RunStatus(run_id, "failed", stage["name"], ids, stage["error"])
    state = "queued" if _active(ids) else "interrupted"
    if (run / "result.json").is_file():
        return RunStatus(run_id, "complete")
    if stage != _read(run / "stage.json"):
        return RunStatus(run_id, "queued")
    return RunStatus(run_id, state, stage["name"], ids)


def result(root, run_id, *, wait=False, timeout=3600):
    run = _path(root, run_id)
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive")
    deadline = time.monotonic() + timeout
    while not (run / "result.json").exists():
        current = status(root, run_id)
        if current.error:
            raise RuntimeError(f"{run_id}: {current.error}")
        if current.state == "interrupted":
            raise RuntimeError(f"{run_id}: no active jobs; call resume()")
        if not wait:
            return None
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{run_id}: prediction is still queued")
        time.sleep(2)
    return [Prediction(**{**record, "model_ids": tuple(record["model_ids"]),
                          "qc": QCFeatures(**record["qc"]) if record["qc"] else None})
            for record in _read(run / "result.json")]


def resume(root, run_id):
    run = _path(root, run_id)
    with FileLock(str(run / "lock")):
        if not (run / "result.json").exists():
            request = _read(run / "request.json")
            provider = OrcaXTB(ClusterProfile.parse(request["profile"]))
            _initialize(run, provider, PredictionPlan(**request["plan"]))
            stage = _read(run / "stage.json")
            # Active calculation jobs stay in place even if their callback was lost.
            callback = stage.get("callback")
            if not callback or not _active([callback]):
                _schedule(run)
    return status(root, run_id)


def _worker(run):
    with FileLock(str(run / "lock")):
        if (run / "result.json").exists():
            return
        stage = _read(run / "stage.json")
        if stage.get("callback") != environ.get("SLURM_JOB_ID"):
            return
        try:
            _advance(run)
        except Exception as exc:
            latest = _read(run / "stage.json")
            latest["error"] = str(exc)
            _write(run / "stage.json", latest)
            raise


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
