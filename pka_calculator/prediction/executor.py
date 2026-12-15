"""Run prepared ORCA projects on Slurm or sequentially on a local Linux host."""
from __future__ import annotations

from os import environ
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from ..config import ProjectConfig
from ..engines.orca import OrcaParser, validate_orca_result
from ..schedulers.slurm import orca_module_lines, submit_batches
from ..workflow import load_project_specs


class SlurmExecutor:
    def __init__(self, timeout: float):
        self.timeout = timeout

    def run(self, project: Path, config: ProjectConfig) -> None:
        # Modules can change PATH. Use the same shared Python as the API caller.
        batches = submit_batches(project, env={**environ, "PYTHON_EXE": sys.executable})
        ids = sorted({str(value) for value in batches.job_id if str(value)})
        if not ids or any(not re.fullmatch(r"[0-9]+", value) for value in ids):
            raise RuntimeError(f"No valid Slurm job IDs for {project}")
        deadline = time.monotonic() + self.timeout
        while True:
            status = subprocess.run(
                ["squeue", "--noheader", "--jobs", ",".join(ids), "--format", "%i"],
                check=False, capture_output=True, text=True, timeout=30,
            )
            if status.returncode == 0 and not status.stdout.strip():
                return
            if status.returncode != 0:
                if "invalid job id" in status.stderr.lower():
                    # A batch may have aged out of Slurm's in-memory job table.
                    # Query each ID so an expired ID cannot hide still-active work.
                    if len(ids) == 1:
                        return
                    active = []
                    for job in ids:
                        check = subprocess.run(
                            ["squeue", "-h", "-j", job, "-o", "%i"],
                            capture_output=True, text=True, timeout=30,
                        )
                        if check.returncode == 0 and check.stdout.strip():
                            active.append(job)
                        elif check.returncode and "invalid job id" not in check.stderr.lower():
                            raise RuntimeError(check.stderr.strip())
                    ids = active
                    if not ids:
                        return
                else:
                    raise RuntimeError(status.stderr.strip())
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Slurm wait expired for {','.join(ids)}; rerun to resume")
            time.sleep(config.slurm.poll_interval_seconds)


class LocalExecutor:
    def __init__(self, timeout: float):
        self.timeout = timeout

    def run(self, project: Path, config: ProjectConfig) -> None:
        _, specs = load_project_specs(project)
        setup = orca_module_lines(config.orca)
        setup.extend(f"export {key}={shlex.quote(value)}"
                     for key, value in config.orca.environment.items())
        setup.append(f"exec {shlex.quote(config.orca.executable)} input.inp")
        for spec in specs:
            output = spec.run_dir / "output.out"
            old = OrcaParser().parse(spec, output)
            if validate_orca_result(old, spec.level).valid:
                continue
            with output.open("w") as stdout, (spec.run_dir / "output.err").open("w") as stderr:
                result = subprocess.run(["bash", "-c", "\n".join(setup)], cwd=spec.run_dir,
                                        stdout=stdout, stderr=stderr, timeout=self.timeout)
            (spec.run_dir / "exit_code.txt").write_text(str(result.returncode), encoding="utf-8")
