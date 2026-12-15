"""ORCA GFN2-xTB/ALPB electronic-energy protocol for the November models."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import mkdtemp

from filelock import FileLock

from ..chemistry.conformers import ion_conformers, neutral_conformers
from ..config import ProjectConfig, tomllib
from ..geometry import read_xyz_frames
from ..manifest import write_manifest
from ..models import MoleculeState
from ..workflow import collect_project_results, prepare_project
from .contracts import QCFeatures, Target
from .executor import LocalExecutor, SlurmExecutor

PROTOCOL = "orca611-gfn2-alpb-water-opt-parent-v1"
HARTREE_TO_KCAL = 627.5094740631
LEVEL = """
[[levels]]
name = "ORCA_GFN2_XTB_ALPB"
method = "XTB2"
solvent_model = "ALPB"
solvent = "Water"
tasks = ["OPT"]
scf_keywords = []
extra_keywords = ["TightOpt"]
cores = 1
geom_max_iter = 250
"""


@dataclass(frozen=True)
class ClusterProfile:
    backend: str
    timeout: float
    source: str
    retries: int = 1

    @classmethod
    def load(cls, path: str | Path):
        return cls.parse(Path(path).expanduser().read_text(encoding="utf-8"))

    @classmethod
    def parse(cls, source: str):
        raw = tomllib.loads(source)
        if "levels" in raw or "thermodynamics" in raw:
            raise ValueError("Prediction profiles configure execution; QC protocol defines the level")
        config = raw.get("execution", {})
        backend = config.get("backend", "slurm")
        timeout = float(config.get("timeout_seconds", 3600))
        if backend not in ("slurm", "local") or not isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid QC execution backend or timeout")
        retries = config.get("retries", 1)
        if type(retries) is not int or not 0 <= retries <= 5:
            raise ValueError("execution.retries must be an integer from 0 to 5")
        return cls(backend, timeout, source, retries)


class OrcaXTB:
    protocol = PROTOCOL

    def __init__(self, profile: ClusterProfile):
        self.profile = profile
        self.executor = (SlurmExecutor if profile.backend == "slurm" else LocalExecutor)(
            profile.timeout,
        )

    def prepare_stage(self, directory: Path, name: str, states: list[MoleculeState]) -> Path:
        marker = directory / f"{name}.prepared"
        if marker.exists():
            project = directory / marker.read_text(encoding="utf-8") / "project"
        else:
            staging = Path(mkdtemp(prefix=f"{name}-", dir=directory))
            project = staging / "project"
            manifest = write_manifest(states, staging / "molecules.csv")
            config = staging / "config.toml"
            config.write_text(self.profile.source + "\n" + LEVEL, encoding="utf-8")
            prepare_project(manifest, config, project)
            temporary = marker.with_suffix(".tmp")
            temporary.write_text(staging.name, encoding="utf-8")
            temporary.replace(marker)
        return project

    @staticmethod
    def collect_stage(project: Path) -> list[dict]:
        rows = collect_project_results(project).to_dict("records")
        for row in rows:
            energy = row["final_single_point_energy_eh"]
            row["valid"] = (row["valid"] and row["orca_version"] == "6.1.1"
                            and energy is not None and isfinite(energy)
                            and row["exit_code"] == 0)
        return rows

    def _stage(self, directory, name, states):
        remaining, rows = states, {}
        for attempt in range(self.profile.retries + 1):
            if not remaining:
                break
            project = self.prepare_stage(directory, f"{name}-r{attempt}", remaining)
            self.executor.run(project, ProjectConfig.from_toml(project / "config.toml"))
            for row in self.collect_stage(project):
                rows[row["molecule_id"], row["state_id"]] = row
            remaining = [state for state in remaining
                         if not rows[state.molecule_id, state.state_id]["valid"]]
        return list(rows.values())

    def calculate(self, smiles, target: Target, run_dir: Path):
        # A given (profile, protocol, target, molecule set) resumes the same two stages.
        unique = sorted(set(smiles))
        if not unique:
            return {}
        from rdkit import rdBase

        payload = "\0".join([self.protocol, rdBase.rdkitVersion, target, self.profile.source, *unique])
        run = run_dir.resolve() / f"{target}-{sha256(payload.encode()).hexdigest()[:20]}"
        run.mkdir(parents=True, exist_ok=True)
        with FileLock(str(run / "run.lock"), timeout=self.profile.timeout):
            return self._calculate(unique, target, run)

    def _calculate(self, smiles, target, run):
        identifiers, neutral_states, outcomes = self.prepare_neutrals(smiles, run)
        neutral = self._stage(run, "neutral", neutral_states)
        ions, parent_energies = self.prepare_ions(identifiers, neutral, target, run, outcomes)
        optimized = self._stage(run, "ions", ions)
        return self.features(identifiers, ions, optimized, parent_energies, target, outcomes)

    @staticmethod
    def prepare_neutrals(smiles, run):
        identifiers = {s: f"m{i:05d}" for i, s in enumerate(smiles, 1)}
        outcomes = {}
        neutral_states = []
        for s, mid in identifiers.items():
            try:
                neutral_states.extend(neutral_conformers(s, mid, run / "inputs" / mid))
            except (ValueError, RuntimeError) as exc:
                outcomes[s] = f"Neutral embedding failed: {exc}"
        return identifiers, neutral_states, outcomes

    @staticmethod
    def prepare_ions(identifiers, neutral, target, run, outcomes):
        ions, parent_energies = [], {}
        for s, mid in identifiers.items():
            rows = sorted(
                (r for r in neutral if r["molecule_id"] == mid and r["valid"]),
                key=lambda row: (row["final_single_point_energy_eh"], row["state_id"]),
            )
            if not rows:
                outcomes.setdefault(s, "No valid ORCA 6.1.1 neutral optimization")
                continue
            minimum = rows[0]["final_single_point_energy_eh"]
            inside = [row for row in rows
                      if (row["final_single_point_energy_eh"] - minimum) * HARTREE_TO_KCAL <= 3]
            for row in inside[:4]:
                parent = row["state_id"]
                work = Path(row["run_dir"])
                trajectory = work / "input_trj.xyz"
                if not trajectory.is_file():
                    trajectory = work / "input.xyz"
                if not trajectory.is_file():
                    continue
                try:
                    frames = read_xyz_frames(trajectory)
                    if not frames:
                        continue
                    comment, atoms = frames[-1]
                    xyz = "\n".join([str(len(atoms)), comment, *atoms])
                    ions.extend(ion_conformers(s, mid, parent, xyz, target, run / "inputs" / mid))
                except (ValueError, RuntimeError) as exc:
                    outcomes[s] = f"Ion generation failed: {exc}"
                    continue
                parent_energies[mid, parent] = row["final_single_point_energy_eh"]
        return ions, parent_energies

    def features(self, identifiers, ions, optimized, parent_energies, target, outcomes):
        state_map = {(state.molecule_id, state.state_id): state for state in ions}
        for s, mid in identifiers.items():
            valid = [row for row in optimized if row["molecule_id"] == mid and row["valid"]]
            differences = []
            for row in valid:
                state = state_map[mid, row["state_id"]]
                delta = row["final_single_point_energy_eh"] - parent_energies[mid, state.parent_id]
                differences.append(delta if target == "pka" else -delta)
            if not differences:
                outcomes.setdefault(s, "No valid ionic optimization for this target")
                continue
            selected = min(differences) if target == "pka" else max(differences)
            outcomes[s] = QCFeatures(
                self.protocol, selected * HARTREE_TO_KCAL, len({r["site_id"] for r in valid}),
                len(valid), sum(state.molecule_id == mid for state in ions),
            )
        return outcomes
