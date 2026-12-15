from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from math import isfinite
from pathlib import Path
import re
from typing import Callable, Mapping

from ..config import tomllib
from ..utils import sha256_file
from .contracts import Model, Target

# These are inference implementations, not individual versions of weights.
BUILTINS = {
    "compact-dmpnn-v1": (".compact", "CompactDMPNN"),
    "wide-dmpnn-v1": (".wide", "WideDMPNN"),
}


@dataclass(frozen=True)
class ModelSpec:
    id: str
    adapter: str
    target: Target
    checkpoint: Path
    sha256: str
    qc_protocol: str | None = None


@dataclass(frozen=True)
class TargetModels:
    structural: tuple[ModelSpec, ...]
    hybrid: ModelSpec | None
    threshold: float | None
    replaces: str | None = None


@dataclass(frozen=True)
class ModelBundle:
    id: str
    targets: Mapping[str, TargetModels]

    @classmethod
    def load(cls, path: str | Path) -> ModelBundle:
        path = Path(path).expanduser().resolve()
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        if data.get("schema_version") != 1:
            raise ValueError("Unsupported model bundle schema version")
        targets = {}
        for target, raw in data["targets"].items():
            if target not in ("pka", "pkah"):
                raise ValueError(f"Unknown model target {target!r}")

            def spec(row):
                checksum = row["sha256"]
                if not re.fullmatch(r"[a-f0-9]{64}", checksum):
                    raise ValueError(f"Invalid SHA-256 for model {row['id']}")
                return ModelSpec(
                    row["id"], row["adapter"], target,
                    (path.parent / row["checkpoint"]).expanduser().absolute(),
                    checksum, row.get("qc_protocol"),
                )

            structural = tuple(spec(item) for item in raw["structural"])
            hybrid = spec(raw["hybrid"]) if "hybrid" in raw else None
            threshold = float(raw["threshold"]) if "threshold" in raw else None
            if not structural or any(x.qc_protocol is not None for x in structural):
                raise ValueError(f"{target}: provide at least one structural model without QC")
            if hybrid and not hybrid.qc_protocol:
                raise ValueError(f"{target}: hybrid model requires qc_protocol")
            if threshold is not None and (not isfinite(threshold) or threshold < 0):
                raise ValueError(f"{target}: threshold must be finite and nonnegative")
            ids = [x.id for x in structural] + ([hybrid.id] if hybrid else [])
            if len(set(ids)) != len(ids):
                raise ValueError(f"{target}: model IDs must be unique")
            replaces = raw["hybrid"].get("replaces") if hybrid else None
            if replaces is not None and replaces not in {x.id for x in structural}:
                raise ValueError(f"{target}: hybrid replaces an unknown structural model")
            targets[target] = TargetModels(structural, hybrid, threshold, replaces)
        return cls(data["bundle_id"], targets)


class ModelLoader:
    """Resolve adapters lazily. Applications may provide additional factories."""

    def __init__(self, factories: Mapping[str, Callable[[ModelSpec], Model]] | None = None):
        self.factories = dict(factories or {})
        self.loaded: dict[ModelSpec, Model] = {}

    def load(self, spec: ModelSpec) -> Model:
        if spec not in self.loaded:
            if sha256_file(spec.checkpoint) != spec.sha256:
                raise ValueError(f"Checkpoint SHA-256 mismatch: {spec.checkpoint}")
            factory = self.factories.get(spec.adapter)
            if factory is None:
                entry = BUILTINS.get(spec.adapter)
                if entry is None:
                    raise ValueError(f"Unknown model adapter {spec.adapter!r}")
                module, name = entry
                try:
                    factory = getattr(import_module(module, __package__), name)
                except ImportError as exc:
                    raise RuntimeError("Install pka-calculator[ml] for graph inference") from exc
            self.loaded[spec] = factory(spec)
        return self.loaded[spec]
