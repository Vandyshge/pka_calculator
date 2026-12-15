from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol, Sequence

Target = Literal["pka", "pkah"]
Mode = Literal["ml", "auto", "hybrid"]


@dataclass(frozen=True)
class QCFeatures:
    protocol: str
    macro_energy_kcal_mol: float
    site_count: int
    valid_ions: int
    attempted_ions: int


@dataclass(frozen=True)
class Prediction:
    smiles: str
    target: Target
    value: float
    method: Literal["ml", "hybrid"]
    bundle_id: str
    model_ids: tuple[str, ...]
    structural_value: float
    disagreement: float | None
    reason: str
    qc: QCFeatures | None = None
    qc_error: str | None = None
    run_directory: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class Model(Protocol):
    def predict(
        self, smiles: Sequence[str], qc: Sequence[QCFeatures] | None = None
    ) -> Sequence[float]: ...


class QCProvider(Protocol):
    protocol: str

    def calculate(
        self, smiles: Sequence[str], target: Target, run_dir: Path
    ) -> dict[str, QCFeatures | str]: ...
