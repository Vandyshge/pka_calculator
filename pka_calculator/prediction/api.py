from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from os import environ
from pathlib import Path
from statistics import mean
from typing import Sequence

from ..chemistry.conformers import canonical_parent
from .bundle import ModelBundle, ModelLoader
from .contracts import Mode, Prediction, QCFeatures, QCProvider, Target


@dataclass(frozen=True)
class PredictionPlan:
    target: Target
    mode: Mode
    strict: bool
    order: list[str]
    rows: dict[str, tuple[float, ...]]
    gaps: dict[str, float]
    selected: list[str]
    selection_reason: str


class Predictor:
    """Reusable predictor. Construct once to reuse loaded checkpoint weights."""

    def __init__(
        self, bundle: str | Path | ModelBundle | None = None, *,
        profile: str | Path | None = None, qc_provider: QCProvider | None = None,
        model_loader: ModelLoader | None = None,
        run_dir: str | Path = ".pka-runs",
    ):
        bundle = bundle or environ.get("PKA_MODEL_BUNDLE")
        if bundle is None:
            raise ValueError("Set PKA_MODEL_BUNDLE or pass a model bundle manifest")
        self.bundle = bundle if isinstance(bundle, ModelBundle) else ModelBundle.load(bundle)
        self.profile = profile or environ.get("PKA_CLUSTER_PROFILE")
        self.qc = qc_provider
        self.loader = model_loader or ModelLoader()
        self._custom_loader = model_loader is not None
        self.run_dir = Path(run_dir).expanduser().resolve()

    def predict(self, smiles: str, *, target: Target, mode: Mode = "auto",
                strict: bool = False) -> Prediction:
        return self.predict_many([smiles], target=target, mode=mode, strict=strict)[0]

    def predict_many(self, smiles: Sequence[str], *, target: Target, mode: Mode = "auto",
                     qc_budget: float | None = None, strict: bool = False) -> list[Prediction]:
        plan = self._plan(smiles, target, mode, qc_budget, strict)
        outcomes = {}
        if plan.selected:
            provider = self._provider(target)
            try:
                outcomes = provider.calculate(plan.selected, target, self.run_dir)
            except (OSError, RuntimeError) as exc:
                if plan.strict:
                    raise
                outcomes = dict.fromkeys(plan.selected, str(exc))
        return self._finish(plan, outcomes, self.run_dir)

    def submit(self, smiles: str | Sequence[str], *, target: Target, mode: Mode = "auto",
               qc_budget: float | None = None, strict: bool = False) -> str:
        """Return a persistent run ID. Slurm owns all queued stages after submission."""
        from .runs import submit

        inputs = [smiles] if isinstance(smiles, str) else smiles
        return submit(self, self._plan(inputs, target, mode, qc_budget, strict))

    def status(self, run_id: str):
        from .runs import status

        return status(self.run_dir, run_id)

    def result(self, run_id: str, *, wait: bool = False, timeout: float = 3600):
        from .runs import result

        return result(self.run_dir, run_id, wait=wait, timeout=timeout)

    def resume(self, run_id: str):
        from .runs import resume

        return resume(self.run_dir, run_id)

    def _plan(self, smiles, target, mode, qc_budget, strict):
        if mode not in ("auto", "ml", "hybrid"):
            raise ValueError(f"Unknown prediction mode: {mode!r}")
        if target not in self.bundle.targets:
            raise ValueError(f"Model bundle does not provide target {target!r}")
        if qc_budget is not None and (mode != "auto" or not 0 <= qc_budget <= 1):
            raise ValueError("qc_budget must be a fraction in [0,1] and requires mode='auto'")
        if isinstance(smiles, str):
            raise TypeError("predict_many expects a sequence of SMILES; use predict for one string")
        order = [canonical_parent(s) for s in smiles]
        unique = list(dict.fromkeys(order))
        if not unique:
            return PredictionPlan(target, mode, strict, [], {}, {}, [], "")
        models = self.bundle.targets[target]
        scores = [self._infer(spec, unique) for spec in models.structural]
        rows = dict(zip(unique, zip(*scores)))
        gaps = {s: max(values) - min(values) for s, values in rows.items()} if len(scores) > 1 else {}

        selected = set()
        if mode == "hybrid":
            selected = set(unique)
        elif mode == "auto" and models.hybrid:
            if qc_budget is not None:
                if qc_budget > 0 and not gaps:
                    raise ValueError("Ranked QC requires at least two structural models")
                ranked = sorted(gaps, key=lambda s: (-gaps[s], s))
                selected = set(ranked[:ceil(len(unique) * qc_budget)])
            elif models.threshold is not None and gaps:
                selected = {s for s in gaps if gaps[s] > models.threshold}
            else:
                raise ValueError("Auto requires a bundle threshold or explicit qc_budget")

        reason = ("forced_hybrid" if mode == "hybrid" else
                  "qc_budget" if qc_budget is not None else "disagreement_threshold")
        return PredictionPlan(target, mode, strict or mode == "hybrid", order, rows, gaps,
                              sorted(selected), reason)

    def _provider(self, target):
        model = self.bundle.targets[target].hybrid
        if not model:
            raise ValueError(f"No hybrid model for {target}")
        provider = self.qc
        if provider is None and self.profile:
            from .qc import ClusterProfile, OrcaXTB

            provider = OrcaXTB(ClusterProfile.load(self.profile))
        if provider is None:
            raise ValueError("QC selected: set PKA_CLUSTER_PROFILE or pass a cluster profile")
        if provider.protocol != model.qc_protocol:
            raise ValueError("QC provider protocol does not match the hybrid checkpoint")
        self.loader.load(model)
        return provider

    def _finish(self, plan, outcomes, work_dir):
        target, mode = plan.target, plan.mode
        models = self.bundle.targets[target]
        features, errors, corrected = {}, {}, {}
        if plan.selected:
            assert models.hybrid is not None
            for s in plan.selected:
                result = outcomes.get(s, "QC provider returned no result")
                if isinstance(result, QCFeatures):
                    if (result.protocol != models.hybrid.qc_protocol
                            or not isfinite(result.macro_energy_kcal_mol)):
                        raise ValueError("QC provider returned invalid features")
                    features[s] = result
                else:
                    errors[s] = result
            if errors and plan.strict:
                raise RuntimeError(f"QC failed: {errors}")
            if features:
                keys = list(features)
                corrected = dict(zip(keys, self._infer(models.hybrid, keys, list(features.values()))))

        structural_ids = tuple(spec.id for spec in models.structural)
        results = {}
        for s, values in plan.rows.items():
            base = mean(values)
            used_qc = s in corrected
            value = base
            model_ids = structural_ids
            if used_qc:
                if models.replaces:
                    members = dict(zip(structural_ids, values))
                    del members[models.replaces]
                    members[models.hybrid.id] = corrected[s]
                    value, model_ids = mean(members.values()), tuple(members)
                else:
                    value, model_ids = corrected[s], (models.hybrid.id,)
            reason = plan.selection_reason
            if s in errors:
                reason = "qc_fallback"
            elif not used_qc:
                reason = "ml_requested" if mode == "ml" else "qc_not_selected"
            results[s] = Prediction(
                s, target, value, "hybrid" if used_qc else "ml", self.bundle.id,
                model_ids, base, plan.gaps.get(s),
                reason, features.get(s), errors.get(s), str(work_dir) if s in plan.selected else None,
            )
        return [results[s] for s in plan.order]

    def _infer(self, spec, smiles, features=None):
        values = [float(v) for v in self.loader.load(spec).predict(smiles, features)]
        if len(values) != len(smiles) or not all(isfinite(v) for v in values):
            raise RuntimeError(f"{spec.id} returned invalid predictions")
        return values


def predict(smiles: str, *, target: Target, mode: Mode = "auto", bundle=None,
            profile=None, run_dir=".pka-runs", strict=False) -> Prediction:
    return Predictor(bundle, profile=profile, run_dir=run_dir).predict(
        smiles, target=target, mode=mode, strict=strict,
    )


def predict_many(smiles: Sequence[str], *, target: Target, mode: Mode = "auto", bundle=None,
                 profile=None, run_dir=".pka-runs", qc_budget=None, strict=False) -> list[Prediction]:
    return Predictor(bundle, profile=profile, run_dir=run_dir).predict_many(
        smiles, target=target, mode=mode, qc_budget=qc_budget, strict=strict,
    )
