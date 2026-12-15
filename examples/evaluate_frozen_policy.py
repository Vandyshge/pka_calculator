"""Evaluate the frozen November policy once on the precomputed test20 QC cohort."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from pka_calculator import Predictor
from pka_calculator.chemistry.conformers import canonical_parent
from pka_calculator.prediction.contracts import QCFeatures
from pka_calculator.utils import sha256_file


def metrics(prediction, observed):
    errors = abs(prediction - observed)
    return {"mae": float(errors.mean()), "rmse": float(np.sqrt((errors**2).mean())),
            **{f"fraction_error_gt{t}": float((errors > t).mean()) for t in (1, 2, 3)}}


def evaluate(predictor, split, target):
    data = pd.read_csv(split)
    assert data.partition.eq("test20").all() and data["mode"].eq(target).all()
    assert not data.InChI.duplicated().any()
    total = len(data)
    supported = []
    for smiles in data.smiles:
        try:
            canonical_parent(smiles)
        except ValueError:
            supported.append(False)
        else:
            supported.append(True)
    data = data.loc[supported].reset_index(drop=True)
    models = predictor.bundle.targets[target]
    assert models.threshold is not None
    started = perf_counter()
    smiles = data.smiles.tolist()
    plan = predictor._plan(smiles, target, "auto", None, True)
    structural_seconds = perf_counter() - started
    feature_rows = data.assign(canonical=plan.order)
    # The source cohort is keyed by InChI. Distinct entries can collapse to one
    # canonical input. Evaluate each source entry with its original QC feature.
    selected = np.array([s in plan.selected for s in plan.order])
    structural = np.array([row.value for row in predictor._finish(plan_without_qc(plan), {}, ".")])
    valid = np.isfinite(data.qc_macro_energy.to_numpy())
    hybrid = structural.copy()
    spec = models.hybrid
    assert spec and models.replaces
    qc = [QCFeatures(spec.qc_protocol, e, 0, 0, 0)
          for e in feature_rows.loc[valid, "qc_macro_energy"]]
    corrected = predictor._infer(spec, feature_rows.loc[valid, "canonical"].tolist(), qc)
    keeps = [i for i, member in enumerate(models.structural) if member.id != models.replaces]
    hybrid[valid] = [(sum(plan.rows[s][i] for i in keeps) + value) / len(models.structural)
                     for s, value in zip(feature_rows.loc[valid, "canonical"], corrected)]
    selected_canonical = sorted(set(plan.order))
    count = len(plan.selected)
    observed = data.y.to_numpy()
    random_mae = []
    rng = np.random.default_rng(20261215)
    random_metrics = []
    for _ in range(200):
        chosen = set(rng.choice(selected_canonical, count, replace=False))
        use = [s in chosen for s in plan.order]
        score = metrics(np.where(use, hybrid, structural), observed)
        random_metrics.append(score)
        random_mae.append(score["mae"])
    return {
        "n": len(data), "test20_total": total, "unsupported_queries": total - len(data),
        "unique_queries": len(selected_canonical), "selected_queries": count,
        "threshold": models.threshold, "selected_rows": int(selected.sum()),
        "archived_qc_missing": int((~valid).sum()), "selected_archived_qc_missing": int((selected & ~valid).sum()),
        "structural_seconds": structural_seconds,
        "ml": metrics(structural, observed),
        "auto": metrics(np.where(selected, hybrid, structural), observed),
        "qc_all": metrics(hybrid, observed),
        "random_same_budget_mean": {k: float(np.mean([item[k] for item in random_metrics]))
                                    for k in random_metrics[0]},
        "random_same_budget_mae_quantiles": np.quantile(random_mae, [.025, .975]).tolist(),
    }


def plan_without_qc(plan):
    from dataclasses import replace

    return replace(plan, selected=[])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predictor = Predictor(args.bundle)
    report = {
        "protocol": "frozen-seed1-november-2026-v1",
        "bundle_id": predictor.bundle.id,
        "bundle_sha256": sha256_file(args.bundle),
        "script_sha256": sha256_file(__file__),
        "qc_source": "archived qc_macro_energy, no new Slurm jobs",
        "targets": {},
    }
    for target in ("pka", "pkah"):
        split = args.splits / f"{target}_test20_sealed.csv"
        report["targets"][target] = {"split_sha256": sha256_file(split),
                                      **evaluate(predictor, split, target)}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
