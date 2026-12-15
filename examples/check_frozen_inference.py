"""Verify the bundled adapters against the saved November SAMPL predictions."""
import argparse
import json
from pathlib import Path

import pandas as pd

from pka_calculator.prediction.bundle import ModelBundle, ModelLoader
from pka_calculator.prediction.contracts import QCFeatures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--evaluation", required=True, type=Path)
    args = parser.parse_args()
    bundle = ModelBundle.load(args.bundle)
    loader = ModelLoader()
    reference = pd.read_csv(args.evaluation / "predictions/sampl_all_seeds.csv")
    report = {}
    for target, models in bundle.targets.items():
        cohort = pd.read_csv(args.evaluation / f"data/{target}_sampl_cohort.csv")
        for name, spec in zip(("dmpnn_structural", "CheMeleon_scratch", "dmpnn_macro"),
                              (*models.structural, models.hybrid)):
            expected = reference.loc[
                reference["model"].eq(name) & reference["mode"].eq(target) & reference["seed"].eq(1)
            ].merge(cohort[["evaluation_id", "qc_macro_energy"]], on="evaluation_id",
                    validate="one_to_one")
            assert len(expected) == len(cohort) > 0
            qc = None
            if spec.qc_protocol:
                qc = [QCFeatures(spec.qc_protocol, e, 0, 0, 0) for e in expected.qc_macro_energy]
            actual = loader.load(spec).predict(expected.smiles.tolist(), qc)
            difference = max(abs(actual - expected.prediction))
            report[f"{target}/{name}"] = {"n": len(expected), "max_abs_difference": difference}
            assert difference <= 1e-4, report
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
