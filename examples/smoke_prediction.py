"""Run four small neutral molecules twice, checking deterministic resumption."""
import argparse
import json
from pathlib import Path

from pka_calculator import Predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    predictor = Predictor(args.bundle, profile=args.profile, run_dir=args.run_dir)
    molecules = {"pka": ["CC(=O)O", "O=C(O)c1ccccc1"], "pkah": ["CN", "c1ccncc1"]}
    results = {}
    for target, smiles in molecules.items():
        predictions = predictor.predict_many(smiles, target=target, qc_budget=.5, strict=True)
        assert sorted(result.method for result in predictions) == ["hybrid", "ml"]
        results[target] = [result.to_dict() for result in predictions]
        print(target, json.dumps(results[target]), flush=True)

    def jobs():
        return {p: p.read_text() for p in args.run_dir.rglob("submitted_job_id.txt")}

    existing = jobs()
    for target, smiles in molecules.items():
        repeated = predictor.predict_many(smiles, target=target, qc_budget=.5, strict=True)
        assert [result.to_dict() for result in repeated] == results[target]
    assert existing and existing == jobs()
    summary = {"predictions": results, "job_ids": sorted(existing.values()), "resume": "passed"}
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
