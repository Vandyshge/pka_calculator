"""Submit independent pKa and pKaH tests, then exit without waiting for Slurm."""
import argparse
import json

from pka_calculator import Predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    predictor = Predictor(args.bundle, profile=args.profile, run_dir=args.run_dir)
    queries = {
        "pka": ["O=C(O)CCC(=O)O", "Oc1ccc(O)cc1"],
        "pkah": ["NCCN(CC)CC", "CCN(CC)CC"],
    }
    for target, smiles in queries.items():
        run_id = predictor.submit(smiles, target=target, mode="hybrid")
        print(json.dumps({"target": target, "run_id": run_id}), flush=True)


if __name__ == "__main__":
    main()
