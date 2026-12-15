"""Exercise a failed neutral worker and a reconnect using an isolated validation run."""
import argparse
import json
from pathlib import Path

from pka_calculator import Predictor
from pka_calculator.prediction.qc import OrcaXTB


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    original = OrcaXTB.prepare_stage

    def prepare_with_one_failure(self, directory, name, states):
        project = original(self, directory, name, states)
        if name == "neutral-r0":
            # Damage exactly one staged input in this disposable validation run.
            path = sorted(project.glob("calculations/**/input.inp"))[0]
            path.write_text("! INVALID_SMOKE_TEST_KEYWORD\n", encoding="utf-8")
        return project

    OrcaXTB.prepare_stage = prepare_with_one_failure
    predictor = Predictor(args.bundle, profile=args.profile, run_dir=args.run_dir)
    run_id = predictor.submit(["CC(=O)O", "O=C(O)c1ccccc1"], target="pka", mode="hybrid")
    print(json.dumps({"run_id": run_id}), flush=True)


if __name__ == "__main__":
    main()
