import csv
import json
from dataclasses import asdict

from .api import Predictor


def register(sub):
    parser = sub.add_parser("predict-smiles", help="predict pKa/pKaH directly from SMILES")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smiles")
    source.add_argument("--csv", help="input CSV with a smiles column")
    parser.add_argument("--target", choices=["pka", "pkah"], required=True)
    parser.add_argument("--mode", choices=["ml", "auto", "hybrid"], default="auto")
    parser.add_argument("--bundle", help="model bundle TOML (or PKA_MODEL_BUNDLE)")
    parser.add_argument("--profile", help="cluster profile TOML (or PKA_CLUSTER_PROFILE)")
    parser.add_argument("--run-dir", default=".pka-runs")
    parser.add_argument("--qc-budget", type=float)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--submit", action="store_true", help="return a persistent run ID")
    parser.set_defaults(func=run)
    for action in ("status", "result", "resume"):
        command = sub.add_parser(f"prediction-{action}", help=f"{action} a SMILES prediction run")
        command.add_argument("run_id")
        command.add_argument("--run-dir", default=".pka-runs")
        if action == "result":
            command.add_argument("--wait", action="store_true")
            command.add_argument("--timeout", type=float, default=3600)
        command.set_defaults(func=run_action, action=action)


def run(args):
    predictor = Predictor(args.bundle, profile=args.profile, run_dir=args.run_dir)
    smiles = [args.smiles]
    if args.csv:
        with open(args.csv, encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or "smiles" not in reader.fieldnames:
                raise ValueError("CSV requires a smiles column")
            smiles = [row["smiles"] for row in reader]
    if args.submit:
        run_id = predictor.submit(
            smiles, target=args.target, mode=args.mode, qc_budget=args.qc_budget, strict=args.strict,
        )
        print(json.dumps({"run_id": run_id}))
        return
    results = predictor.predict_many(
        smiles, target=args.target, mode=args.mode, qc_budget=args.qc_budget, strict=args.strict,
    )
    records = [result.to_dict() for result in results]
    print(json.dumps(records[0] if args.smiles is not None else records, indent=2, allow_nan=False))


def run_action(args):
    from . import runs

    if args.action == "result":
        rows = runs.result(args.run_dir, args.run_id, wait=args.wait, timeout=args.timeout)
        payload = [row.to_dict() for row in rows] if rows is not None else None
    else:
        payload = asdict(getattr(runs, args.action)(args.run_dir, args.run_id))
    print(json.dumps(payload, indent=2, allow_nan=False))
