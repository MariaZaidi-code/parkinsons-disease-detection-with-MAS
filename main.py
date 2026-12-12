"""CLI entry point: trains the MAS pipeline and optionally predicts one case.

Examples:
    python main.py                                # synthetic demo data
    python main.py --data data/parkinsons.csv     # real UCI dataset
    python main.py --predict '{"MDVP:Fo(Hz)": 119.9, ...}'   # one case
"""
from __future__ import annotations

import argparse
import json

from agents import OrchestratorAgent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parkinson's Disease Detection with MAS (Multi-Agent System)")
    parser.add_argument("--data", help="Path to CSV with a 'status' target column")
    parser.add_argument("--n-samples", type=int, default=195,
                        help="Synthetic sample count when --data is omitted")
    parser.add_argument("--predict", help="JSON dict of voice features for one case")
    parser.add_argument("--output", help="Write the JSON report to this path")
    args = parser.parse_args()

    orchestrator = OrchestratorAgent()
    report = orchestrator.run_pipeline(data_path=args.data, n_samples=args.n_samples)

    if args.predict:
        report["prediction"] = orchestrator.predict(json.loads(args.predict))

    print(json.dumps(report, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
