"""Compare retrieval quality across two embedding snapshots on labeled JSONL."""
from __future__ import annotations

import argparse
import json

from embedding_drift_lib.evaluation_dataset import compare_labeled_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="Baseline JSONL evaluation set")
    parser.add_argument("--current", required=True, help="Current JSONL evaluation set")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", help="Optional path for the JSON report")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    report = compare_labeled_jsonl(args.baseline, args.current, k=args.k)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
