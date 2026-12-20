"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .model import DEFAULT_ARTIFACT_DIR, predict_customers, train_and_save


def _read_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.input_file:
        raw = json.loads(Path(args.input_file).read_text(encoding="utf-8"))
    elif args.input:
        raw = json.loads(args.input)
    else:
        raise ValueError("Provide either --input or --input-file.")

    records = raw if isinstance(raw, list) else [raw]
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("Input must be a JSON object or a list of JSON objects.")
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthetic AI/ML customer churn demo")
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help="Directory for the trained model and metrics (default: artifacts)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", help="Train and save the demo model")

    predict_parser = commands.add_parser("predict", help="Predict churn for one or more records")
    inputs = predict_parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", help="A JSON object or array of objects")
    inputs.add_argument("--input-file", help="Path to a JSON object or array of objects")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "train":
            metrics = train_and_save(args.artifact_dir)
            print(json.dumps(metrics, indent=2))
            print(f"\nSaved model and metrics to {args.artifact_dir}")
        elif args.command == "predict":
            predictions = predict_customers(_read_records(args), args.artifact_dir)
            print(json.dumps(predictions, indent=2))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
