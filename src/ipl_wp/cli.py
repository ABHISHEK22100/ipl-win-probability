"""Command-line entry point: download, parse, train, evaluate."""

from __future__ import annotations

import argparse
import sys

from ipl_wp.download import download_ipl_json
from ipl_wp.pipeline import run_evaluate, run_parse, run_train


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IPL win-probability pipeline")
    parser.add_argument(
        "command",
        choices=["download", "parse", "train", "evaluate", "all"],
    )
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args(argv)

    if args.command in {"download", "all"}:
        path = download_ipl_json(force=args.force_download)
        print(f"Data ready in {path}")
    if args.command in {"parse", "all"}:
        matches, deliveries = run_parse()
        print(f"Parsed {len(matches)} matches and {len(deliveries)} deliveries")
    if args.command in {"train", "all"}:
        run_train()
        print("Trained models and wrote ball-level predictions")
    if args.command in {"evaluate", "all"}:
        snapshot = run_evaluate()
        print("Evaluation complete")
        for row in snapshot["comparison"]:
            print(
                f"{row['model']}: log_loss={row['log_loss']:.4f} "
                f"brier={row['brier']:.4f} n={row['n']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
