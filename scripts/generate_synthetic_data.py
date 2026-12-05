"""Seed the Finance Auditing & Logistics Management database and export ground-truth labels."""

from __future__ import annotations

import argparse

from src.analytics.synthetic_generator import generate_synthetic_benchmark
from src.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic audit & logistics dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/synthetic/ground_truth_labels.json")
    args = parser.parse_args()

    settings = get_settings()
    db_url = f"sqlite:///{settings.database_path}"
    labels = generate_synthetic_benchmark(db_url=db_url, seed=args.seed, labels_out_path=args.out)
    print(
        f"Seeded DB at {settings.database_path} with {len(labels)} labeled anomalies -> {args.out}"
    )


if __name__ == "__main__":
    main()
