"""Backup script for FAISS/BM25 vector indexes and SQLite conversation DB."""

from __future__ import annotations

import argparse
import tarfile
from datetime import UTC, datetime
from pathlib import Path

from src.config import get_settings


def create_backup(output_dir: Path) -> Path:
    settings = get_settings()
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    archive_path = output_dir / f"rag_backup_{stamp}.tar.gz"

    with tarfile.open(archive_path, "w:gz") as tar:
        if settings.vector_index_dir.exists():
            tar.add(settings.vector_index_dir, arcname="vector_index")
        if settings.database_path.exists():
            tar.add(settings.database_path, arcname="enterprise_rag.db")

    return archive_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Back up Enterprise RAG vector indexes & DB.")
    parser.add_argument("--out", default="./backups", help="Output backup directory")
    args = parser.parse_args()
    path = create_backup(Path(args.out))
    print(f"Backup created: {path}")


if __name__ == "__main__":
    main()
