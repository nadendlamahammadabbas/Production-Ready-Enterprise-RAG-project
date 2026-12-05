"""
Compares naive character chunking vs. structure-aware + first-class table indexing
on a synthetic financial/logistics tabular document (TAT-QA / FinSage principle).
"""

from __future__ import annotations

from src.ingestion.chunker import RecursiveChunker
from src.ingestion.document_loader import Document
from src.ingestion.table_store import extract_tables_from_document, tables_to_index_chunks


def run_comparison() -> dict:
    sample_doc = Document(
        content=(
            "[Page 1]\n\n"
            "## Carrier Freight Rate Card (INR)\n\n"
            "| Carrier | Route | Rate Per Kg (INR) | Base Fee (INR) | SLA Days |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| BlueDart Freight | Mumbai-Delhi | 25.00 | 1500.00 | 4 |\n"
            "| Delhivery Express | Delhi-Mumbai | 40.00 | 2000.00 | 2 |\n"
            "| Gati Cargo | Chennai-Bangalore | 18.50 | 1200.00 | 3 |\n"
        ),
        metadata={"filename": "rate_card.md"},
    )

    naive_chunker = RecursiveChunker(chunk_size=140, chunk_overlap=20, parent_child=False)
    naive_chunks = naive_chunker.chunk_document(sample_doc)
    naive_preserves_headers_per_row = sum(
        1 for c in naive_chunks if "Rate Per Kg" in c.text and "Gati Cargo" in c.text
    )

    tables = extract_tables_from_document(sample_doc)
    table_chunks = tables_to_index_chunks(tables, sample_doc.metadata)
    row_chunks_with_headers = sum(
        1
        for c in table_chunks
        if c.metadata.get("table_chunk_kind") == "row"
        and "Rate Per Kg" in c.text
        and "INR" in c.text
    )

    return {
        "naive_chunks": len(naive_chunks),
        "naive_rows_with_header_and_unit": naive_preserves_headers_per_row,
        "first_class_tables": len(tables),
        "first_class_table_chunks": len(table_chunks),
        "first_class_rows_with_header_and_unit": row_chunks_with_headers,
    }


if __name__ == "__main__":
    print(run_comparison())
