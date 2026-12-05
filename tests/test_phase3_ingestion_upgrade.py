"""
Phase 3 ingestion tests: XLSX, CSV, EML, image OCR validation, TableStore,
structured finance/logistics Pydantic extractors, and HumanReviewQueue.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import openpyxl
import pytest
from src.ingestion.document_loader import Document, DocumentLoader
from src.ingestion.extractors import extract_structured_document
from src.ingestion.review_queue import HumanReviewQueue
from src.ingestion.table_store import (
    TableStore,
    extract_tables_from_document,
    tables_to_index_chunks,
)
from src.pipeline.rag_pipeline import RAGPipeline
from src.utils.exceptions import DocumentLoadError


class TestMultiFormatLoaders:
    def test_loads_xlsx_csv_and_eml(self, tmp_path):
        # XLSX
        xlsx_path = tmp_path / "ledger.xlsx"
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Invoices"
        ws.append(["Invoice No", "Amount (INR)"])
        ws.append(["INV-100", "25000.00"])
        wb.save(xlsx_path)

        # CSV
        csv_path = tmp_path / "shipments.csv"
        csv_path.write_text("Tracking,Carrier,Status\nTRK-1,BlueDart,Delivered\n", encoding="utf-8")

        # EML
        eml_path = tmp_path / "notice.eml"
        eml_path.write_text(
            "From: billing@vendor.example\n"
            "Subject: Tax Invoice INV-778\n"
            "Date: Fri, 05 Dec 2026 10:00:00 +0000\n\n"
            "Invoice No: INV-778\nTotal Amount: INR 15000.00\n",
            encoding="utf-8",
        )

        loader = DocumentLoader()
        d_xlsx = loader.load(xlsx_path)
        assert "| Invoice No | Amount (INR) |" in d_xlsx.content
        assert d_xlsx.metadata["file_type"] == "xlsx"

        d_csv = loader.load(csv_path)
        assert "| Tracking | Carrier | Status |" in d_csv.content

        d_eml = loader.load(eml_path)
        assert d_eml.metadata["doc_type"] == "invoice"
        assert "INV-778" in d_eml.content

    def test_image_magic_byte_validation_and_ocr(self, tmp_path):
        bad_png = tmp_path / "bad.png"
        bad_png.write_bytes(b"NOT_PNG")
        loader = DocumentLoader()
        with pytest.raises(DocumentLoadError, match="PNG magic-byte"):
            loader.load(bad_png)

        ok_png = tmp_path / "receipt.png"
        ok_png.write_bytes(b"\x89PNG\r\n\x1a\nfake-image-bytes")
        with patch.object(
            DocumentLoader, "_ocr_image_file", return_value="Invoice No: RCP-42 Total: 500"
        ):
            d_img = loader.load(ok_png)
            assert d_img.metadata["ocr_used"] is True
            assert "RCP-42" in d_img.content


class TestTableStoreAndExtractors:
    def test_extracts_first_class_tables_and_row_chunks(self, tmp_path):
        doc = Document(
            content=(
                "[Page 1]\n\n"
                "## Rate Card\n\n"
                "| Carrier | Rate (INR) |\n"
                "| --- | --- |\n"
                "| BlueDart | 25.00 |\n"
            ),
            metadata={"filename": "rates.md"},
        )
        tables = extract_tables_from_document(doc)
        assert len(tables) == 1
        assert tables[0].headers == ["Carrier", "Rate (INR)"]
        assert tables[0].units == ["", "INR"]
        assert tables[0].page == 1

        chunks = tables_to_index_chunks(tables, doc.metadata)
        assert len(chunks) == 2
        assert "Rate (INR)=25.00 INR" in chunks[1].text

        store = TableStore(namespace="t_ns", base_dir=tmp_path)
        store.add_tables(tables)
        store.save()
        reloaded = TableStore(namespace="t_ns", base_dir=tmp_path)
        assert len(reloaded.list_tables()) == 1
        assert reloaded.delete_by_doc_id(doc.doc_id) == 1

    def test_extracts_invoice_and_queues_low_confidence_fields(self, tmp_path):
        doc = Document(
            content="Tax Invoice\nInvoice No: INV-2026-88\nTotal Amount: INR 45000.00\n",
            metadata={"filename": "inv.txt", "doc_type": "invoice"},
        )
        res = extract_structured_document(doc)
        assert res["fields"]["invoice_number"]["value"] == "INV-2026-88"
        assert "tax_id" in res["low_confidence_fields"]

        queue = HumanReviewQueue(namespace="q_ns", base_dir=tmp_path)
        item = queue.enqueue(
            doc_id=doc.doc_id,
            filename="inv.txt",
            doc_type="invoice",
            low_confidence_fields=res["low_confidence_fields"],
            extracted_fields=res["fields"],
            min_confidence=res["min_confidence"],
        )
        assert len(queue.list_items(status="pending")) == 1
        resolved = queue.resolve(item.id, "approved")
        assert resolved is not None and resolved.status == "approved"

    def test_pipeline_wires_tables_and_review_queue(self, tmp_path, monkeypatch):
        from src import config

        config.get_settings.cache_clear()
        monkeypatch.setenv("VECTOR_INDEX_DIR", str(tmp_path / "idx"))
        monkeypatch.setenv("ENABLE_CACHE", "false")
        monkeypatch.setenv("USE_RERANKER", "false")

        fake_embedder = MagicMock()
        fake_embedder.embed_texts.side_effect = lambda texts: np.ones(
            (len(texts), 768), dtype="float32"
        )
        fake_embedder.embed_query.return_value = np.ones(768, dtype="float32")

        csv_file = tmp_path / "invoice_lines.csv"
        csv_file.write_text("Invoice No,Item,Amount (INR)\nINV-900,Pump,12000\n", encoding="utf-8")

        with (
            patch(
                "src.pipeline.rag_pipeline.SentenceTransformerEmbedder.get_singleton",
                return_value=fake_embedder,
            ),
            patch(
                "src.retrieval.retriever.SentenceTransformerEmbedder.get_singleton",
                return_value=fake_embedder,
            ),
            patch("src.pipeline.rag_pipeline.get_generator", return_value=MagicMock()),
        ):
            pipeline = RAGPipeline(namespace="p3_ing")
            res = pipeline.ingest_file(csv_file)
            assert res["tables_extracted"] == 1
            assert res["review_queued"] == 1
            assert len(pipeline.table_store.list_tables()) == 1
            assert len(pipeline.review_queue.list_items(status="pending")) == 1

        config.get_settings.cache_clear()
