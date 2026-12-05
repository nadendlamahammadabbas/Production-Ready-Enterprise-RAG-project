"""
Validated Pydantic schemas & deterministic extractors for Finance and Logistics
documents (Invoices, Purchase Orders, Bills of Lading, Packing Lists, Bank Statements)
with per-field confidence scoring.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import BaseModel, Field

from src.ingestion.document_loader import Document


class FieldValue(BaseModel):
    value: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ExtractedInvoice(BaseModel):
    doc_type: str = "invoice"
    invoice_number: FieldValue
    vendor_name: FieldValue
    tax_id: FieldValue
    invoice_date: FieldValue
    currency: FieldValue
    total_amount: FieldValue  # Decimal string for lossless JSON serialization
    tax_amount: FieldValue


class ExtractedPO(BaseModel):
    doc_type: str = "po"
    po_number: FieldValue
    vendor_name: FieldValue
    order_date: FieldValue
    currency: FieldValue
    total_amount: FieldValue


class ExtractedBillOfLading(BaseModel):
    doc_type: str = "bol"
    bol_number: FieldValue
    carrier_name: FieldValue
    origin_port: FieldValue
    dest_port: FieldValue
    incoterm: FieldValue
    gross_weight_kg: FieldValue


class ExtractedPackingList(BaseModel):
    doc_type: str = "packing_list"
    packing_list_no: FieldValue
    total_cartons: FieldValue
    gross_weight_kg: FieldValue
    net_weight_kg: FieldValue


class ExtractedBankStatement(BaseModel):
    doc_type: str = "bank_statement"
    account_number: FieldValue
    statement_period: FieldValue
    opening_balance: FieldValue
    closing_balance: FieldValue
    currency: FieldValue


def _extract_field(text: str, pattern: str, confidence_hit: float = 0.90) -> FieldValue:
    m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    if m:
        val = m.group(1).strip()
        if val:
            return FieldValue(value=val, confidence=confidence_hit)
    return FieldValue(value=None, confidence=0.25)


def _extract_decimal_field(text: str, pattern: str) -> FieldValue:
    m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    if m:
        raw = m.group(1).replace(",", "").strip()
        try:
            dec = Decimal(raw)
            return FieldValue(value=str(dec), confidence=0.92)
        except InvalidOperation:
            return FieldValue(value=raw, confidence=0.45)
    return FieldValue(value=None, confidence=0.20)


def extract_structured_document(doc: Document) -> dict[str, Any]:
    """
    Extract structured fields + per-field confidence based on `doc.metadata['doc_type']`.
    Returns {doc_type, fields, min_confidence, low_confidence_fields}.
    """
    text = doc.content
    doc_type = str(doc.metadata.get("doc_type", "general"))
    model: BaseModel | None = None

    if doc_type == "invoice":
        model = ExtractedInvoice(
            invoice_number=_extract_field(
                text, r"invoice\s*(?:no|number|#)\s*[:\-]?\s*([A-Z0-9\-/]+)"
            ),
            vendor_name=_extract_field(text, r"(?:vendor|supplier|from)\s*[:\-]\s*([^\n]+)", 0.85),
            tax_id=_extract_field(
                text, r"(?:gstin|tax\s*id|vat)\s*[:\-]?\s*([A-Z0-9]{8,20})", 0.90
            ),
            invoice_date=_extract_field(
                text, r"(?:invoice\s*date|date)\s*[:\-]?\s*(\d{4}-\d{2}-\d{2})"
            ),
            currency=_extract_field(text, r"\b(INR|USD|EUR|GBP)\b", 0.88),
            total_amount=_extract_decimal_field(
                text,
                r"(?:total\s*amount|grand\s*total|total)\s*[:\-]?\s*(?:INR|USD|EUR|₹|\$)?\s*([\d,]+(?:\.\d+)?)",
            ),
            tax_amount=_extract_decimal_field(
                text,
                r"(?:tax\s*amount|gst|vat)\s*[:\-]?\s*(?:INR|USD|EUR|₹|\$)?\s*([\d,]+(?:\.\d+)?)",
            ),
        )
    elif doc_type == "po":
        model = ExtractedPO(
            po_number=_extract_field(
                text, r"(?:po|purchase\s*order)\s*(?:no|number|#)\s*[:\-]?\s*([A-Z0-9\-/]+)"
            ),
            vendor_name=_extract_field(text, r"(?:vendor|supplier)\s*[:\-]\s*([^\n]+)", 0.85),
            order_date=_extract_field(
                text, r"(?:order\s*date|date)\s*[:\-]?\s*(\d{4}-\d{2}-\d{2})"
            ),
            currency=_extract_field(text, r"\b(INR|USD|EUR|GBP)\b", 0.88),
            total_amount=_extract_decimal_field(
                text,
                r"(?:total\s*amount|total)\s*[:\-]?\s*(?:INR|USD|EUR|₹|\$)?\s*([\d,]+(?:\.\d+)?)",
            ),
        )
    elif doc_type == "bol":
        model = ExtractedBillOfLading(
            bol_number=_extract_field(
                text, r"(?:b/l|bill\s*of\s*lading)\s*(?:no|number|#)\s*[:\-]?\s*([A-Z0-9\-/]+)"
            ),
            carrier_name=_extract_field(text, r"(?:carrier|vessel)\s*[:\-]\s*([^\n]+)", 0.85),
            origin_port=_extract_field(
                text, r"(?:port\s*of\s*loading|origin)\s*[:\-]\s*([^\n]+)", 0.85
            ),
            dest_port=_extract_field(
                text, r"(?:port\s*of\s*discharge|destination)\s*[:\-]\s*([^\n]+)", 0.85
            ),
            incoterm=_extract_field(
                text, r"\b(EXW|FCA|CPT|CIP|DAP|DPU|DDP|FAS|FOB|CFR|CIF)\b", 0.90
            ),
            gross_weight_kg=_extract_decimal_field(
                text, r"gross\s*weight\s*[:\-]?\s*([\d,]+(?:\.\d+)?)"
            ),
        )
    elif doc_type == "packing_list":
        model = ExtractedPackingList(
            packing_list_no=_extract_field(
                text, r"packing\s*list\s*(?:no|number|#)\s*[:\-]?\s*([A-Z0-9\-/]+)"
            ),
            total_cartons=_extract_decimal_field(
                text, r"(?:total\s*cartons|cartons)\s*[:\-]?\s*(\d+)"
            ),
            gross_weight_kg=_extract_decimal_field(
                text, r"gross\s*weight\s*[:\-]?\s*([\d,]+(?:\.\d+)?)"
            ),
            net_weight_kg=_extract_decimal_field(
                text, r"net\s*weight\s*[:\-]?\s*([\d,]+(?:\.\d+)?)"
            ),
        )
    elif doc_type == "bank_statement":
        model = ExtractedBankStatement(
            account_number=_extract_field(
                text, r"account\s*(?:no|number|#)\s*[:\-]?\s*([A-Z0-9\-]+)"
            ),
            statement_period=_extract_field(text, r"period\s*[:\-]\s*([^\n]+)", 0.85),
            opening_balance=_extract_decimal_field(
                text, r"opening\s*balance\s*[:\-]?\s*(?:INR|USD|EUR|₹|\$)?\s*([\d,]+(?:\.\d+)?)"
            ),
            closing_balance=_extract_decimal_field(
                text, r"closing\s*balance\s*[:\-]?\s*(?:INR|USD|EUR|₹|\$)?\s*([\d,]+(?:\.\d+)?)"
            ),
            currency=_extract_field(text, r"\b(INR|USD|EUR|GBP)\b", 0.88),
        )

    if model is None:
        return {
            "doc_type": doc_type,
            "fields": {},
            "min_confidence": 1.0,
            "low_confidence_fields": [],
        }

    dumped = model.model_dump()
    confidences: list[float] = []
    low_fields: list[str] = []
    for key, val in dumped.items():
        if isinstance(val, dict) and "confidence" in val:
            conf = float(val["confidence"])
            confidences.append(conf)
            if conf < 0.75:
                low_fields.append(key)

    return {
        "doc_type": doc_type,
        "fields": dumped,
        "min_confidence": min(confidences) if confidences else 1.0,
        "low_confidence_fields": low_fields,
    }
