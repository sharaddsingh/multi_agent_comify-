"""Company knowledge base: store, retrieve, and extract text from uploaded files."""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from ..config import ROOT
from ..nlp import injection_flags
from ..store import now_iso
from .db import CopilotDB, new_id
from .models import KnowledgeIn

UPLOAD_DIR = ROOT / "data" / "knowledge"

ALLOWED_UPLOADS = {".txt", ".md", ".csv", ".pdf", ".docx"}
MAX_UPLOAD_BYTES = 2_000_000


def retrieve(db: CopilotDB, query: str, limit: int = 5) -> list[dict]:
    words = [w for w in re.findall(r"[a-z0-9]{3,}", query.lower()) if w not in {"the", "and", "for", "with"}]
    docs = db.query("SELECT * FROM kb_docs ORDER BY updated_at DESC")
    scored = []
    for doc in docs:
        hay = f"{doc['title']} {doc['category']} {doc['body']}".lower()
        score = sum(hay.count(w) for w in words) if words else 1
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda x: -x[0])
    return [d for _, d in scored[:limit]]


def save(db: CopilotDB, item: KnowledgeIn, filename: str = "") -> dict:
    if injection_flags(item.title + "\n" + item.body):
        raise ValueError("This document contains instructions aimed at the agents. Please reword it.")
    kid, now = new_id(), now_iso()
    db.execute(
        """INSERT INTO kb_docs (id, title, category, body, source_kind, filename, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?)""",
        (kid, item.title, item.category, item.body, item.source_kind, filename, now, now),
    )
    db.audit("knowledge.create", kid, item.title)
    return db.one("SELECT * FROM kb_docs WHERE id=?", (kid,))


def update(db: CopilotDB, kid: str, item: KnowledgeIn) -> dict:
    if not db.one("SELECT id FROM kb_docs WHERE id=?", (kid,)):
        raise KeyError(kid)
    if injection_flags(item.title + "\n" + item.body):
        raise ValueError("This document contains instructions aimed at the agents. Please reword it.")
    db.execute(
        "UPDATE kb_docs SET title=?, category=?, body=?, source_kind=?, updated_at=? WHERE id=?",
        (item.title, item.category, item.body, item.source_kind, now_iso(), kid),
    )
    db.audit("knowledge.update", kid, item.title)
    return db.one("SELECT * FROM kb_docs WHERE id=?", (kid,))


def delete(db: CopilotDB, kid: str) -> None:
    if not db.one("SELECT id FROM kb_docs WHERE id=?", (kid,)):
        raise KeyError(kid)
    db.execute("DELETE FROM kb_docs WHERE id=?", (kid,))
    db.audit("knowledge.delete", kid)


def store_upload(filename: str, data: bytes) -> str:
    """Keep the original reviewer file, then return its extracted text."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name) or "upload.bin"
    path = UPLOAD_DIR / f"{new_id()}_{safe}"
    path.write_bytes(data)
    return extract_upload(filename, data)


def extract_upload(filename: str, data: bytes) -> str:
    name = filename.lower()
    suffix = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    if suffix not in ALLOWED_UPLOADS:
        raise ValueError("Upload a TXT, Markdown, CSV, PDF or DOCX file.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("That file is larger than 2 MB.")
    if suffix in {".txt", ".md", ".csv"}:
        return data.decode("utf-8", errors="replace")
    if suffix == ".docx":
        return _docx_text(data)
    return _pdf_text(data)


def _docx_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        xml = zf.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    parts = [n.text for n in root.findall(".//w:t", ns) if n.text]
    text = " ".join(parts).strip()
    if not text:
        raise ValueError("No text could be read from that Word file.")
    return text


def _pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError("PDF upload needs the optional pypdf package. Paste the text instead, or install pypdf.") from exc
    reader = PdfReader(io.BytesIO(data))
    text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    if not text:
        raise ValueError("No text could be read from that PDF.")
    return text
