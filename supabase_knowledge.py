import os
import re
from pathlib import Path

import httpx
from pypdf import PdfReader

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
UPLOAD_DIR = Path(os.getenv("MEDICAL_UPLOAD_DIR", "/tmp/medical_uploads"))
MAX_PDF_BYTES = int(os.getenv("MAX_PDF_BYTES", str(20 * 1024 * 1024)))


class KnowledgeBaseError(RuntimeError):
    pass


def _headers():
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        raise KnowledgeBaseError("Supabase is not configured. Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY.")
    return {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type": "application/json",
    }


def split_text(text: str, size: int = 1400, overlap: int = 180) -> list[str]:
    text = re.sub(r"[ \\t]+", " ", text.replace("\x00", " "))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            boundary = max(
                text.rfind("\n", start, end),
                text.rfind(". ", start, end),
                text.rfind(" ", start, end),
            )
            if boundary > start + size // 2:
                end = boundary + 1
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def extract_pdf(path: str) -> tuple[str, int]:
    file_path = Path(path)
    if not file_path.is_file():
        raise KnowledgeBaseError("PDF file not found.")
    if file_path.stat().st_size > MAX_PDF_BYTES:
        raise KnowledgeBaseError("PDF is too large for the configured upload limit.")
    reader = PdfReader(str(file_path))
    if reader.is_encrypted:
        raise KnowledgeBaseError("Encrypted PDFs are not supported.")
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        content = (page.extract_text() or "").strip()
        if content:
            pages.append(f"[Страница {page_number}]\n{content}")
    text = "\n\n".join(pages)
    if len(text.strip()) < 100:
        raise KnowledgeBaseError("Не удалось извлечь текст. Возможно, PDF состоит из сканов.")
    return text, len(reader.pages)


async def _postgrest(path: str, payload=None, params=None, prefer=None):
    headers = _headers()
    if prefer:
        headers["Prefer"] = prefer
    async with httpx.AsyncClient(timeout=45) as client:
        response = await client.post(
            f"{SUPABASE_URL}/rest/v1/{path}",
            headers=headers,
            json=payload,
            params=params,
        )
        response.raise_for_status()
        if response.content:
            return response.json()
        return None


async def import_pdf_document(
    path: str,
    title: str,
    source_type: str,
    source_url: str = "",
    publisher: str = "",
    version: str = "",
    approved_date: str = "",
    status: str = "unknown",
    registry_id: str = "",
    age_group: str = "",
) -> dict:
    if source_type not in {"clinical", "education"}:
        raise KnowledgeBaseError("source_type must be clinical or education.")
    text, page_count = extract_pdf(path)
    chunks = split_text(text)
    doc_rows = await _postgrest(
        "medical_documents",
        [{
            "title": title.strip(),
            "source_type": source_type,
            "source_url": source_url.strip(),
            "publisher": publisher.strip(),
            "version": version.strip(),
            "approved_date": approved_date.strip(),
            "status": status.strip() or "unknown",
            "registry_id": registry_id.strip(),
            "age_group": age_group.strip(),
            "language": "ru",
        }],
        params={"select": "id,title"},
        prefer="return=representation",
    )
    if not doc_rows:
        raise KnowledgeBaseError("Supabase did not return the created document ID.")
    document_id = doc_rows[0]["id"]
    payload = [
        {
            "document_id": document_id,
            "section": "",
            "page_start": None,
            "page_end": None,
            "content": chunk,
        }
        for chunk in chunks
    ]
    # Keep each request comfortably below PostgREST payload limits.
    for offset in range(0, len(payload), 50):
        await _postgrest("medical_chunks", payload[offset:offset + 50], prefer="return=minimal")
    return {
        "document_id": document_id,
        "title": title,
        "pages": page_count,
        "chunks": len(chunks),
    }


async def search_knowledge(query: str, source_type: str | None = None, limit: int = 8) -> list[dict]:
    if not query.strip() or not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        return []
    params = {
        "p_query": query[:500],
        "p_source_type": source_type,
        "p_limit": max(1, min(limit, 20)),
    }
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            f"{SUPABASE_URL}/rest/v1/rpc/search_medical_knowledge",
            headers=_headers(),
            json=params,
        )
        response.raise_for_status()
        data = response.json()
    return data if isinstance(data, list) else []


async def build_evidence_context(query: str) -> tuple[str, list[dict]]:
    clinical, education = await __import__("asyncio").gather(
        search_knowledge(query, "clinical", 4),
        search_knowledge(query, "education", 4),
    )
    results = clinical + education
    blocks = []
    for i, item in enumerate(results, 1):
        kind = "Клиническая рекомендация" if item["source_type"] == "clinical" else "Учебное пособие"
        meta = f"Источник {i}: {item['title']} | тип: {kind}"
        for key, label in (
            ("version", "версия"),
            ("approved_date", "дата"),
            ("status", "статус"),
            ("publisher", "организация/издатель"),
            ("section", "раздел"),
            ("source_url", "ссылка"),
            ("page_start", "страница от"),
            ("page_end", "страница до"),
        ):
            value = item.get(key)
            if value not in (None, "", "unknown"):
                meta += f" | {label}: {value}"
        blocks.append(meta + "\n" + item["content"])
    return "\n\n".join(blocks), results
