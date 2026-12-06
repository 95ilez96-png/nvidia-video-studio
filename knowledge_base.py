import os
import re
import sqlite3

DB_PATH = os.getenv("KNOWLEDGE_DB_PATH", "medical_knowledge.sqlite3")
CHUNK_SIZE = 1400
CHUNK_OVERLAP = 180


def connect():
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        source_type TEXT NOT NULL CHECK(source_type IN ('clinical','education')),
        source_url TEXT NOT NULL DEFAULT '',
        version TEXT NOT NULL DEFAULT '',
        approved_date TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'unknown',
        publisher TEXT NOT NULL DEFAULT '',
        added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER NOT NULL,
        section TEXT NOT NULL DEFAULT '',
        content TEXT NOT NULL
    )""")
    db.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        content, section, title, source_type, source_url, tokenize='unicode61'
    )""")
    db.commit()
    return db


def split_text(text):
    text = re.sub(r"[ \t]+", " ", text.replace("\x00", " "))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    result, start = [], 0
    while start < len(text):
        end = min(len(text), start + CHUNK_SIZE)
        if end < len(text):
            candidates = [text.rfind("\n", start, end), text.rfind(". ", start, end), text.rfind(" ", start, end)]
            boundary = max(candidates)
            if boundary > start + CHUNK_SIZE // 2:
                end = boundary + 1
        part = text[start:end].strip()
        if part:
            result.append(part)
        if end >= len(text):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return result


def add_document(title, source_type, text, source_url="", version="", approved_date="", status="unknown", publisher="", section=""):
    if source_type not in {"clinical", "education"}:
        raise ValueError("source_type must be clinical or education")
    parts = split_text(text)
    if not parts:
        raise ValueError("No extractable text found")
    with connect() as db:
        cur = db.execute(
            """INSERT INTO documents(title,source_type,source_url,version,approved_date,status,publisher)
            VALUES(?,?,?,?,?,?,?)""",
            (title, source_type, source_url, version, approved_date, status, publisher),
        )
        doc_id = cur.lastrowid
        for part in parts:
            cur = db.execute(
                "INSERT INTO chunks(document_id,section,content) VALUES(?,?,?)",
                (doc_id, section, part),
            )
            db.execute(
                "INSERT INTO chunks_fts(rowid,content,section,title,source_type,source_url) VALUES(?,?,?,?,?,?)",
                (cur.lastrowid, part, section, title, source_type, source_url),
            )
        return doc_id


def extract_pdf_text(path):
    from pypdf import PdfReader
    reader = PdfReader(path)
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def import_pdf(path, title, source_type, source_url="", version="", approved_date="", status="unknown", publisher=""):
    return add_document(
        title, source_type, extract_pdf_text(path), source_url, version,
        approved_date, status, publisher
    )


def search_knowledge(query, source_type=None, limit=5):
    terms = [x for x in re.findall(r"[\w-]+", query.lower()) if len(x) > 2][:12]
    if not terms:
        return []
    match = " OR ".join('"' + x.replace('"', '""') + '"' for x in terms)
    sql = """SELECT c.content,c.section,d.title,d.source_type,d.source_url,
             d.version,d.approved_date,d.status,d.publisher
             FROM chunks_fts f JOIN chunks c ON c.id=f.rowid
             JOIN documents d ON d.id=c.document_id WHERE chunks_fts MATCH ?"""
    params = [match]
    if source_type:
        sql += " AND d.source_type=?"
        params.append(source_type)
    sql += " ORDER BY bm25(chunks_fts) LIMIT ?"
    params.append(max(1, min(limit, 8)))
    try:
        with connect() as db:
            return [dict(row) for row in db.execute(sql, params).fetchall()]
    except sqlite3.OperationalError:
        return []


def build_evidence_context(query):
    found = search_knowledge(query, "clinical", 4) + search_knowledge(query, "education", 4)
    blocks = []
    for i, item in enumerate(found, 1):
        kind = "Клиническая рекомендация" if item["source_type"] == "clinical" else "Учебный материал"
        meta = f"Источник {i}: {item['title']} | {kind}"
        for key, label in (("version","версия"),("approved_date","дата"),("status","статус"),("publisher","издатель/организация"),("section","раздел"),("source_url","ссылка")):
            value = item.get(key)
            if value and (key != "status" or value != "unknown"):
                meta += f" | {label}: {value}"
        blocks.append(meta + "\n" + item["content"])
    return "\n\n".join(blocks), found


def list_documents():
    with connect() as db:
        rows = db.execute(
            "SELECT id,title,source_type,source_url,version,approved_date,status,publisher,added_at FROM documents ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]
