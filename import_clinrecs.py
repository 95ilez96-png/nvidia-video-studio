"""Импорт проверенных клинических рекомендаций из официального API Минздрава.

Запуск: python import_clinrecs.py manifest.json

Manifest — список объектов с полями id, version, title, status, year,
age_group; необязательное поле publisher. Скрипт импортирует только записи
со статусом «Действует» или «Применяется», проверенным в официальной карточке.
Он не перебирает случайные ID и не определяет действующий статус по году.
"""
import asyncio
import json
import re
import sys
import tempfile
from pathlib import Path

import httpx
from supabase_knowledge import import_pdf_document

API_URL = "https://apicr.minzdrav.gov.ru/API.ashx"
ALLOWED_STATUSES = {"действует", "применяется"}
MAX_DOCUMENTS_PER_RUN = 20


def validate(item: dict) -> tuple[str, str]:
    required = ("id", "version", "title", "status", "year", "age_group")
    missing = [key for key in required if not str(item.get(key, "")).strip()]
    if missing:
        raise ValueError(f"Не заполнены обязательные поля: {', '.join(missing)}")
    if str(item["status"]).strip().casefold() not in ALLOWED_STATUSES:
        raise ValueError(f"Недопустимый статус: {item['status']}")
    if not re.fullmatch(r"\d{1,5}", str(item["id"])):
        raise ValueError(f"Некорректный ID: {item['id']}")
    if not re.fullmatch(r"\d{1,3}", str(item["version"])):
        raise ValueError(f"Некорректная версия: {item['version']}")
    return str(item["id"]), str(item["version"])


async def download_pdf(client: httpx.AsyncClient, doc_id: str, version: str) -> bytes:
    response = await client.get(
        API_URL,
        params={"op": "GetClinrecPdf", "id": f"{doc_id}_{version}"},
        headers={"User-Agent": "MedicalKnowledgeImporter/1.0"},
    )
    response.raise_for_status()
    data = response.content
    if not data.startswith(b"%PDF"):
        raise RuntimeError(f"API не вернул PDF для {doc_id}_{version}")
    if len(data) > 20 * 1024 * 1024:
        raise RuntimeError(f"PDF {doc_id}_{version} превышает лимит 20 МБ")
    return data


async def main(manifest_path: str) -> None:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Manifest должен быть непустым JSON-массивом.")
    if len(manifest) > MAX_DOCUMENTS_PER_RUN:
        raise ValueError(f"Не более {MAX_DOCUMENTS_PER_RUN} документов за запуск.")

    results = []
    async with httpx.AsyncClient(timeout=90, follow_redirects=True) as client:
        for item in manifest:
            doc_id, version = validate(item)
            source_url = f"{API_URL}?op=GetClinrecPdf&id={doc_id}_{version}"
            pdf = await download_pdf(client, doc_id, version)
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(pdf)
                tmp_path = tmp.name
            try:
                result = await import_pdf_document(
                    path=tmp_path,
                    title=str(item["title"]).strip(),
                    source_type="clinical",
                    source_url=source_url,
                    publisher=str(item.get("publisher", "Минздрав России")).strip(),
                    version=version,
                    approved_date=str(item["year"]).strip(),
                    status=str(item["status"]).strip(),
                )
                result["registry_id"] = doc_id
                result["age_group"] = str(item["age_group"]).strip()
                results.append(result)
                print(json.dumps(result, ensure_ascii=False))
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    print(json.dumps({"imported": len(results), "results": results}, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Укажите путь к manifest.json")
    asyncio.run(main(sys.argv[1]))
