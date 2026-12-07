"""Автоматическое обнаружение и импорт действующих клинических рекомендаций.

Источник метаданных: независимый справочный каталог minzdrav.clinirec.ru,
который заявляет ежедневную синхронизацию с официальным рубрикатором.
Юридически значимый источник и PDF: официальный cr.minzdrav.gov.ru /
apicr.minzdrav.gov.ru. Перед клиническим применением проверяйте карточку
в официальном рубрикаторе.

Запуск:
  python import_clinrecs.py --discover-only
  python import_clinrecs.py --import --limit 20
  python import_clinrecs.py --import --limit 20 --age adults

Импорт ограничен 20 PDF за запуск, с задержкой между запросами.
"""
import argparse
import asyncio
import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

import httpx
from supabase_knowledge import import_pdf_document

CATALOG = "https://minzdrav.clinirec.ru"
SITEMAPS = (f"{CATALOG}/wp-sitemap-posts-kr-1.xml", f"{CATALOG}/sitemap_index.xml", f"{CATALOG}/wp-sitemap.xml")
API_URL = "https://apicr.minzdrav.gov.ru/API.ashx"
MAX_DOCUMENTS_PER_RUN = 20
DELAY_SECONDS = 0.7
USER_AGENT = "MedicalKnowledgeImporter/1.1 (+metadata verification)"


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript", "svg"}:
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript", "svg"} and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.parts.append(data.strip())


def page_text(html: str) -> str:
    parser = TextExtractor()
    parser.feed(html)
    return re.sub(r"\s+", " ", " ".join(parser.parts))


async def discover_urls(client: httpx.AsyncClient) -> list[str]:
    for sitemap in SITEMAPS:
        try:
            response = await client.get(sitemap)
            if response.status_code != 200 or "<" not in response.text[:100]:
                continue
            root = ET.fromstring(response.content)
            urls = []
            for node in root.iter():
                if node.tag.endswith("loc") and node.text:
                    url = node.text.strip()
                    if urlparse(url).netloc == urlparse(CATALOG).netloc and "/kr/" in url:
                        urls.append(url)
            if urls:
                return sorted(set(urls))
            # Sitemap index: follow child sitemap files.
            children = [n.text.strip() for n in root.iter() if n.tag.endswith("loc") and n.text]
            for child in children:
                if urlparse(child).netloc != urlparse(CATALOG).netloc:
                    continue
                try:
                    sub = await client.get(child)
                    subroot = ET.fromstring(sub.content)
                    urls.extend(
                        n.text.strip() for n in subroot.iter()
                        if n.tag.endswith("loc") and n.text and "/kr/" in n.text
                    )
                except Exception:
                    continue
            if urls:
                return sorted(set(urls))
        except Exception:
            continue
    raise RuntimeError("Не удалось получить sitemap каталога. Импорт остановлен без загрузки документов.")


def parse_card(url: str, text: str) -> dict | None:
    title_match = re.search(r"(?m)(?:^| )([^|]{3,180}?) — клинические рекомендации", text, re.I)
    title = title_match.group(1).strip(" —") if title_match else ""
    if not title:
        m = re.search(r"Клиническая рекомендация [«\"]([^»\"]+)[»\"]", text, re.I)
        title = m.group(1).strip() if m else ""
    id_match = re.search(r"(?:идентификатор в рубрикаторе|идентификатор документа)\s*[:—-]?\s*(\d{1,5})", text, re.I)
    version_match = re.search(r"(?:версия документа|версия)\s*[:—-]?\s*(\d{1,3})\b", text, re.I)
    year_match = re.search(r"(?:год пересмотра|год утверждения\s*/\s*пересмотра)\s*[:—-]?\s*((?:19|20)\d{2})", text, re.I)
    age_match = re.search(r"(?:возрастная категория|пациент(?:ы|ов))\s*[:—-]?\s*(взросл\w*|дет\w*|взросл\w* и дет\w*)", text, re.I)
    publisher_match = re.search(r"(?:разработчик|организация-разработчик)\s*[:—-]?\s*(.{5,220}?)(?:\s+(?:год|статус|профиль|объём|объем)\b|$)", text, re.I)
    applied = bool(re.search(r"(?:рекомендация применяется|статус\s*[:—-]?\s*одобрена|статус\s*[:—-]?\s*действует)", text, re.I))
    archived = bool(re.search(r"архивн\w*|не применяется|заменена новой версией", text, re.I))
    if not all((title, id_match, version_match, year_match, age_match)) or not applied or archived:
        return None
    age = age_match.group(1).lower()
    if "дет" in age and "взросл" not in age:
        age = "Дети"
    elif "дет" in age:
        age = "Взрослые и дети"
    else:
        age = "Взрослые"
    publisher = publisher_match.group(1).strip(" .—-") if publisher_match else "Не указан в карточке каталога"
    return {
        "id": id_match.group(1),
        "version": version_match.group(1),
        "title": title,
        "status": "Применяется",
        "year": year_match.group(1),
        "age_group": age,
        "publisher": publisher,
        "source_url": url,
    }


async def already_imported(client: httpx.AsyncClient, doc_id: str, version: str) -> bool:
    base = os.getenv("SUPABASE_URL", "").rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
    if not base or not key:
        raise RuntimeError("SUPABASE_URL или SUPABASE_SERVICE_ROLE_KEY не настроен")
    response = await client.get(
        f"{base}/rest/v1/medical_documents",
        headers={"apikey": key, "Authorization": f"Bearer {key}"},
        params={"select": "id", "source_type": "eq.clinical", "registry_id": f"eq.{doc_id}", "version": f"eq.{version}", "limit": "1"},
    )
    response.raise_for_status()
    return bool(response.json())

async def download_pdf(client: httpx.AsyncClient, doc_id: str, version: str) -> bytes:
    response = await client.get(
        API_URL,
        params={"op": "GetClinrecPdf", "id": f"{doc_id}_{version}"},
    )
    response.raise_for_status()
    data = response.content
    if not data.startswith(b"%PDF"):
        raise RuntimeError(f"Официальный API не вернул PDF для {doc_id}_{version}")
    if len(data) > 20 * 1024 * 1024:
        raise RuntimeError(f"PDF {doc_id}_{version} превышает 20 МБ")
    return data


async def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--discover-only", action="store_true")
    mode.add_argument("--import", dest="do_import", action="store_true")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--age", choices=("adults", "children", "all"), default="all")
    parser.add_argument("--manifest", default="clinrecs_manifest.json")
    args = parser.parse_args()
    if not 1 <= args.limit <= MAX_DOCUMENTS_PER_RUN:
        raise ValueError(f"--limit должен быть от 1 до {MAX_DOCUMENTS_PER_RUN}")

    headers = {"User-Agent": USER_AGENT}
    async with httpx.AsyncClient(timeout=45, follow_redirects=True, headers=headers) as client:
        urls = await discover_urls(client)
        records = []
        for url in urls:
            try:
                response = await client.get(url)
                response.raise_for_status()
                record = parse_card(url, page_text(response.text))
                if record:
                    if args.age == "adults" and record["age_group"] == "Дети":
                        continue
                    if args.age == "children" and record["age_group"] == "Взрослые":
                        continue
                    records.append(record)
            except Exception as exc:
                print(json.dumps({"url": url, "error": type(exc).__name__}, ensure_ascii=False))
        records.sort(key=lambda x: (x["title"].casefold(), x["age_group"]))
        Path(args.manifest).write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"discovered_active_candidates": len(records), "manifest": args.manifest}, ensure_ascii=False))
        if args.discover_only:
            return

        imported = []
        # Existing registry_id/version records are skipped by the importer check below.
        for item in records:
            if len(imported) >= args.limit:
                break
            doc_id, version = item["id"], item["version"]
            source_url = item["source_url"]
            try:
                if await already_imported(client, doc_id, version):
                    print(json.dumps({"id": doc_id, "version": version, "skipped": "already imported"}, ensure_ascii=False))
                    continue
                pdf = await download_pdf(client, doc_id, version)
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                    tmp.write(pdf)
                    tmp_path = tmp.name
                try:
                    result = await import_pdf_document(
                        path=tmp_path,
                        title=item["title"],
                        source_type="clinical",
                        source_url=source_url,
                        publisher=item["publisher"],
                        version=version,
                        approved_date=item["year"],
                        status=item["status"],
                        registry_id=doc_id,
                        age_group=item["age_group"],
                    )
                    imported.append(result)
                    print(json.dumps(result, ensure_ascii=False))
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
            except Exception as exc:
                print(json.dumps({"id": doc_id, "version": version, "error": str(exc)[:240]}, ensure_ascii=False))
            await asyncio.sleep(DELAY_SECONDS)
        print(json.dumps({"imported_this_run": len(imported), "candidates": len(records)}, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
