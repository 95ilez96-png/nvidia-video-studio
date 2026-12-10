"""Автоматическое обнаружение и импорт клинических рекомендаций.

Источник метаданных: независимый справочный каталог minzdrav.clinirec.ru.
Юридически значимый источник документов: официальный cr.minzdrav.gov.ru.
Перед клиническим применением проверяйте актуальность версии в официальном
рубрикаторе Минздрава России.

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
from urllib.parse import urlparse, urljoin

import httpx
from supabase_knowledge import import_pdf_document

CATALOG = "https://minzdrav.clinirec.ru"
SITEMAPS = (
    f"{CATALOG}/wp-sitemap-posts-kr-1.xml",
    f"{CATALOG}/wp-sitemap-posts-post-1.xml",
    f"{CATALOG}/wp-sitemap-posts-page-1.xml",
    f"{CATALOG}/sitemap_index.xml",
    f"{CATALOG}/wp-sitemap.xml",
    f"{CATALOG}/sitemap.xml",
)
API_URL = "https://apicr.minzdrav.gov.ru/API.ashx"
MAX_DOCUMENTS_PER_RUN = 20
DELAY_SECONDS = 0.7
USER_AGENT = "Mozilla/5.0 (compatible; MedicalKnowledgeImporter/1.2)"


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


class LinkExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


def page_text(html: str) -> str:
    parser = TextExtractor()
    parser.feed(html)
    return re.sub(r"\s+", " ", " ".join(parser.parts))


def is_catalog_card(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.netloc == urlparse(CATALOG).netloc and (
        "/kr/" in parsed.path or "/klinichesk" in parsed.path.lower()
    )


async def discover_urls(client: httpx.AsyncClient) -> list[str]:
    errors = []

    # 1. Sitemap locations, including those advertised by robots.txt.
    sitemap_candidates = list(SITEMAPS)
    try:
        robots = await client.get(f"{CATALOG}/robots.txt")
        if robots.status_code == 200:
            for line in robots.text.splitlines():
                if line.lower().startswith("sitemap:"):
                    sitemap_candidates.append(line.split(":", 1)[1].strip())
    except Exception as exc:
        errors.append(f"robots.txt: {type(exc).__name__}")

    for sitemap in dict.fromkeys(sitemap_candidates):
        try:
            response = await client.get(sitemap)
            response.raise_for_status()
            root = ET.fromstring(response.content)
            locs = [
                n.text.strip() for n in root.iter()
                if n.tag.endswith("loc") and n.text
            ]
            urls = [u for u in locs if is_catalog_card(u)]
            if urls:
                return sorted(set(urls))

            # Sitemap index: inspect child maps and collect card URLs.
            for child in locs:
                if urlparse(child).netloc != urlparse(CATALOG).netloc:
                    continue
                try:
                    sub = await client.get(child)
                    sub.raise_for_status()
                    subroot = ET.fromstring(sub.content)
                    urls.extend(
                        n.text.strip() for n in subroot.iter()
                        if n.tag.endswith("loc") and n.text and is_catalog_card(n.text.strip())
                    )
                except Exception as exc:
                    errors.append(f"child sitemap {urlparse(child).path}: {type(exc).__name__}")
            if urls:
                return sorted(set(urls))
        except Exception as exc:
            errors.append(f"{urlparse(sitemap).path}: {type(exc).__name__}")

    # 2. WordPress REST API: detect the public post type instead of assuming
    # a fixed sitemap slug. Fetch every page of that type.
    try:
        types_response = await client.get(f"{CATALOG}/wp-json/wp/v2/types")
        types_response.raise_for_status()
        types_data = types_response.json()
        rest_bases = []
        for key, info in types_data.items():
            rest_base = info.get("rest_base")
            if rest_base and (
                "kr" in key.lower() or "kr" in rest_base.lower()
                or "recommend" in key.lower() or "recommend" in rest_base.lower()
            ):
                rest_bases.append(rest_base)
        for rest_base in dict.fromkeys(rest_bases):
            api_urls = []
            for page in range(1, 51):
                response = await client.get(
                    f"{CATALOG}/wp-json/wp/v2/{rest_base}",
                    params={"per_page": 100, "page": page, "_fields": "link"},
                )
                if response.status_code == 400 and page > 1:
                    break
                response.raise_for_status()
                items = response.json()
                if not isinstance(items, list) or not items:
                    break
                api_urls.extend(
                    item["link"] for item in items
                    if isinstance(item, dict) and item.get("link") and is_catalog_card(item["link"])
                )
                if len(items) < 100:
                    break
            if api_urls:
                return sorted(set(api_urls))
    except Exception as exc:
        errors.append(f"WordPress REST API: {type(exc).__name__}")

    # 3. Crawl links from the catalogue homepage as a last non-invasive fallback.
    try:
        home = await client.get(CATALOG)
        home.raise_for_status()
        parser = LinkExtractor()
        parser.feed(home.text)
        urls = {
            urljoin(CATALOG, href) for href in parser.links
            if is_catalog_card(urljoin(CATALOG, href))
        }
        if urls:
            return sorted(urls)
    except Exception as exc:
        errors.append(f"homepage: {type(exc).__name__}")

    detail = "; ".join(errors[-8:]) or "источники не вернули ссылок"
    raise RuntimeError(
        "Не удалось обнаружить карточки клинических рекомендаций. "
        f"Проверены sitemap, WordPress REST API и главная страница. Диагностика: {detail}"
    )


def parse_card(url: str, text: str) -> dict | None:
    title_match = re.search(r"^(.{3,180}?)\s*[—-]\s*клиническая рекомендация", text, re.I)
    title = title_match.group(1).strip(" «»\"") if title_match else ""
    if not title:
        title = text[:180].strip()
    id_match = re.search(r"идентификатор в рубрикаторе\s*[—:–-]\s*(\d{1,5})", text, re.I)
    version_match = re.search(r"версия\s*(\d{1,3})\b", text, re.I)
    year_match = re.search(r"год пересмотра\s*[—:–-]\s*((?:19|20)\d{2})", text, re.I)
    age_match = re.search(r"распространяется на\s+(.{2,100}?)(?:;|,|\. |разработан|год пересмотра)", text, re.I)
    if not age_match:
        age_match = re.search(r"(взрослые(?: и дети)?|дети)\b", text, re.I)
    if not all((title, id_match, version_match, year_match, age_match)):
        return None
    age = age_match.group(1).lower()
    has_adults, has_children = "взросл" in age, "дет" in age
    if has_adults and has_children:
        age_group = "Взрослые и дети"
    elif has_children:
        age_group = "Дети"
    elif has_adults:
        age_group = "Взрослые"
    else:
        return None
    publisher_match = re.search(r"разработан профессиональным сообществом\s*[:—-]?\s*(.{5,500}?)(?:;|,\s*год пересмотра)", text, re.I)
    publisher = publisher_match.group(1).strip(" .—-") if publisher_match else "Не указан в карточке"
    return {
        "id": id_match.group(1),
        "version": version_match.group(1),
        "title": title,
        "status": "Действует (по независимому каталогу; проверить в официальном реестре)",
        "year": year_match.group(1),
        "age_group": age_group,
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

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml,application/json;q=0.9,*/*;q=0.8",
    }
    async with httpx.AsyncClient(timeout=45, follow_redirects=True, headers=headers) as client:
        urls = await discover_urls(client)
        print(json.dumps({"catalogue_card_urls": len(urls)}, ensure_ascii=False))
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
        for item in records:
            if len(imported) >= args.limit:
                break
            doc_id, version = item["id"], item["version"]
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
                        source_url=item["source_url"],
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
