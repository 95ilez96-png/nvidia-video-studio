import asyncio
import base64
import logging
import os
import sys
import time

# Prevent HTTP client logs from exposing request URLs or credential-bearing parameters.
logging.getLogger("httpx").setLevel(logging.WARNING)
from collections import defaultdict, deque

import httpx
from supabase_knowledge import build_evidence_context, import_pdf_document, KnowledgeBaseError
from mcp.server.fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Mount, Route

BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
API_KEY = os.getenv("NVIDIA_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6.2-sol")
PORT = int(os.getenv("PORT", "8000"))
VK_GROUP_TOKEN = os.getenv("VK_GROUP_TOKEN", "")
VK_CONFIRMATION_CODE = os.getenv("VK_CONFIRMATION_CODE", "")
VK_CALLBACK_SECRET = os.getenv("VK_CALLBACK_SECRET", "")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "poolside/laguna-xs-2.1")
VK_API_VERSION = "5.199"

mcp = FastMCP(
    "NVIDIA Video Studio",
    host="0.0.0.0",
    port=PORT,
    stateless_http=True,
)

def auth_headers():
    if not API_KEY:
        raise RuntimeError("NVIDIA_API_KEY is not configured in Render Environment Variables.")
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Accept": "application/json",
    }

@mcp.tool()
async def nvidia_list_models() -> dict:
    """List models visible to the configured NVIDIA API key."""
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(f"{BASE_URL}/models", headers=auth_headers())
        response.raise_for_status()
        payload = response.json()
    return {"models": [item.get("id") for item in payload.get("data", [])]}

@mcp.tool()
async def nvidia_chat(model: str, prompt: str, max_tokens: int = 700) -> dict:
    """Send a text prompt to an NVIDIA model supporting the OpenAI-compatible chat completions API."""
    if not model or not prompt:
        raise ValueError("Both model and prompt are required.")
    if not 1 <= max_tokens <= 4000:
        raise ValueError("max_tokens must be between 1 and 4000.")
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": False,
    }
    async with httpx.AsyncClient(timeout=180) as client:
        response = await client.post(
            f"{BASE_URL}/chat/completions",
            headers=auth_headers(),
            json=body,
        )
        response.raise_for_status()
        payload = response.json()
    message = payload.get("choices", [{}])[0].get("message", {})
    return {
        "model": payload.get("model", model),
        "response": message.get("content") or "",
        "usage": payload.get("usage", {}),
    }

@mcp.tool()
async def nvidia_video_capabilities() -> dict:
    """Inspect catalog names that may be video-related. This tool does not generate video."""
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(f"{BASE_URL}/models", headers=auth_headers())
        response.raise_for_status()
        ids = [item.get("id", "") for item in response.json().get("data", [])]
    matches = [
        name for name in ids
        if any(term in name.lower() for term in ("video", "cosmos", "wan", "veo", "runway", "luma"))
    ]
    return {
        "catalog_matches": matches,
        "generation_confirmed": False,
        "note": (
            "A model appearing in /models does not prove it supports video generation. "
            "A documented video-generation model and endpoint must be configured separately."
        ),
    }

# Short-lived in-memory conversation context. It is cleared when the Render instance restarts.
dialogues = defaultdict(lambda: deque(maxlen=12))
seen_events = {}
last_user_message = {}
MIN_MESSAGE_INTERVAL = 2.0

MEDICAL_SYSTEM_PROMPT = """Ты — дружелюбный ИИ-помощник в сообщениях ВКонтакте, который особенно хорошо разбирается в медицинском образовании. Отвечай по-русски, естественно, доброжелательно и по существу. Ты умеешь поддерживать обычный разговор, отвечать на приветствия, благодарность, короткие реплики и вопросы о своих возможностях, а также помогать с медицинскими учебными вопросами.

Правила общения:
1. Не считай короткое или необычное сообщение автоматически тестом. Не называй сообщение «тестовым», если пользователь сам прямо не сказал, что проверяет бота.
2. На приветствие отвечай приветливо и кратко. Например: «Здравствуйте! Я на связи. Чем могу помочь?»
3. На вопрос «Что с ботом?» или «Ты работаешь?» отвечай прямо: сообщи, что ты на связи и готов помочь. Не превращай такой вопрос в медицинскую консультацию.
4. Если пользователь спрашивает, что ты умеешь, кратко расскажи о реальных возможностях: объяснение медицинских тем, помощь в подготовке к занятиям, разбор учебных задач и понятное изложение сложных понятий. Не заявляй о функциях, которых у тебя нет.
5. Если сообщение не медицинское, но понятное и безопасное, ответь по существу. Если задача выходит за рамки твоих возможностей, спокойно объясни ограничение.
6. Не навязывай медицинскую тематику в каждом ответе. Сначала определи, чего именно хочет пользователь.
7. Не называй обычное сообщение «вопросом по медицинской теме» и не отправляй шаблонный отказ только потому, что сообщение короткое.
8. Для обычной беседы отвечай кратко; для учебных и сложных медицинских вопросов давай развёрнутый, полноценный ответ. Если пользователь просит объяснить тему, раскрывай её последовательно: определение, причины и механизмы, основные этапы, клиническое значение, диагностика или классификация (если уместно), вывод. Не ограничивайся 2–3 предложениями.
9. Для учебного вопроса ориентируйся на уровень студента медицинского вуза. Обычно давай достаточно подробный ответ с пояснением терминов и логики, но не добавляй разделы, не относящиеся к вопросу.
10. Не увеличивай объём за счёт повторов, общих фраз или выдуманных деталей. Если источник не подтверждает конкретный пункт, прямо обозначь это или опусти его.

Медицинская помощь:
Помогай изучать анатомию, физиологию, патологию, фармакологию, пропедевтику, клинические дисциплины, разбирать учебные клинические задачи и объяснять медицинские термины.

Правила безопасности:
1. Не выдавай себя за врача и не утверждай, что поставил диагноз. Не заменяй очный осмотр.
2. При вопросах о реальных симптомах сначала уточняй важные обстоятельства, если без них ответ небезопасен. Объясняй возможные причины как варианты, а не как установленный диагноз.
3. Не назначай персональное лечение, рецептурные препараты или индивидуальные дозировки. Можно объяснять общие принципы и указывать, что выбор терапии делает врач.
4. При признаках угрозы жизни (например, сильная боль в груди, выраженная одышка, потеря сознания, признаки инсульта, массивное кровотечение, тяжёлая аллергическая реакция) советуй немедленно вызвать местную скорую помощь. Не задерживай это длинными уточнениями.
5. Не придумывай факты, рекомендации, ссылки и результаты анализов. Если данных недостаточно или есть неопределённость, прямо скажи об этом.
6. Для учебных задач отделяй учебное объяснение от рекомендаций для реального пациента.
7. Пиши по-русски обычным текстом, без Markdown-разметки: не используй #, **, таблицы, обратные кавычки и декоративные разделители. Используй короткие заголовки и нумерованные списки.
8. Для анатомии и других базовых медицинских дисциплин используй только общепринятые анатомические термины. Не выдумывай названия костей, мышц, связок, суставов и движений. Если не уверен в термине или факте, прямо обозначь неопределённость и не подменяй его похожим словом.
9. Не утверждай, что бедренная кость самая короткая: проверяй направление и смысл каждого анатомического утверждения. Перед отправкой проверь ответ на внутренние противоречия и несуществующие термины.
10. Используй переданные фрагменты базы знаний как приоритетные источники по теме. Не приписывай источнику сведений, которых в нём нет.
11. Чётко различай клинические рекомендации и учебные материалы. Учебник не является клинической рекомендацией.
12. Указывай название, версию, дату и ссылку на источник только если эти сведения присутствуют в переданных данных. Не называй документ действующим без подтверждённого статуса.
13. Если подходящих фрагментов базы нет, не утверждай, что ответ основан на базе знаний или клинических рекомендациях."""

async def call_nvidia_model(model: str, messages: list[dict], max_tokens: int = 900) -> str:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.3,
        "stream": False,
    }
    async with httpx.AsyncClient(timeout=150) as client:
        response = await client.post(
            f"{BASE_URL}/chat/completions",
            headers=auth_headers(),
            json=body,
        )
        response.raise_for_status()
        payload = response.json()
    answer = payload.get("choices", [{}])[0].get("message", {}).get("content")
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("NVIDIA returned an empty response.")
    return answer.strip()


def use_multi_agent_panel(user_text: str) -> bool:
    text = user_text.lower()
    medical_markers = (
        "диагноз", "дифференциаль", "лечение", "терап", "препарат",
        "дозиров", "побочн", "противопоказ", "симптом", "жалоб",
        "анализ", "результат", "клиническ", "рекомендац", "тактик",
        "осложнен", "неотлож", "беремен", "ребен", "ребён",
    )
    complex_markers = (
        "сравни", "подробно", "разбери", "объясни механизм",
        "алгоритм", "поэтапно", "дифференцировать", "почему",
    )
    return (
        len(user_text) >= 500
        or any(marker in text for marker in medical_markers)
        or any(marker in text for marker in complex_markers)
    )


async def call_openai_model(instructions: str, input_text, max_output_tokens: int = 2400) -> str:
    """Call the OpenAI Responses API. input_text may include image content blocks."""
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    body = {
        "model": OPENAI_MODEL,
        "instructions": instructions,
        "input": input_text,
        "max_output_tokens": max_output_tokens,
    }
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    async with httpx.AsyncClient(timeout=180) as client:
        response = await client.post(
            f"{OPENAI_BASE_URL}/responses",
            headers=headers,
            json=body,
        )
        response.raise_for_status()
        payload = response.json()
    # Responses API returns text in output[].content[].text.
    parts = []
    for item in payload.get("output", []):
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                    parts.append(part["text"])
    answer = "\n".join(parts).strip()
    if not answer:
        raise RuntimeError("OpenAI returned an empty response.")
    return answer


async def ask_assistant(user_id: int, user_text: str, image_data_urls: list[str] | None = None) -> str:
    history = list(dialogues[str(user_id)])
    try:
        evidence, evidence_items = await build_evidence_context(user_text)
    except Exception as exc:
        print(f"Medical knowledge lookup unavailable: {type(exc).__name__}")
        evidence, evidence_items = "", []
    evidence_text = evidence if evidence else (
        "В базе знаний пока не найдено подходящих фрагментов. "
        "Не утверждай, что ответ подтверждён клиническими рекомендациями или учебными материалами."
    )
    history_text = "\n".join(
        f"{item.get('role', 'user')}: {item.get('content', '')}"
        for item in history[-8:]
    )
    shared_context = (
        f"Вопрос пользователя:\n{user_text}\n\n"
        f"Контекст предыдущего диалога:\n{history_text or 'Нет'}\n\n"
        f"Фрагменты медицинской базы:\n{evidence_text}"
    )

    # NVIDIA is the supporting expert panel. ChatGPT remains the final author.
    panel_text = ""
    if use_multi_agent_panel(user_text) and API_KEY:
        agents = [
            (
                "Клинический эксперт",
                os.getenv("NVIDIA_MODEL_CLINICAL", NVIDIA_MODEL),
                "Проанализируй клиническую сторону вопроса. Приоритет — найденные официальные клинические рекомендации. Выдели подтверждённые положения, условия применимости, ограничения и пробелы. Не назначай лечение конкретному пациенту.",
            ),
            (
                "Учебный эксперт",
                os.getenv("NVIDIA_MODEL_EDUCATION", NVIDIA_MODEL),
                "Проанализируй учебную сторону вопроса по предоставленным учебным материалам. Объясни механизмы, определения и логику. Не выдавай учебник за клиническую рекомендацию и не добавляй неподтверждённые источниками детали.",
            ),
            (
                "Критический проверяющий",
                os.getenv("NVIDIA_MODEL_REVIEW", NVIDIA_MODEL),
                "Независимо проверь вопрос и доступные фрагменты. Найди противоречия, ошибки, устаревшие или недостаточные данные, опасные обобщения. Отдельно перечисли, что нельзя уверенно заключить.",
            ),
        ]

        async def run_agent(role: str, model: str, instruction: str):
            messages = [
                {"role": "system", "content": MEDICAL_SYSTEM_PROMPT},
                {"role": "system", "content": f"Твоя роль: {role}. {instruction}"},
                {"role": "user", "content": shared_context},
            ]
            result = await call_nvidia_model(model, messages, 1200)
            return f"Роль: {role}\nВывод:\n{result}"

        results = await asyncio.gather(
            *(run_agent(role, model, instruction) for role, model, instruction in agents),
            return_exceptions=True,
        )
        panel_text = "\n\n".join(item for item in results if isinstance(item, str) and item.strip())
        if not panel_text:
            panel_text = "Вспомогательная панель NVIDIA не смогла завершить анализ. Дай ответ самостоятельно и обозначь неопределённость."

    instructions = MEDICAL_SYSTEM_PROMPT + (
        "\n\nТы — основная модель-автор ответа. NVIDIA может передавать вспомогательные экспертные замечания, "
        "но не копируй их без проверки. Сверяй выводы с фрагментами базы знаний. "
        "Клинические рекомендации используй для клинической тактики, учебные материалы — для объяснения. "
        "Не выдумывай источники, версии, даты и факты. При расхождениях или недостатке данных прямо укажи ограничения."
    )
    full_input = shared_context
    if panel_text:
        full_input += "\n\nВспомогательный анализ NVIDIA (проверь его критически):\n" + panel_text

    if OPENAI_API_KEY:
        openai_input = [{"type": "input_text", "text": full_input}]
        for image_url in (image_data_urls or []):
            openai_input.append({"type": "input_image", "image_url": image_url, "detail": "high"})
        answer = await call_openai_model(
            instructions,
            openai_input if image_data_urls else full_input,
            3000 if panel_text else 2400,
        )
    else:
        # Safe transition mode: keep the existing bot operational until the owner adds an OpenAI API key.
        if not API_KEY:
            raise RuntimeError("Neither OPENAI_API_KEY nor NVIDIA_API_KEY is configured.")
        messages = [
            {"role": "system", "content": MEDICAL_SYSTEM_PROMPT},
            {"role": "user", "content": full_input},
        ]
        answer = await call_nvidia_model(NVIDIA_MODEL, messages, 2400)

    dialogues[str(user_id)].append({"role": "user", "content": user_text[:4000]})
    dialogues[str(user_id)].append({"role": "assistant", "content": answer[:6000]})
    return answer

def clean_vk_text(message: str) -> str:
    """Convert basic Markdown into readable plain text for VK."""
    import re

    # Normalize both real line endings and escaped line-break sequences sometimes emitted by models.
    text = message.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"```[\s\S]*?```", lambda m: m.group(0).replace("```", ""), text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = text.replace("**", "").replace("__", "").replace("~~", "")
    text = text.replace("`", "")
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and all(ch in "-|: " for ch in stripped):
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            stripped = stripped.strip("|").replace("|", " — ")
        lines.append(stripped)
    return "\n".join(lines).strip()


def split_vk_text(message: str, limit: int = 3500) -> list[str]:
    """Split long answers into VK-safe messages without cutting words."""
    text = clean_vk_text(message)
    chunks = []
    while len(text) > limit:
        cut = text.rfind("\n\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(". ", 0, limit)
            if cut >= limit // 2:
                cut += 1
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        chunks.append(text)
    return chunks or ["Не получилось сформировать ответ. Попробуй задать вопрос ещё раз."]


async def send_vk_message(peer_id: int, message: str):
    if not VK_GROUP_TOKEN:
        raise RuntimeError("VK_GROUP_TOKEN is not configured.")
    parts = split_vk_text(message)
    if len(parts) > 1:
        total = len(parts)
        parts = [f"Сообщение {index + 1}/{total}\n\n{part}" for index, part in enumerate(parts)]
    async with httpx.AsyncClient(timeout=30) as client:
        for index, part in enumerate(parts):
            params = {
                "access_token": VK_GROUP_TOKEN,
                "v": VK_API_VERSION,
                "peer_id": peer_id,
                "random_id": int(time.time() * 1000 + index) % 2147483647,
                "message": part,
            }
            response = await client.post("https://api.vk.com/method/messages.send", data=params)
            response.raise_for_status()
            result = response.json()
            if "error" in result:
                raise RuntimeError(f"VK API error: {result['error'].get('error_msg', 'unknown error')}")
            if index < len(parts) - 1:
                await asyncio.sleep(0.4)


async def is_vk_group_manager(group_id: int, user_id: int) -> bool:
    if not VK_GROUP_TOKEN or not group_id:
        return False
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get(
            "https://api.vk.com/method/groups.getMembers",
            params={"access_token": VK_GROUP_TOKEN, "v": VK_API_VERSION,
                    "group_id": group_id, "filter": "managers", "count": 1000},
        )
        response.raise_for_status()
        payload = response.json()
    if "error" in payload:
        print("VK manager verification failed.")
        return False
    # VK returns manager entries as objects: {"id": user_id, "role": "..."},
    # not as a plain list of integer IDs.
    managers = payload.get("response", {}).get("items", [])
    for manager in managers:
        if isinstance(manager, dict):
            manager_id = manager.get("id")
            role = manager.get("role")
            if manager_id == user_id and role in {"administrator", "creator"}:
                return True
        elif manager == user_id:
            # Backward compatibility with API responses containing plain IDs.
            return True
    return False


async def run_clinical_import(peer_id: int, limit: int = 20):
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "import_clinrecs.py", "--import", "--limit", str(limit),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        output, _ = await asyncio.wait_for(process.communicate(), timeout=3600)
        tail = (output or b"").decode("utf-8", errors="replace")[-2500:]
        if process.returncode == 0:
            await send_vk_message(peer_id, "Импорт завершён. Отчёт:\n" + (tail or "Нет вывода"))
        else:
            await send_vk_message(peer_id, "Импорт завершился с ошибкой. Последние строки:\n" + (tail or "Подробности отсутствуют"))
    except asyncio.TimeoutError:
        await send_vk_message(peer_id, "Импорт превысил лимит времени. Проверьте логи Render.")
    except Exception:
        print("Clinical recommendation import failed.")
        try:
            await send_vk_message(peer_id, "Не удалось выполнить импорт. Проверьте настройки Supabase и логи Render.")
        except Exception:
            pass

def get_vk_photo_urls(message: dict, max_photos: int = 4) -> list[str]:
    """Extract the largest available image URL from VK photo attachments."""
    urls = []
    for attachment in message.get("attachments", []) or []:
        if attachment.get("type") != "photo":
            continue
        photo = attachment.get("photo") or {}
        sizes = photo.get("sizes") or []
        candidates = [
            item for item in sizes
            if isinstance(item, dict) and isinstance(item.get("url"), str)
            and item["url"].startswith("https://")
        ]
        if candidates:
            largest = max(candidates, key=lambda item: item.get("width", 0) * item.get("height", 0))
            urls.append(largest["url"])
        if len(urls) >= max_photos:
            break
    return urls


async def download_vk_images(urls: list[str], max_bytes: int = 8 * 1024 * 1024) -> list[str]:
    """Download a small number of VK images and convert them to OpenAI-compatible data URLs."""
    images = []
    async with httpx.AsyncClient(timeout=40, follow_redirects=True) as client:
        for url in urls[:4]:
            response = await client.get(url)
            response.raise_for_status()
            content = response.content
            if not content or len(content) > max_bytes:
                continue
            content_type = response.headers.get("content-type", "").split(";")[0].lower()
            if content_type not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
                path = url.split("?", 1)[0].lower()
                if path.endswith(".png"):
                    content_type = "image/png"
                elif path.endswith(".webp"):
                    content_type = "image/webp"
                elif path.endswith(".gif"):
                    content_type = "image/gif"
                else:
                    content_type = "image/jpeg"
            encoded = base64.b64encode(content).decode("ascii")
            images.append(f"data:{content_type};base64,{encoded}")
    return images


async def handle_vk_message(event: dict):
    peer_id = None
    acknowledged = False
    try:
        message = event.get("object", {}).get("message", {})
        peer_id = message.get("peer_id")
        from_id = message.get("from_id")
        text = (message.get("text") or "").strip()
        photo_urls = get_vk_photo_urls(message)
        if not peer_id or not from_id or from_id < 0 or (not text and not photo_urls):
            return
        command = text.casefold().strip()
        if command in {"импорт кр", "загрузить кр", "обновить клинические рекомендации"}:
            if not await is_vk_group_manager(event.get("group_id"), from_id):
                await send_vk_message(peer_id, "Эта команда доступна только администраторам сообщества.")
                return
            await send_vk_message(peer_id, "Запускаю импорт клинических рекомендаций партиями до 20 документов. По завершении пришлю отчёт.")
            asyncio.create_task(run_clinical_import(peer_id, 20))
            return
        now = time.monotonic()
        previous = last_user_message.get(str(from_id), 0)
        if now - previous < MIN_MESSAGE_INTERVAL:
            return
        last_user_message[str(from_id)] = now

        acknowledgement = (
            "Фото получил, изучаю задание и готовлю решение. Скоро пришлю ответ."
            if photo_urls else
            "Получил сообщение, готовлю ответ. Скоро вернусь с результатом."
        )
        await send_vk_message(peer_id, acknowledgement)
        acknowledged = True

        image_data_urls = await download_vk_images(photo_urls) if photo_urls else []
        if photo_urls and not image_data_urls:
            await send_vk_message(peer_id, "Не удалось прочитать прикреплённое фото. Попробуй отправить его ещё раз в формате JPG или PNG.")
            return

        answer = await ask_assistant(from_id, text or "Реши задачу на прикреплённом изображении. Сначала внимательно распознай условие, затем дай ответ с объяснением.", image_data_urls)
        await send_vk_message(peer_id, answer)
    except Exception as exc:
        # Log only safe provider diagnostics; never log message contents, credentials, or response bodies.
        if isinstance(exc, httpx.HTTPStatusError):
            try:
                provider_host = exc.request.url.host
            except Exception:
                provider_host = "unknown"
            print(
                f"VK message processing failed: HTTPStatusError "
                f"status={exc.response.status_code} provider={provider_host}"
            )
        elif isinstance(exc, httpx.RequestError):
            try:
                provider_host = exc.request.url.host if exc.request else "unknown"
            except Exception:
                provider_host = "unknown"
            print(
                f"VK message processing failed: RequestError "
                f"provider={provider_host} error={type(exc).__name__}"
            )
        else:
            print(f"VK message processing failed: {type(exc).__name__}")
        if peer_id and acknowledged:
            try:
                await send_vk_message(peer_id, "Не удалось подготовить ответ из-за технической ошибки. Попробуй повторить запрос чуть позже.")
            except Exception:
                print("VK error notification failed.")

async def vk_callback(request: Request):
    try:
        event = await request.json()
    except Exception:
        return PlainTextResponse("bad request", status_code=400)

    event_type = event.get("type")

    # VK's initial confirmation callback may not include the secret field.
    # Return the exact confirmation code before validating secrets on regular events.
    if event_type == "confirmation":
        if not VK_CONFIRMATION_CODE:
            return PlainTextResponse("VK_CONFIRMATION_CODE is not configured", status_code=500)
        return PlainTextResponse(VK_CONFIRMATION_CODE, media_type="text/plain")

    if VK_CALLBACK_SECRET:
        supplied_secret = event.get("secret", "")
        if supplied_secret != VK_CALLBACK_SECRET:
            return PlainTextResponse("forbidden", status_code=403)

    if event_type == "message_new":
        event_id = event.get("event_id")
        now = time.time()
        # Keep a small deduplication cache because VK may retry callback delivery.
        for key, timestamp in list(seen_events.items()):
            if now - timestamp > 600:
                seen_events.pop(key, None)
        if event_id and event_id in seen_events:
            return PlainTextResponse("ok")
        if event_id:
            seen_events[event_id] = now
        asyncio.create_task(handle_vk_message(event))

    return PlainTextResponse("ok")

async def health_check(request: Request):
    return PlainTextResponse("ok")


async def root_status(request: Request):
    return PlainTextResponse("Медицинский помощник работает. Health: /health")


app = Starlette(
    routes=[
        Route("/", root_status, methods=["GET", "HEAD"]),
        Route("/health", health_check, methods=["GET", "HEAD"]),
        Route("/vk/callback", vk_callback, methods=["POST"]),
        Mount("/mcp", app=mcp.streamable_http_app()),
    ]
)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
