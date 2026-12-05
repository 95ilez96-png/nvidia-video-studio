import os
import httpx
from mcp.server.fastmcp import FastMCP

BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
API_KEY = os.getenv("NVIDIA_API_KEY", "")
PORT = int(os.getenv("PORT", "8000"))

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
    return {
        "model": payload.get("model", model),
        "response": payload.get("choices", [{}])[0].get("message", {}).get("content", ""),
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

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
