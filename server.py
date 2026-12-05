import os
import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("NVIDIA Video Studio", stateless_http=True)

BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
API_KEY = os.getenv("NVIDIA_API_KEY", "")

def headers():
    if not API_KEY:
        raise RuntimeError("NVIDIA_API_KEY is not configured in the hosting service environment.")
    return {"Authorization": f"Bearer {API_KEY}", "Accept": "application/json"}

@mcp.tool()
async def nvidia_list_models() -> dict:
    """List models currently visible to the configured NVIDIA API key."""
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(f"{BASE_URL}/models", headers=headers())
        response.raise_for_status()
        data = response.json()
    return {"models": [item.get("id") for item in data.get("data", [])]}

@mcp.tool()
async def nvidia_chat(model: str, prompt: str, max_tokens: int = 700) -> dict:
    """Send a text prompt to an NVIDIA model that supports the OpenAI-compatible chat completions endpoint."""
    if not model or not prompt:
        raise ValueError("Both model and prompt are required.")
    if max_tokens < 1 or max_tokens > 4000:
        raise ValueError("max_tokens must be between 1 and 4000.")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": False
    }
    async with httpx.AsyncClient(timeout=180) as client:
        response = await client.post(f"{BASE_URL}/chat/completions", headers=headers(), json=payload)
        response.raise_for_status()
        data = response.json()
    return {
        "model": data.get("model", model),
        "response": data.get("choices", [{}])[0].get("message", {}).get("content", ""),
        "usage": data.get("usage", {})
    }

@mcp.tool()
async def nvidia_video_capabilities() -> dict:
    """Explain the video-related models visible in the current NVIDIA catalog; this does not generate video."""
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(f"{BASE_URL}/models", headers=headers())
        response.raise_for_status()
        ids = [item.get("id", "") for item in response.json().get("data", [])]
    relevant = [name for name in ids if any(term in name.lower() for term in ("video", "cosmos", "wan", "veo", "runway", "luma"))]
    return {
        "catalog_matches": relevant,
        "generation_confirmed": False,
        "note": "A model appearing in /models does not by itself prove it accepts video-generation requests. No video-generation endpoint has been configured or verified."
    }

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    mcp.run(transport="streamable-http", host="0.0.0.0", port=port)
