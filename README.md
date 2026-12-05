# NVIDIA Video Studio MCP

A small remote MCP server that exposes NVIDIA catalog and chat-completion tools to an MCP client.

## Tools
- `nvidia_list_models`: list models visible to the configured NVIDIA API key.
- `nvidia_chat`: call a model through NVIDIA's OpenAI-compatible chat-completions endpoint.
- `nvidia_video_capabilities`: inspect catalog names that may be video-related. This does **not** generate video.

## Deploy
Deploy this repository as a Python web service (for example, Render). Set the secret environment variable `NVIDIA_API_KEY` in the hosting dashboard. Never commit the key to GitHub.

The MCP endpoint is `/mcp` on the deployed service URL. Use HTTPS.

## Important
A model listed by `/v1/models` is not necessarily a video-generation model. Video generation requires a model and endpoint that explicitly support text-to-video or image-to-video.
