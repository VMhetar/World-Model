import os
import json
import time
import httpx
from dataclasses import dataclass
from typing import Dict, List
from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------
# MCP SETUP
# ---------------------------------------------------------------------

mcp = FastMCP("Belief-Centric-World-Model")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}"
}

SYSTEM_PROMPT = (
    "Extract atomic belief statements from the input text.\n"
    "Return ONLY a valid JSON array of short factual beliefs.\n"
    "Do not explain. Do not add commentary."
)

# ---------------------------------------------------------------------
# PERCEPTION LAYER (LLM — FROZEN)
# ---------------------------------------------------------------------

@mcp.tool()
async def extract_beliefs(text: str) -> List[str]:
    payload = {
        "model": "gpt-3.5-turbo",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text}
        ],
        "temperature": 0
    }

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            OPENROUTER_URL,
            headers=HEADERS,
            json=payload
        )

    content = response.json()["choices"][0]["message"]["content"]
    return json.loads(content)
