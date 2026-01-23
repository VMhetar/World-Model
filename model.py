import os
import httpx
import asyncio
import json
from mcp.server.fastmcp import FastMCP

mcp = FastMCP('127.0.0.0')

url = "https://openrouter.ai/api/v1/chat/completions"

api_key = os.getenv("OPENROUTER_API_KEY")

@mcp.tool()
async def base_model(prompt:str):
    prompt = f"""
You are an agent who can do the following:
1. Explain the things.
2. Create hypothesis
3. Propose actions.
4. Reflect on errors.
You should NOT be the ground truth but only an explainer.
"""
    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {api_key}'
    }
    payload = {
        'model': 'gpt-3.5-turbo',
        'messages': [
            {'role': 'system', 'content': prompt},
        ],
    }
    async with httpx.AsyncClient() as client:
        response = await client.post(url, headers=headers, json=payload)
        result = response.json()
        return result