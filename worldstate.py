import json
import copy
from typing import Dict, Any
from model import base_model
from mcp.server.fastmcp import FastMCP

mcp = FastMCP('world-state')

WORLD_STATE = {
    "objects": {
        "pendulum": {
            "angle": 0.42,
            "velocity": -0.13
        }
    },
    "laws": ["energy_conservation"],
    "t": 0
}

@mcp.resource("resource://world_state")
async def world_state_resource():
    return WORLD_STATE

@mcp.tool()
async def apply_action(action: Dict[str, Any]):
    dt = 0.01
    torque = action.get("torque", 0.0)

    p = WORLD_STATE["objects"]["pendulum"]
    p["velocity"] += torque * dt
    p["angle"] += p["velocity"] * dt

    WORLD_STATE["t"] += 1
    return WORLD_STATE

@mcp.tool()
async def explain_state(state: Dict[str, Any]):
    prompt = f"Explain this world state:\n{json.dumps(state)}"
    result = await base_model(prompt)
    return result["choices"][0]["message"]["content"]

@mcp.tool()
async def simulate_action(action: Dict[str, Any], steps: int = 10):
    dt = 0.01
    torque = action.get("torque", 0.0)

    sim_state = copy.deepcopy(WORLD_STATE)

    for _ in range(steps):
        p = sim_state["objects"]["pendulum"]
        p["velocity"] += torque * dt
        p["angle"] += p["velocity"] * dt
        sim_state["t"] += 1

    return sim_state
