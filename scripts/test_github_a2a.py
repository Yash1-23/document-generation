"""Test the GitHub A2A agent on its own (port 9001), the same way Orchestrator 1 calls it.

Needs running: GitHub MCP server + GitHub A2A agent.
Run:  uv run python scripts/test_github_a2a.py
"""

import asyncio
import json
import uuid

import httpx

from docgen.schemas import AgentOutput

BASE_URL = "http://localhost:9001"
REPO_URL = "https://github.com/Yash1-23/Claimflow"
SECTIONS = ["Purpose", "Key features", "Tech stack", "References"]


async def main():
    async with httpx.AsyncClient(timeout=900) as client:
        # 1. Discover the agent via its card
        card = (await client.get(f"{BASE_URL}/.well-known/agent-card.json")).json()
        rpc_url = card["supportedInterfaces"][0]["url"]
        print(f"card: {card['name']} -> {rpc_url}")

        # 2. Send the task in the same format Orchestrator 1 uses
        task = json.dumps({"request": "Technical documentation",
                           "sections": SECTIONS, "sources": [REPO_URL]})
        body = {"jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": "SendMessage",
                "params": {"message": {"messageId": str(uuid.uuid4()), "role": "ROLE_USER",
                                       "parts": [{"text": task}]}}}
        resp = (await client.post(rpc_url, json=body, headers={"A2A-Version": "1.0"})).json()

    if "error" in resp:
        print("A2A error:", resp["error"])
        return

    # 3. Validate against the shared contract, exactly like Orchestrator 1
    text = resp["result"]["message"]["parts"][0]["text"]
    out = AgentOutput.model_validate_json(text)

    print(f"agent: {out.agent} | model: {out.model} | steps: {out.steps} | "
          f"findings: {len(out.findings)} | error: {out.error}")

    by_section: dict[str, int] = {}
    for f in out.findings:
        by_section[f.section] = by_section.get(f.section, 0) + 1
    print("per section:", by_section)

    print(json.dumps([f.model_dump() for f in out.findings[:3]], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())