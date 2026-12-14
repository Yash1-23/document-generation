"""Orchestrator 1: plans the work, dispatches agents over A2A in parallel, hands results to Orchestrator 2.

Graph: START -> plan -> dispatch -> write -> END


"""
import asyncio
import json
import re
import uuid
from pathlib import Path
from typing import Callable, TypedDict
import os
import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from docgen.config_loader import load_template, section_by_agent
from docgen.orchestrator.orchestrator_2 import run_orchestrator2,now_ist
from docgen.schemas import AgentOutput
# A2A agent URLs: localhost when run locally, Docker service names via env in compose
AGENT_REGISTRY = {
    "github":    os.getenv("GITHUB_A2A_URL",    "http://localhost:9001"),
    "atlassian": os.getenv("ATLASSIAN_A2A_URL", "http://localhost:9002"),
    "testrail":  os.getenv("TESTRAIL_A2A_URL",  "http://localhost:9003"),
    "documents": os.getenv("DOCUMENTS_A2A_URL", "http://localhost:9005"),
    "jira":      os.getenv("JIRA_A2A_URL",      "http://localhost:9004"),
}
AGENT_TIMEOUT = 900  # seconds, per agent
# Sections built deterministically by Orchestrator 2; never sent to agents
CODE_BUILT_SECTIONS = {"references"}

OnEvent = Callable[[str, str, dict | None], None]


def _noop(*_): pass


class O1State(TypedDict):
    request: str
    sections: list[str]
    sources: dict[str, list[str]]
    agents: list[str] | None   # None = agents that have sources (or all, if no sources given)
    plan: dict[str, list[str]]
    outputs: list[dict]
    document: str


def _on_event(config: RunnableConfig) -> OnEvent:
    return (config.get("configurable") or {}).get("on_event") or _noop


async def call_agent(client: httpx.AsyncClient, name: str, base_url: str,
                     request: str, sections: list[str], sources: list[str]) -> dict:
    """Discover the agent via its card, send the task, return an AgentOutput dict."""
    try:
        card = (await client.get(f"{base_url}/.well-known/agent-card.json")).json()
        rpc_url = card["supportedInterfaces"][0]["url"]

        task = json.dumps({"request": request, "sections": sections, "sources": sources})
        body = {"jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": "SendMessage",
                "params": {"message": {"messageId": str(uuid.uuid4()), "role": "ROLE_USER",
                                       "parts": [{"text": task}]}}}
        resp = (await client.post(rpc_url, json=body, headers={"A2A-Version": "1.0"})).json()
        if "error" in resp:
            raise RuntimeError(f"A2A error {resp['error'].get('code')}: {resp['error'].get('message')}")

        text = resp["result"]["message"]["parts"][0]["text"]
        return AgentOutput.model_validate_json(text).model_dump()
    except Exception as e:
        return AgentOutput(agent=name, model="unknown", error=f"{type(e).__name__}: {e}").model_dump()


def build_orchestrator1():
    def plan(state: O1State) -> dict:
        by_agent = section_by_agent(load_template())
        all_secs = {s["id"]: s["name"] for secs in by_agent.values() for s in secs}
        ordered = [all_secs[i] for i in sorted(all_secs)]

        if state["agents"]:
            allowed = set(state["agents"])
        elif state["sources"]:
            allowed = set(state["sources"])          # run only agents we have inputs for
        else:
            allowed = set(AGENT_REGISTRY)

        plan = {}
        for agent, secs in by_agent.items():
            if agent not in AGENT_REGISTRY or agent not in allowed:
                continue
            names = [s["name"] for s in secs if s["name"].strip().lower() not in CODE_BUILT_SECTIONS]
            if names:
                plan[agent] = names

        print(f"[orchestrator-1] template agents: {sorted(by_agent)}")
        print(f"[orchestrator-1] plan: {plan}")
        if not plan:
            print("[orchestrator-1] WARNING: no agent has sections - check the template's agent names")
        return {"plan": plan, "sections": ordered}

    async def dispatch(state: O1State, config: RunnableConfig) -> dict:
        on_event = _on_event(config)

        async def run_one(client, agent, secs):
            on_event(agent, "running", None)
            out = await call_agent(client, agent, AGENT_REGISTRY[agent], state["request"], secs,
                                   state["sources"].get(agent, []))
            on_event(agent, "error" if out["error"] else "done", out)
            status = f"ERROR {out['error']}" if out["error"] else f"{len(out['findings'])} findings"
            print(f"[orchestrator-1] {agent}: {status}")
            return out

        async with httpx.AsyncClient(timeout=AGENT_TIMEOUT) as client:
            outputs = await asyncio.gather(*[run_one(client, a, secs)
                                             for a, secs in state["plan"].items()])
        return {"outputs": list(outputs)}

    async def write(state: O1State, config: RunnableConfig) -> dict:
        on_event = _on_event(config)
        on_event("writer", "running", None)
        doc = await run_orchestrator2(state["request"], state["sections"], state["outputs"])
        on_event("writer", "done", None)
        return {"document": doc}

    g = StateGraph(O1State)
    g.add_node("plan", plan)
    g.add_node("dispatch", dispatch)
    g.add_node("write", write)
    g.add_edge(START, "plan")
    g.add_edge("plan", "dispatch")
    g.add_edge("dispatch", "write")
    g.add_edge("write", END)
    return g.compile()


async def generate_document(request: str,
                            sources: dict[str, list[str]] | None = None,
                            agents: list[str] | None = None,
                            on_event: OnEvent | None = None) -> dict:
    """sources:  per-agent inputs, e.g. {"github": ["https://github.com/owner/repo"]}
    agents:   restrict the run, e.g. ["github"]; None runs the agents that have sources
    on_event: optional progress callback (agent, state, output) for UIs like Streamlit"""
    graph = build_orchestrator1()
    return await graph.ainvoke(
        {"request": request, "sections": [], "sources": sources or {},
         "agents": agents, "plan": {}, "outputs": [], "document": ""},
        config={"configurable": {"on_event": on_event or _noop}},
    )


if __name__ == "__main__":
    async def main():
        request = "Technical documentation for ClaimFlow"
        result = await generate_document(
            request,
            sources={
                "github":    ["https://github.com/Yash1-23/ClaimFlow"],
                "testrail":  ["ClaimFlow"],
                "atlassian": ["ClaimFlow"], # your Confluence space key / page links
                "jira":      ["KAN"],
                "documents": [],                     # [] = all files in data/uploads
            },
            agents=["github", "atlassian", "testrail", "documents"],   # all 4 in parallel
        )
        name = re.sub(r"[^A-Za-z0-9]+", "_",
                      request.removeprefix("Technical documentation for")).strip("_")
        out = Path(f"output/{name}.md")
        out.parent.mkdir(exist_ok=True)
        out.write_text(result["document"], encoding="utf-8")
        print(f"[orchestrator-1] document saved to {out}")

    asyncio.run(main())