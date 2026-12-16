"""Documents Agent

LangGraph ReAct loop (call_model <-> tools) + a final extract node that turns the
agent's research notes into flat, section-tagged Findings with page-level locations.

Flow:
    START -> call_model -> (tools -> call_model)* -> extract -> END
                        +-> finalize (tool budget used up) -> extract
"""

import asyncio
import json
import os
from typing import Annotated, TypedDict
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel

from docgen.agents.github_agent import load_mcp_tools
from docgen.llm import get_chat, model_for
from docgen.schemas import AgentOutput, Finding

load_dotenv()
SECTION_RULES = (
    Path(__file__).resolve().parents[1] / "prompts" / "section_rules.txt"
).read_text(encoding="utf-8")

DOCUMENTS_MCP_URL = os.getenv("DOCUMENTS_MCP_URL", "http://127.0.0.1:8005/mcp")
MODEL = model_for("agent",agent="documents")
MAX_TOOL_CALLS = 5             # hard budget, enforced in code (not just in the prompt)
EXTRACT_MAX_TOKENS = 2500
DEFAULT_SECTIONS = ["Purpose", "Key Features", "Architecture", "Tech Stack",
                    "API Reference", "Use Cases and Test Cases"]

SECTION_GUIDE: dict[str, str] = {
    "Purpose": "What problem the system or paper addresses and its main goal.",
    "Key Features": "Concrete capabilities or contributions the documents state explicitly.",
    "Architecture": "Components, models, pipeline stages and how they connect.",
    "Tech Stack": "Named frameworks, libraries, models, datasets and infrastructure.",
    "API Reference": "Endpoints, functions or interfaces with their inputs and outputs.",
    "Use Cases and Test Cases": "Usage scenarios, experiments or evaluations with their results.",
}
GENERIC_GUIDE = ("Use only passages that directly support this section. "
                 "If nothing does, write NOT FOUND in documents.")


def _guide(section: str) -> str:
    lookup = {k.lower(): v for k, v in SECTION_GUIDE.items()}
    return lookup.get(section.strip().lower(), GENERIC_GUIDE)


def section_brief(sections: list[str]) -> str:
    return "\n".join(f"{i}. {s}\n   {_guide(s)}" for i, s in enumerate(sections, 1))


class DocumentFindings(BaseModel):
    findings: list[Finding]


SYSTEM_PROMPT = f"""You are the documents research agent in a document-generation system.
You collect evidence from uploaded files (PDF, DOCX) for the document sections listed in the task.
Another component writes the final document; you only gather facts.

## Tool order (follow strictly)
1. list_documents   - always first. If the task names files, use only those files.
                      If no documents exist, stop and write NOT FOUND in documents for every section.
2. search_documents - one or two focused queries per section (pass `file` when the task names files).
3. read_pages       - only if a search hit is cut off and you need the rest of that page.

## Rules
- At most {MAX_TOOL_CALLS} tool calls in total. Combine sections into one query where they overlap.
- Only state what the returned passages say. No outside knowledge, no guessing.
- Every fact must carry its file, location (e.g. "page 4") and url exactly as the tools returned them.
  The url always starts with file:///.
- If a tool returns an error, note it and continue.
- If a section has no evidence, write exactly: NOT FOUND in documents.

## Final answer format
When finished, stop calling tools and write research notes in exactly this format,
one block per section, in the order given in the task:

### <Section name>
- <fact in your own words> (file: <file>; location: <location>; url: <url>)

Do not add sections that were not requested. No introduction or conclusion."""

FINALIZE_PROMPT = ("Tool budget used up. Do not call any more tools. Write the research notes now, "
                   "in the required format, using only the tool results above.")

EXTRACT_PROMPT = """Convert the research notes into a flat list of findings: one finding per fact per section.

Allowed section names (copy exactly, same spelling and case):
{sections}

For each finding:
- section: one of the allowed names above.
- fact: one or two sentences, using only what the notes say.
- source: the file name (e.g. "paper.pdf").
- url: the url from the notes (starts with file:///).
- location: the location from the notes (e.g. "page 4" or "section: Method").

Skip any section the notes mark NOT FOUND. Skip facts without a url.
Do not add, merge or invent facts."""


EXTRACT_PROMPT = EXTRACT_PROMPT + "\n\n" + SECTION_RULES.strip() 

class State(TypedDict):
    messages: Annotated[list, add_messages]
    sections: list[str]
    findings: list | None
    extract_usage: dict | None


def _tool_calls_so_far(messages: list) -> int:
    return sum(len(m.tool_calls) for m in messages if isinstance(m, AIMessage))


def _salvage(raw_msg) -> list[dict] | None:
    """Small models sometimes wrap the data in the schema shape:
    {"properties": {"findings": {"items": [...]}}}. Unwrap it if so."""
    try:
        data = json.loads(raw_msg.text)
    except (json.JSONDecodeError, TypeError, AttributeError):
        return None
    if not isinstance(data, dict):
        return None
    items = data.get("findings") or data.get("properties", {}).get("findings", {}).get("items")
    if not isinstance(items, list):
        return None
    try:
        return [Finding.model_validate(i).model_dump() for i in items]
    except Exception:
        return None


def build_graph(tools):
    base = get_chat("agent", agent="documents", max_tokens=1500)
    llm_with_tools = base.bind_tools(tools)
    extractor = get_chat("extract", agent="documents", max_tokens=EXTRACT_MAX_TOKENS) \
    .with_structured_output(DocumentFindings, method="json_schema", include_raw=True)
    
    async def call_model(state: State):
        resp = await llm_with_tools.ainvoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])
        return {"messages": [resp]}

    async def finalize(state: State):
        """Budget hit: drop the pending tool calls and force a tools-free final answer."""
        history = state["messages"][:-1]          # last AIMessage has unanswered tool_calls
        resp = await base.ainvoke([SystemMessage(SYSTEM_PROMPT)] + history
                                  + [HumanMessage(FINALIZE_PROMPT)])
        return {"messages": [resp]}

    def route(state: State) -> str:
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            return "extract"                      # model wrote its notes
        if _tool_calls_so_far(state["messages"]) > MAX_TOOL_CALLS:
            print(f"[documents] tool budget ({MAX_TOOL_CALLS}) used up, finalizing")
            return "finalize"
        return "tools"

    async def extract(state: State):
        notes = state["messages"][-1].text or ""
        if "file:///" not in notes:
            print("[documents] extract: notes have no file URLs, nothing to extract")
            print(f"[documents] notes preview: {notes[:400]!r}")
            return {"findings": [], "extract_usage": None}
        prompt = [
            SystemMessage(EXTRACT_PROMPT.format(sections="\n".join(state["sections"]))),
            HumanMessage(notes),
        ]
        last_err = None
        for _ in range(2):
            try:
                out = await extractor.ainvoke(prompt)
                usage = getattr(out["raw"], "usage_metadata", None)
                if out["parsed"] is not None:
                    return {"findings": [f.model_dump() for f in out["parsed"].findings],
                            "extract_usage": usage}
                salvaged = _salvage(out["raw"])
                if salvaged is not None:
                    print("[documents] extract: repaired schema-wrapped output")
                    return {"findings": salvaged, "extract_usage": usage}
                last_err = out["parsing_error"]
            except Exception as e:
                last_err = e
        raise ValueError(f"Extraction failed after retry: {last_err}")

    g = StateGraph(State)
    g.add_node("call_model", call_model)
    g.add_node("tools", ToolNode(tools))
    g.add_node("finalize", finalize)
    g.add_node("extract", extract)
    g.add_edge(START, "call_model")
    g.add_conditional_edges("call_model", route,
                            {"tools": "tools", "finalize": "finalize", "extract": "extract"})
    g.add_edge("tools", "call_model")
    g.add_edge("finalize", "extract")
    g.add_edge("extract", END)
    return g.compile()


def _clean_findings(raw: list[dict], sections: list[str]) -> list[dict]:
    """Deterministic guardrails: exact template section names, file:/// URLs, a location."""
    names = {s.lower(): s for s in sections}
    out, dropped = [], {"section": 0, "url": 0, "fact": 0, "location": 0}
    for f in raw:
        section = names.get(str(f.get("section", "")).strip().lower())
        url, fact = str(f.get("url") or ""), str(f.get("fact") or "")
        if section is None:
            dropped["section"] += 1
        elif not url.startswith("file:///"):
            dropped["url"] += 1
        elif not fact or "NOT FOUND" in fact.upper():
            dropped["fact"] += 1
        elif not f.get("location"):
            dropped["location"] += 1
        else:
            out.append({**f, "section": section})
    print(f"[documents] kept {len(out)} | dropped {dropped}")
    if raw and not out:
        print(f"[documents] first raw finding: {raw[0]}")
    return out


async def run_documents_agent(request: str, sections: list[str] | None = None,
                              sources: list[str] | None = None) -> dict:
    """request: what the document is about.
    sources: optional file names in data/uploads to restrict to (e.g. ["paper.pdf"])."""
    sections = sections or DEFAULT_SECTIONS
    try:
        tools = await load_mcp_tools(DOCUMENTS_MCP_URL)
        print(f"[documents] MCP tools: {[t.name for t in tools]}")
        graph = build_graph(tools)

        task = f"Request: {request}\n"
        if sources:
            task += "Use only these files: " + ", ".join(sources) + "\n"
        task += "\nSections to research (with what to look for):\n" + section_brief(sections)

        final = await graph.ainvoke(
            {"messages": [HumanMessage(task)], "sections": sections,
             "findings": None, "extract_usage": None},
            config={"recursion_limit": 2 * MAX_TOOL_CALLS + 10},
        )
    except Exception as e:
        print(f"[documents] FAILED: {type(e).__name__}: {e}")
        return AgentOutput(agent="documents", model=MODEL, steps=0, findings=[],
                           error=f"{type(e).__name__}: {e}").model_dump()

    raw = final["findings"] or []
    print(f"[documents] notes length: {len(final['messages'][-1].text or '')} chars")
    print(f"[documents] raw findings: {len(raw)} | sections: {sorted({f.get('section') for f in raw})}")

    return AgentOutput(agent="documents", model=MODEL,
                       steps=_tool_calls_so_far(final["messages"]),
                       findings=_clean_findings(raw, sections)).model_dump()


if __name__ == "__main__":
    result = asyncio.run(run_documents_agent("Technical documentation for the uploaded document"))
    print(f"steps: {result['steps']} | findings: {len(result['findings'])} | error: {result['error']}")
    print(json.dumps(result["findings"][:5], indent=2, ensure_ascii=False))