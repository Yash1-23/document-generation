"""TestRail Agent

LangGraph ReAct loop (call_model <-> tools) over the local TestRail MCP server (8003),
plus a final extract node that turns the research notes into section-tagged findings.
Model: TESTRAIL_MODEL from .env (no fallback).
"""

import asyncio
import json
import re
import os
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv
from pydantic import BaseModel

from docgen.agents.github_agent import load_mcp_tools
from docgen.llm import get_chat, model_for
from docgen.schemas import AgentOutput, Finding

load_dotenv()

AGENT = "testrail"
TESTRAIL_MCP_URL = os.getenv("TESTRAIL_MCP_URL", "http://127.0.0.1:8003/mcp")
MODEL = model_for("agent", agent=AGENT)      # model name, used for settings, logs and metadata

EXTRACT_MAX_TOKENS = 8192
DEFAULT_SECTIONS = ["Use cases and test cases", "Key features"]


# What each section means for TestRail. Sections not listed here get GENERIC_GUIDE.
SECTION_GUIDE: dict[str, str] = {
    "Use cases and test cases": (
        "The main source for this section. For each relevant test case: its id and title, "
        "the TestRail section it belongs to (= the use case / feature area), preconditions, "
        "and steps with expected results in short form."
    ),
    "Key features": (
        "Only features that the test cases clearly exercise, named from TestRail section "
        "names and case titles (e.g. 'Fraud detection' section -> fraud detection feature)."
    ),
}

GENERIC_GUIDE = (
    "Use only test cases that directly support this section. "
    "If nothing does, write NOT FOUND in TestRail."
)


def _guide(section: str) -> str:
    """Return the guide text for a section, ignoring case; GENERIC_GUIDE if unknown."""
    lookup = {k.lower(): v for k, v in SECTION_GUIDE.items()}
    return lookup.get(section.strip().lower(), GENERIC_GUIDE)


def section_brief(sections: list[str]) -> str:
    """Numbered list of sections with their guides, inserted into the task message."""
    return "\n".join(f"{i}. {s}\n   {_guide(s)}" for i, s in enumerate(sections, 1))


class TestRailFindings(BaseModel):
    """Extract step output: a flat list of findings (same Finding schema as all agents)."""
    findings: list[Finding]


SYSTEM_PROMPT = """You are the TestRail research agent in a document-generation system.
You collect evidence from TestRail test cases for the document sections listed in the task.
Another component writes the final document; you only gather facts.

## Tool order (follow strictly)
1. list_projects   - skip it: the task already gives the project id and name.
                     Use that project only. Never switch to another project.
2. list_test_cases - for that project_id (pass suite_id only if the project has multiple suites).
3. get_test_case   - for EVERY case returned by list_test_cases, up to 8 cases.

## Rules
- At most 12 tool calls in total.
- Only state what tool outputs show. No outside knowledge, no guessing, no invented test cases.
- Every fact must carry the test case URL it came from (the "url" field from the tools).
- If a tool returns an error, note it and continue.
- If a section has no evidence, write exactly: NOT FOUND in TestRail.

## Final answer format
When finished, stop calling tools and write research notes in exactly this format,
one block per section, in the order given in the task:

### <Section name>
- C<id> <title> [<TestRail section>]: <preconditions>; steps: <step -> expected; ...> (source: <url>)

Do not add sections that were not requested. No introduction or conclusion."""


EXTRACT_PROMPT = """Convert the research notes into a flat list of findings: one finding per test case per section.

Allowed section names (copy exactly, same spelling and case):
{sections}

For each finding:
- section: one of the allowed names above.
- fact: one or two sentences: case id, title, and what it verifies (key steps and expected results).
  Use only what the notes say.
- source: "TestRail C<id>".
- url: the test case URL from the notes (https://...).
- location: null.

Return a JSON object of the form {{"findings": [...]}}.
Skip any section the notes mark NOT FOUND. Skip facts without an https:// URL.
Do not add, merge or invent facts.
"""

# Sent once if the model ends its turn with no tool calls and no text.
NUDGE = ("Stop calling tools. Write the research notes now, in exactly the final answer "
         "format from the instructions, using only the tool outputs above.")


class State(TypedDict):
    """Graph state: chat history, requested sections, extracted findings, extract token usage."""
    messages: Annotated[list, add_messages]
    sections: list[str]
    findings: list | None
    extract_usage: dict | None


def _text(msg) -> str:
    """Plain text of a model reply. Groq returns a string; Gemini 3.x returns a list
    of parts like [{"type": "text", "text": "..."}]. This handles both."""
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p if isinstance(p, str) else p.get("text", "")
                       for p in content if isinstance(p, (str, dict)))
    return ""


def _salvage(raw_msg) -> list[dict] | None:
    """Repair a common bad reply: the model wraps the data in the schema shape,
    {"properties": {"findings": {"items": [...]}}}. Returns findings, or None if unfixable."""
    try:
        data = json.loads(_text(raw_msg))
    except (json.JSONDecodeError, TypeError):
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


def _build_extractor():
    """Create the model that turns notes into TestRailFindings.
    gpt-oss and Gemini support strict json_schema; other Groq models use json_mode.
    reasoning_effort is a gpt-oss-only setting. include_raw=True keeps the raw reply
    so _salvage can repair it."""
    kw = {"max_tokens": EXTRACT_MAX_TOKENS}
    if "gpt-oss" in MODEL:
        kw["reasoning_effort"] = "low"
    method = "json_schema" if ("gpt-oss" in MODEL or MODEL.startswith("gemini")) else "json_mode"
    llm = get_chat("extract", agent=AGENT, **kw)
    return llm.with_structured_output(TestRailFindings, method=method, include_raw=True)


def build_graph(tools):
    """Build the LangGraph: call_model <-> tools until the model stops, then extract -> END."""
    llm = get_chat("agent", agent=AGENT)
    llm_with_tools = llm.bind_tools(tools)
    extractor = _build_extractor()

    async def _ask_for_notes(msgs: list):
        """Ask once more for the final notes with tool calls switched off.
        Tries tool_choice='none' first; if the provider rejects it, uses the plain model."""
        try:
            return await llm.bind_tools(tools, tool_choice="none").ainvoke(msgs)
        except Exception as e:
            print(f"[{AGENT}] tool_choice='none' not accepted ({type(e).__name__}), retrying without tools")
            return await llm.ainvoke(msgs)

    async def call_model(state: State):
        """One ReAct step: the model either calls tools or writes the final notes.
        If it returns nothing at all, ask once more for the notes."""
        msgs = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
        resp = await llm_with_tools.ainvoke(msgs)
        if not resp.tool_calls and not _text(resp).strip():
            reason = resp.response_metadata.get("finish_reason")
            print(f"[{AGENT}] empty final answer (finish_reason={reason}), asking for notes")
            resp = await _ask_for_notes(msgs + [HumanMessage(NUDGE)])
        return {"messages": [resp]}

    async def extract(state: State):
        """Turn the final notes into structured findings. Tries twice, repairing a
        schema-wrapped reply with _salvage; raises if both attempts fail."""
        notes = _text(state["messages"][-1])
        if "http" not in notes:
            print(f"[{AGENT}] extract: notes have no URLs, nothing to extract")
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
                    print(f"[{AGENT}] extract: repaired schema-wrapped output")
                    return {"findings": salvaged, "extract_usage": usage}
                last_err = out["parsing_error"]
            except Exception as e:
                last_err = e
        raise ValueError(f"Extraction failed after retry: {last_err}")

    g = StateGraph(State)
    g.add_node("call_model", call_model)
    g.add_node("tools", ToolNode(tools))
    g.add_node("extract", extract)
    g.add_edge(START, "call_model")
    g.add_conditional_edges("call_model", tools_condition, {"tools": "tools", END: "extract"})
    g.add_edge("tools", "call_model")
    g.add_edge("extract", END)
    return g.compile()


def _clean_findings(raw: list[dict], sections: list[str]) -> list[dict]:
    """Deterministic guardrails after the LLM: keep only findings with an exact template
    section name, a real http(s) URL and a non-empty fact. Logs what was dropped and why."""
    names = {s.lower(): s for s in sections}
    out, dropped = [], {"section": 0, "url": 0, "fact": 0}
    for f in raw:
        section = names.get(str(f.get("section", "")).strip().lower())
        url, fact = str(f.get("url") or ""), str(f.get("fact") or "")
        if section is None:
            dropped["section"] += 1
        elif not url.startswith("http"):
            dropped["url"] += 1
        elif not fact or "NOT FOUND" in fact.upper():
            dropped["fact"] += 1
        else:
            out.append({**f, "section": section})
    print(f"[{AGENT}] kept {len(out)} | dropped {dropped}")
    if raw and not out:
        print(f"[{AGENT}] first raw finding: {raw[0]}")
    return out


def _norm(s: str) -> str:
    """Lowercase and strip everything but letters and digits, for loose name matching."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _as_projects(raw) -> list[dict]:
    """Normalise list_projects output into a list of {id, name, ...} dicts.
    MCP tool output can be a JSON string, a list of content blocks, or a list/dict."""
    if isinstance(raw, list) and raw and isinstance(raw[0], dict) and "text" in raw[0]:
        raw = raw[0]["text"]
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    if isinstance(raw, dict):
        raw = raw.get("projects", [])
    return [p for p in raw if isinstance(p, dict) and "id" in p and "name" in p]


async def _resolve_project(tools, hints: list[str]) -> tuple[dict | None, list[str]]:
    """Pick the TestRail project in code, not by the LLM: the first project whose name
    matches a hint (a project name or URL). Returns (project or None, all project names)."""
    list_projects = next(t for t in tools if t.name == "list_projects")
    projects = _as_projects(await list_projects.ainvoke({}))
    names = [p["name"] for p in projects]
    for h in hints:
        nh = _norm(h.rstrip("/").split("/")[-1])   # also accepts a URL as the hint
        for p in projects:
            np_ = _norm(p["name"])
            if nh and (nh == np_ or nh in np_ or np_ in nh):
                return p, names
    return None, names


async def run_testrail_agent(request: str, sections: list[str] | None = None,
                             sources: list[str] | None = None) -> dict:
    """Entry point (the A2A executor calls this). Resolves the project, runs the graph,
    and returns an AgentOutput dict. Never raises: failures come back in the error field.

    request: what the document is about (e.g. 'Technical documentation for ClaimFlow').
    sources: optional hints such as a TestRail project name or URL (e.g. typed in the UI).
    Project hint order: sources -> TESTRAIL_PROJECT env var (default) -> the request text."""
    sections = sections or DEFAULT_SECTIONS
    print(f"[{AGENT}] model: {MODEL}")

    try:
        tools = await load_mcp_tools(TESTRAIL_MCP_URL)
    except Exception as e:
        msg = f"TestRail MCP not reachable at {TESTRAIL_MCP_URL}: {type(e).__name__}: {e}"
        print(f"[{AGENT}] {msg}")
        return AgentOutput(agent=AGENT, model=MODEL, steps=0, findings=[], error=msg).model_dump()

    default_project = os.getenv("TESTRAIL_PROJECT")
    hints = [s for s in (sources or []) if s] or ([default_project] if default_project else []) or [request]
    project, available = await _resolve_project(tools, hints)
    print(f"[{AGENT}] available projects: {available}")
    if project is None:
        msg = f"No TestRail project matches {hints}. Available: {available}"
        print(f"[{AGENT}] {msg}")
        return AgentOutput(agent=AGENT, model=MODEL, steps=0, findings=[], error=msg).model_dump()
    print(f"[{AGENT}] using project {project['id']}: {project['name']} (hints: {hints})")

    graph = build_graph(tools)
    task = f"Request: {request}\n"
    task += (f"TestRail project (already selected, do not call list_projects): "
             f"id={project['id']}, name={project['name']}\n")
    task += "\nSections to research (with what to look for):\n" + section_brief(sections)

    try:
        final = await graph.ainvoke(
            {"messages": [HumanMessage(task)], "sections": sections,
             "findings": None, "extract_usage": None},
            config={"recursion_limit": 30},
        )
    except Exception as e:
        print(f"[{AGENT}] FAILED: {type(e).__name__}: {e}")
        return AgentOutput(agent=AGENT, model=MODEL, steps=0, findings=[],
                           error=f"{type(e).__name__}: {e}").model_dump()

    raw = final["findings"] or []
    notes = _text(final["messages"][-1])
    print(f"[{AGENT}] notes length: {len(notes)} chars")
    print(f"[{AGENT}] raw findings: {len(raw)} | sections: {sorted({str(f.get('section')) for f in raw})}")
    print(f"[{AGENT}] extract usage: {final['extract_usage']}")
    for m in final["messages"]:
        if isinstance(m, AIMessage) and m.tool_calls:
            print(f"[{AGENT}] called: {[(c['name'], c['args']) for c in m.tool_calls]}")
    tool_calls = sum(len(m.tool_calls) for m in final["messages"] if isinstance(m, AIMessage))

    findings = _clean_findings(raw, sections)
    error = None if findings else f"0 findings from TestRail project '{project['name']}'"
    return AgentOutput(agent=AGENT, model=MODEL, steps=tool_calls,
                       findings=findings, error=error).model_dump()


if __name__ == "__main__":
    # Standalone test: TestRail MCP server (8003) must be running.
    # No sources passed -> uses TESTRAIL_PROJECT from .env (default ClaimFlow).
    # To test another project: pass it as the third argument, e.g. ["Sample Project"].
    result = asyncio.run(run_testrail_agent(
        "Technical documentation",
        ["Use Cases and Test Cases", "Key Features"]))
    print(f"steps: {result['steps']} | findings: {len(result['findings'])} | error: {result['error']}")
    print(json.dumps(result["findings"][:5], indent=2, ensure_ascii=False))