"""GitHub Agent

LangGraph ReAct loop (call_model <-> tools) over the local GitHub MCP server (8002),
plus a final extract node that turns the research notes into section-tagged findings.
Model: GITHUB_MODEL from .env. Works with Groq (gpt-oss) and Gemini models.
"""

import asyncio
import json
from typing import Annotated, TypedDict
import os
from fastmcp import Client
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel

from docgen.llm import get_chat, model_for
from docgen.schemas import AgentOutput, Finding

AGENT = "github"
GITHUB_MCP_URL = os.getenv("GITHUB_MCP_URL", "http://127.0.0.1:8002/mcp")

MODEL = model_for("agent", agent=AGENT)      # model name, used for settings, logs and metadata

EXTRACT_MAX_TOKENS = 8192  # extract writes every fact as JSON
DEFAULT_SECTIONS = ["Purpose", "Key features", "Use cases and test cases", "Tech stack", "References"]

# Section guide: what each section means + which GitHub sources count as evidence.
# Sections not listed here (e.g. from an uploaded template) get GENERIC_GUIDE.
SECTION_GUIDE: dict[str, str] = {
    "Purpose": (
        "What the project is and the problem it solves, in 1-3 sentences. "
        "Look at: repo description, README title/intro paragraph, 'description' field in "
        "pyproject.toml / package.json / setup.py."
    ),
    "Key features": (
        "Main capabilities the project offers. "
        "Look at: README 'Features' / 'Highlights' / 'What it does' lists, repo topics, "
        "top-level folder names that clearly map to a feature (e.g. auth/, api/, cli/)."
    ),
    "Use cases and test cases": (
        "Who uses it and for what, plus any test coverage. "
        "Look at: README 'Usage' / 'Examples' / 'Quickstart' sections, examples/ folder, "
        "presence of tests/ folder and test framework in dependencies (pytest, jest). "
        "Do NOT invent test cases. Detailed test cases normally come from TestRail, "
        "so NOT FOUND is acceptable here."
    ),
    "Tech stack": (
        "Languages, frameworks, key libraries, build and runtime tools. "
        "Look at: repo languages from metadata, dependency files (requirements.txt, "
        "pyproject.toml, package.json, go.mod, pom.xml), Dockerfile, docker-compose.yml, "
        "CI files in .github/workflows/. List only the main 5-10 dependencies, not all of them."
    ),
    "References": (
        "Links a reader would need. "
        "Look at: repo URL, homepage field from metadata, documentation links in README, "
        "API spec files (openapi.yaml, swagger.json), LICENSE, gist URLs given in the task."
    ),
    #  optional GitHub-specific sections (template can request them) 
    "Project structure": (
        "How the repository is organised. "
        "Look at: get_file_tree output. Describe top-level folders and their role in one line each."
    ),
    "Setup and installation": (
        "How to install and run the project. "
        "Look at: README 'Installation' / 'Getting started' / 'Setup' sections, Dockerfile, "
        "docker-compose.yml, Makefile, required env vars mentioned in README or .env.example."
    ),
    "API endpoints": (
        "Public API surface. "
        "Look at: API spec files (openapi/swagger) and README API sections. "
        "List endpoints as METHOD /path - purpose."
    ),
    "Architecture": (
        "How the system is structured: main components and how they interact. "
        "Look at: README 'Architecture' / 'How it works' sections and diagrams, "
        "get_file_tree top-level folders, docker-compose.yml services."
    ),
}
SECTION_GUIDE["API Reference"] = SECTION_GUIDE["API endpoints"]

GENERIC_GUIDE = (
    "Use any GitHub source that directly supports this section. "
    "If nothing directly supports it, write NOT FOUND in GitHub sources."
)

_GUIDE_LOOKUP = {k.lower(): v for k, v in SECTION_GUIDE.items()}


def section_brief(sections: list[str]) -> str:
    """Numbered list of sections with their guides, inserted into the task message."""
    return "\n".join(
        f"{i}. {s}\n   {_GUIDE_LOOKUP.get(s.strip().lower(), GENERIC_GUIDE)}"
        for i, s in enumerate(sections, 1)
    )


class GitHubFindings(BaseModel):
    """Extract step output: a flat list of findings (same Finding schema as all agents)."""
    findings: list[Finding]


SYSTEM_PROMPT = """You are the GitHub research agent in a document-generation system.
You collect evidence from ONE GitHub repository (plus gists, if given) for the document
sections listed in the task. Another component writes the final document; you only gather facts.

## Tool order (follow strictly)
1. get_repo_metadata  - always first.
2. get_readme
3. get_file_tree      - top level only.
4. get_file           - at most 2 dependency files (prefer the main package's file),
                        plus any file listed in api_spec_files.
5. get_gist           - only for gist URLs given in the task.

## README fallback
Use this ONLY if get_readme returns an error or fewer than ~200 characters of real content:
a. Use the description field from the dependency files you already read.
b. If the tree has a docs/ folder, read at most 1 Markdown file from it.
c. Read at most 2 entry-point files (main.py, app.py, cli.py, src/<package>/__init__.py, index.js).
   Use only docstrings, comments, CLI arguments, route definitions and top-level function/class names.
   Do not explain implementation details.
If the README is present and useful, never read source code files.

## Rules
- At most 10 tool calls in total.
- Only state what tool outputs show. No outside knowledge, no guessing.
- Every fact must have the GitHub URL it came from (the "url" or "html_url" field), never just "README".
- If a tool returns an error, note it and continue with the other tools.
- Each section has a guide in the task telling you where to look. Follow it.
- If a section has no evidence, write exactly: NOT FOUND in GitHub sources.

## Final answer format
When finished, stop calling tools and write research notes in exactly this format,
one block per section, in the order given in the task:

### <Section name>
- <fact> (source: <url>)
- <fact> (source: <url>)

Do not add sections that were not requested. Do not write an introduction or conclusion."""

EXTRACT_PROMPT = """Convert the research notes into a flat list of findings: exactly one finding per fact.

Allowed section names (copy exactly, same spelling and case):
{sections}

For each finding:
- section: one of the allowed names above.
- fact: the fact, short and specific, in one sentence. Use only what the notes say.
- source: a short label for where it came from, e.g. "README.md", "requirements.txt", "Repository metadata".
- url: the full https:// URL from the notes.
- location: null.

Return a JSON object of the form {{"findings": [...]}}.
Skip any section the notes mark NOT FOUND. Skip facts without an https:// URL.
Do not add, merge or invent facts.
"""

# Sent once if the model ends its turn with no tool calls and no text.
NUDGE = ("Stop calling tools. Write the research notes now, in exactly the final answer "
         "format from the instructions, using only the tool outputs above.")

# Tools that must run before the agent may finish, per requested section (lower case).
REQUIRED_TOOLS = {"tech stack": ["get_file_tree", "get_file"]}

# Sent once if the model tries to finish before the required tools have run.
REMIND = ("You are not finished. You have not called: {missing}. "
          "Call get_file_tree, then get_file on the main dependency file. "
          "Then write the complete research notes again for ALL sections, including Tech Stack.")


# MCP tools -> LangChain tools (TestRail imports load_mcp_tools from here) 
def _make_tool(url: str, name: str, description: str, schema: dict) -> StructuredTool:
    """Wrap one MCP tool as a LangChain tool. Each call opens a short MCP session.
    Errors are returned to the LLM as JSON instead of crashing the loop."""
    async def _call(**kwargs) -> str:
        try:
            async with Client(url) as c:
                res = await c.call_tool(name, kwargs)
            return "\n".join(getattr(part, "text", "") for part in res.content)
        except Exception as e:
            return json.dumps({"error": str(e)})

    return StructuredTool.from_function(
        coroutine=_call, name=name, description=description or name, args_schema=schema
    )


async def load_mcp_tools(url: str) -> list[StructuredTool]:
    """List the tools of the MCP server at `url` and wrap each one as a LangChain tool."""
    async with Client(url) as c:
        specs = await c.list_tools()
    return [
        _make_tool(url, s.name, s.description, getattr(s, "input_schema", None) or s.inputSchema)
        for s in specs
    ]


# graph 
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
    """Create the model that turns notes into GitHubFindings.
    gpt-oss and Gemini support strict json_schema; other Groq models use json_mode.
    reasoning_effort is a gpt-oss-only setting. include_raw=True keeps the raw reply
    so _salvage can repair it."""
    kw = {"max_tokens": EXTRACT_MAX_TOKENS}
    if "gpt-oss" in MODEL:
        kw["reasoning_effort"] = "low"
    method = "json_schema" if ("gpt-oss" in MODEL or MODEL.startswith("gemini")) else "json_mode"
    llm = get_chat("extract", agent=AGENT, **kw)
    return llm.with_structured_output(GitHubFindings, method=method, include_raw=True)


def _missing_tools(messages: list, sections: list[str]) -> list[str]:
    """Required tools for the requested sections that the model has not called yet."""
    called = {c["name"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls}
    needed = [t for s in sections for t in REQUIRED_TOOLS.get(s.strip().lower(), [])]
    return [t for t in needed if t not in called]


def build_graph(tools: list[StructuredTool]):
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
        If it returns nothing at all (a known gpt-oss quirk), ask once more for the notes."""
        msgs = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
        resp = await llm_with_tools.ainvoke(msgs)
        if not resp.tool_calls and not _text(resp).strip():
            reason = resp.response_metadata.get("finish_reason")
            print(f"[{AGENT}] empty final answer (finish_reason={reason}), asking for notes")
            resp = await _ask_for_notes(msgs + [HumanMessage(NUDGE)])

        # The prompt asks for these tools, but the model can skip them, so check in code (once).
        missing = _missing_tools(state["messages"], state["sections"])
        reminded = any(m.additional_kwargs.get("tool_reminder") for m in state["messages"])
        if not resp.tool_calls and missing and not reminded:
            print(f"[{AGENT}] tried to finish without {missing}, sending it back once")
            reminder = HumanMessage(REMIND.format(missing=", ".join(missing)),
                                    additional_kwargs={"tool_reminder": True})
            retry = await llm_with_tools.ainvoke(msgs + [resp, reminder])
            if retry.tool_calls or _text(retry).strip():
                return {"messages": [resp, reminder, retry]}
        return {"messages": [resp]}

    async def extract(state: State):
        """Turn the final notes into structured findings. Tries twice, repairing a
        schema-wrapped reply with _salvage; raises if both attempts fail."""
        notes = _text(state["messages"][-1])  # only the final notes, not every tool output
        if "http" not in notes:
            print(f"[{AGENT}] extract: notes have no URLs, nothing to extract")
            return {"findings": [], "extract_usage": None}
        prompt = [
            SystemMessage(EXTRACT_PROMPT.format(sections="\n".join(state["sections"]))),
            HumanMessage(notes),
        ]
        last_err = None
        for _ in range(2):  # one retry on a bad response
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


#  entry point 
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


async def run_github_agent(repo_url: str, sections: list[str] | None = None,
                           gist_urls: list[str] | None = None) -> dict:
    """Entry point (the A2A executor calls this). Runs the graph on one repo and returns
    an AgentOutput dict. Never raises: failures come back in the error field."""
    sections = sections or DEFAULT_SECTIONS
    gist_urls = gist_urls or []
    print(f"[{AGENT}] model: {MODEL}")

    tools = await load_mcp_tools(GITHUB_MCP_URL)
    graph = build_graph(tools)

    task = f"Repository: {repo_url}\n"
    if gist_urls:
        task += "Gists: " + ", ".join(gist_urls) + "\n"
    task += "\nSections to research (with where to look):\n" + section_brief(sections)

    try:
        final = await graph.ainvoke(
            {"messages": [HumanMessage(task)], "sections": sections,
             "findings": None, "extract_usage": None},
            config={"recursion_limit": 25},
        )
    except Exception as e:
        print(f"[{AGENT}] FAILED: {type(e).__name__}: {e}")
        return AgentOutput(agent=AGENT, model=MODEL, steps=0, findings=[],
                           error=f"{type(e).__name__}: {e}").model_dump()

    raw = final["findings"] or []
    notes = _text(final["messages"][-1])
    print(f"[{AGENT}] notes length: {len(notes)} chars")
    print(f"[{AGENT}] raw findings: {len(raw)} | sections: {sorted({f.get('section') for f in raw})}")
    print(f"[{AGENT}] extract usage: {final['extract_usage']}")
    for m in final["messages"]:
        if isinstance(m, AIMessage) and m.tool_calls:
            print(f"[{AGENT}] called: {[(c['name'], c['args']) for c in m.tool_calls]}")
    tool_calls = sum(len(m.tool_calls) for m in final["messages"] if isinstance(m, AIMessage))

    return AgentOutput(agent=AGENT, model=MODEL, steps=tool_calls,
                       findings=_clean_findings(raw, sections)).model_dump()


if __name__ == "__main__":
    # Standalone test: GitHub MCP server (8002) must be running.
    result = asyncio.run(run_github_agent("https://github.com/Yash1-23/Claimflow"))
    print(f"steps: {result['steps']} | findings: {len(result['findings'])} | error: {result['error']}")
    print(json.dumps(result["findings"][:5], indent=2, ensure_ascii=False))