r"""Jira agent: LangGraph ReAct loop over Jira via the official Atlassian MCP server.

Graph:  START -> call_model --tool calls--> tools -> call_model
                          \--done / max steps--> structure -> END

Same design as the Atlassian (Confluence) agent: the LLM makes one scoped search,
issue text goes into a cache (never back into the chat), and a structure node
extracts cited findings in small batches (fewer LLM calls = fewer rate limits).
"""

import asyncio
import json
import os
from typing import Annotated, TypedDict

from fastmcp import Client
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from docgen.evals_utils import dump_fixture
from docgen.llm import get_chat, get_structured, model_for
from docgen.mcp_clients.atlassian_mcp_server import CLOUD_ID, JIRA_TOOLS, allowed_tools, atlassian_client
from docgen.schemas import AgentOutput, Findings

AGENT = "jira"
MODEL = model_for("agent", agent=AGENT)
MAX_STEPS = 4
MAX_ISSUE_CHARS = 3000
ISSUES_PER_BATCH = int(os.getenv("JIRA_ISSUES_PER_BATCH", "5"))
JQL = os.getenv("JIRA_JQL", "project = KAN AND labels = quickbite ORDER BY key")
BROWSE = f"https://{CLOUD_ID}/browse"
FIELDS = ["summary", "description", "issuetype", "status", "priority", "labels", "parent", "issuelinks"]


# ---------- helpers ----------
def _payload(result) -> dict:
    text = result.content[0].text if result.content else "{}"
    try:
        return json.loads(text).get("data", {})
    except json.JSONDecodeError:
        return {"raw": text[:2000]}


def _adf_text(node) -> str:
    """Flatten Jira's ADF description (nested JSON) into plain text.
    Plain strings (markdown descriptions) pass through unchanged."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(_adf_text(n) for n in node)
    if isinstance(node, dict):
        if node.get("type") == "text":
            return node.get("text", "")
        inner = _adf_text(node.get("content", []))
        if node.get("type") in {"paragraph", "heading", "listItem", "codeBlock"}:
            return inner + "\n"
        return inner
    return ""


def _issue_text(key: str, f: dict) -> str:
    parent = (f.get("parent") or {}).get("key")
    links = "; ".join(
        f"{link['type']['outward' if 'outwardIssue' in link else 'inward']} "
        f"{(link.get('outwardIssue') or link.get('inwardIssue'))['key']}"
        for link in f.get("issuelinks") or []
    )
    lines = [
        f"Key: {key}",
        f"Type: {(f.get('issuetype') or {}).get('name')}",
        f"Status: {(f.get('status') or {}).get('name')}",
        f"Priority: {(f.get('priority') or {}).get('name')}",
        f"Labels: {', '.join(f.get('labels') or [])}",
        f"Parent: {parent}" if parent else "",
        f"Links: {links}" if links else "",
        f"Summary: {f.get('summary')}",
        "",
        _adf_text(f.get("description")).strip(),
    ]
    return "\n".join(lines)[:MAX_ISSUE_CHARS]

def _source_block(item:dict) ->str:
     """One issue as the extractor sees it. Shared by extraction and eval fixtures,
       so the judge checks findings against exactly the text the LLM read."""
     return f"SOURCE: {item['title']}\nURL: {item['url']}\n{item['content']}"
    

# ---------- tools ----------
def make_tools(client: Client, cache: dict) -> list:
    @tool
    async def search_issues(jql: str) -> str:
        """Search Jira with JQL and load every matching issue for extraction.
        Returns key, type and summary for each issue."""
        args = {
            "cloudId": CLOUD_ID,
            "jql": JQL,              # always our scoped query, never the LLM's
            "maxResults": 25,
            "fields": FIELDS,
            "view": "evidence",      # has description + parent; "full" was timing out
        }
        result = None
        for attempt in range(2):
            try:
                result = await client.call_tool("searchJiraIssuesUsingJql", args, timeout=45)
                break
            except Exception as e:
                print(f"[jira] search attempt {attempt + 1} failed: {type(e).__name__}: {str(e)[:150]}")
                if attempt == 1:
                    raise
                await asyncio.sleep(3)
        data = _payload(result)
        issues = data.get("issues", [])
        if not issues:
            print(f"[jira] 0 issues; response keys: {list(data.keys())}")
        out = []
        for issue in issues:
            key, f = issue["key"], issue.get("fields", {})
            cache[key] = {"title": f"{key}: {f.get('summary')}",
                          "url": f"{BROWSE}/{key}",
                          "content": _issue_text(key, f)}
            out.append({"key": key, "type": (f.get("issuetype") or {}).get("name"),
                        "summary": f.get("summary")})
        return json.dumps(out, ensure_ascii=False)
    return [search_issues]

# ---------- state ----------
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    sections: list[str]
    steps: int
    findings: list[dict]


SYSTEM = """You are the Jira agent in a document-generation system.
Template sections to find facts for: {sections}.

How to work:
1. Make ONE call: search_issues with jql '{jql}'.
   It loads every matching issue automatically.
2. Then reply with just: DONE."""


EXTRACT = """Extract facts from these Jira issues for these template sections: {sections}.
Rules:
- One fact per finding, in your own words. Only facts written in the issues. Never guess.
- Use the issue DESCRIPTION for details; do not just restate the summary/title.
- Always mention the issue's type and status in the fact, e.g.
  "Bug (In Progress, High): duplicate UPI charge on payment retry; blocks KAN-3."
- Section rules:
  * Purpose: ONLY from Epics — the release goal. Never put a story or task here.
  * Key Features: what stories/epics deliver, with status.
  * Use Cases and Test Cases: acceptance criteria, user flows, bugs and their impact.
  * Tech Stack: only technologies explicitly named in the issues.
  * References: blockers, dependencies and issue links (e.g. "KAN-5 blocks KAN-3").
- "section" must be exactly one of the section names above.
- Skip sections with no facts. At most 15 findings.
- Each finding comes from ONE issue. Cite only the issue whose own summary or description
  states the fact. Never cite an issue that only mentions the topic in passing
  (e.g. do not cite a UI story for a backend or pricing-engine fact).
  If a fact needs two issues, write two findings.
- Never repeat a fact or technology in the same section. Merge duplicates into one finding.
- source = the SOURCE line of the issue the fact came from; url = that issue's URL line.

Return ONLY a JSON object in exactly this shape (no markdown, no plain array):
{{"findings": [{{"section": "...", "fact": "...", "source": "...", "url": "..."}}]}}

ISSUES:
{issues}"""



# ---------- graph ----------
def build_graph(tools: list, cache: dict):
    llm_with_tools = get_chat("agent", agent=AGENT).bind_tools(tools)
    structurer = get_structured("extract", Findings, agent=AGENT)

    async def call_model(state: AgentState) -> dict:
        response = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [response], "steps": state["steps"] + 1}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None) and state["steps"] < MAX_STEPS:
            return "tools"
        return "structure"

    async def extract_batch(batch: list[dict], sections: list[str]) -> list[dict]:
        text = "\n\n---\n\n".join(
            f"SOURCE: {i['title']}\nURL: {i['url']}\n{i['content']}" for i in batch)
        prompt = EXTRACT.format(sections=sections, issues=text)
        keys = [i["title"].split(":")[0] for i in batch]
        for attempt in range(3):
            try:
                result: Findings = await structurer.ainvoke(prompt)
                return [{**f.model_dump(), "source": f.source.removeprefix("SOURCE:").strip()}
                        for f in result.findings]
            except Exception as e:   # rate limit after retries, bad JSON, validation error
                print(f"[jira] extract failed for {keys} "
                      f"(attempt {attempt + 1}): {type(e).__name__}: {str(e)[:150]}")
                if attempt < 2:
                    await asyncio.sleep(30)
        return []   # skip this batch, keep the others

    async def structure(state: AgentState) -> dict:
        issues = list(cache.values())
        batches = [issues[i:i + ISSUES_PER_BATCH] for i in range(0, len(issues), ISSUES_PER_BATCH)]
        findings = []
        for batch in batches:   # sequential on purpose: free-tier rate limits
            findings.extend(await extract_batch(batch, state["sections"]))
        return {"findings": findings}

    g = StateGraph(AgentState)
    g.add_node("call_model", call_model)
    g.add_node("tools", ToolNode(tools))
    g.add_node("structure", structure)
    g.add_edge(START, "call_model")
    g.add_conditional_edges("call_model", route, {"tools": "tools", "structure": "structure"})
    g.add_edge("tools", "call_model")
    g.add_edge("structure", END)
    return g.compile()
    
# ---------- entry point (the A2A executor calls this) ----------
async def run_jira_agent(request: str, sections: list[str]) -> dict:
    cache: dict = {}   
    try:
        async with atlassian_client() as client:
            await allowed_tools(client, JIRA_TOOLS)
            graph = build_graph(make_tools(client, cache), cache)
            final = await graph.ainvoke({
                "messages": [SystemMessage(SYSTEM.format(sections=sections, jql=JQL)),
                             HumanMessage(request)],
                "sections": sections,
                "steps": 0,
                "findings": [],
            })
    except Exception as e:   # quota, MCP drop, auth -- never crash the whole pipeline
        print(f"[jira] agent failed: {type(e).__name__}: {str(e)[:200]}")
        return AgentOutput(agent=AGENT, model=MODEL, steps=0, findings=[],
                           error=f"{type(e).__name__}: {str(e)[:200]}").model_dump()

    print(f"[jira] issues read: {list(cache.keys())}")
    
    
    # Eval fixtures: save what the extractor read (context) and what it produced (findings).
    # Off by default; set DUMP_FIXTURES=1 only for a capture run.
    if os.getenv("DUMP_FIXTURES") == "1":
        context = "\n\n---\n\n".join(_source_block(i) for i in cache.values())
        dump_fixture(AGENT, context, final["findings"])
        print(f"[jira] fixtures written: {len(cache)} issues, {len(final['findings'])} findings")
    
    
    error = None
    if cache and not final["findings"]:
        error = f"Read {len(cache)} issues but extracted 0 findings (all extractions failed; see agent log)"
    elif not cache:
        error = "No Jira issues were read"
    return AgentOutput(agent=AGENT, model=MODEL, steps=final["steps"],
                       findings=final["findings"], error=error).model_dump()


if __name__ == "__main__":
    out = asyncio.run(run_jira_agent(
        "Technical documentation for QuickBite v2.4",
        ["Purpose", "Key Features", "Use Cases and Test Cases", "Tech Stack", "References"]))
    print(f"steps: {out['steps']} | findings: {len(out['findings'])} | error: {out['error']}")
    print(json.dumps(out["findings"][:5], indent=2, ensure_ascii=False))