r"""Atlassian agent: LangGraph graph over Confluence via the official MCP server.

Graph:  START -> fetch -> structure -> END

fetch      deterministic: page ids come from the UI links/ids (or ATLASSIAN_PARENT_PAGE_ID),
           the CQL is built in code, and every matching page is loaded into the cache.
           No LLM writes CQL, so there is no invalid-query 400.
structure  LLM extraction: one structured call per page -> findings.
"""

import asyncio
import json
import os
import re
from typing import TypedDict
from pathlib import Path
from fastmcp import Client
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

from docgen.llm import get_structured, model_for
from docgen.mcp_clients.atlassian_mcp_server import CLOUD_ID, atlassian_client, allowed_tools, CONFLUENCE_TOOLS
from docgen.schemas import AgentOutput, Findings

# Shared section-placement rules (same file for every agent).
SECTION_RULES = (
    Path(__file__).resolve().parents[1] / "prompts" / "section_rules.txt"
).read_text(encoding="utf-8")

AGENT = "atlassian"
MODEL = model_for("agent", agent=AGENT)
MAX_PAGE_CHARS = 6000
MAX_PAGES = int(os.getenv("ATLASSIAN_MAX_PAGES", "25"))
MAX_CONCURRENCY = int(os.getenv("EXTRACT_CONCURRENCY", "1"))
PARENT_ID = os.getenv("ATLASSIAN_PARENT_PAGE_ID", "3309585")
WIKI = f"https://{CLOUD_ID}/wiki"




# ---------- tools ----------
def _payload(result) -> dict:
    text = result.content[0].text if result.content else "{}"
    try:
        return json.loads(text).get("data", {})
    except json.JSONDecodeError:
        return {"raw": text[:2000]}


def make_tools(client: Client, cache: dict) -> list:
    @tool
    async def search_pages(cql: str, limit: int = 25) -> str:
        """Search Confluence with CQL(confluence query language) and load every matching page for extraction.
        Returns page id, title, url and headings for each page. """
        raw = await client.call_tool(
            "searchConfluence", {"cloudId": CLOUD_ID, "cql": cql, "limit": limit})
        data = _payload(raw)
        results = data.get("results") or []
        print(f"[atlassian] search: keys={list(data.keys())} | n={len(results)} "
              f"| first={str(results[:1])[:300]}")
        if not data:   # payload not under "data" -> show the raw response
            print(f"[atlassian] raw search response: {str(raw.content[0].text)[:500] if raw.content else None}")
        ids = []
        for r in results:
            pid = (r.get("content") or r).get("id")   # old shape: r.content.id, new shape: r.id
            if pid and str(pid) not in ids:
                ids.append(str(pid))
        pages = [json.loads(await read_page.ainvoke({"page_id": pid})) for pid in ids]
        return json.dumps(pages, ensure_ascii=False)

    @tool
    async def read_page(page_id: str) -> str:
        """Read one Confluence page by id. Returns its title, url and section headings.
        The full text is saved automatically for fact extraction."""
        data = _payload(await client.call_tool(
            "getConfluenceContent",
            {"cloudId": CLOUD_ID, "contentId": page_id, "detail": "full", "content_format": "markdown"}))
        body = data.get("body", {}).get("value", "")
        title = data.get("title")
        url = f"{WIKI}/pages/viewpage.action?pageId={page_id}"
        cache[page_id] = {"title": title or f"Page {page_id}", "url": url,
                          "content": body[:MAX_PAGE_CHARS]}
        headings = [line.strip("# ").strip() for line in body.splitlines() if line.startswith("#")]
        return json.dumps({"id": page_id, "title": title, "url": url, "headings": headings},
                          ensure_ascii=False)

    @tool
    async def list_spaces() -> str:
        """List Confluence spaces (key, name). Use only if you don't know where to search."""
        data = _payload(await client.call_tool(
            "executeRead",
            {"name": "listConfluenceSpaces", "cloudId": CLOUD_ID, "inputs": {"limit": 25}},
        ))
        results = data.get("results") or data.get("data", {}).get("results", [])
        return json.dumps([{"key": s["key"], "name": s["name"]} for s in results])

    return [search_pages, read_page, list_spaces]
# ---------- page ids from the UI input ----------
def page_ids_from(sources: list[str] | None) -> list[str]:
    """Turn the UI's Confluence input into numeric page ids.

    Accepts page URLs (.../pages/3309585/Title) and bare ids ("3309585").
    Anything else (a site URL, a space key) is ignored. Falls back to
    ATLASSIAN_PARENT_PAGE_ID when nothing usable was given."""
    ids: list[str] = []
    for s in sources or []:
        s = s.strip()
        m = re.search(r"/pages/(\d+)", s) or re.search(r"pageId=(\d+)", s) or re.fullmatch(r"(\d+)", s)
        if m and m.group(1) not in ids:
            ids.append(m.group(1))
    return ids or [PARENT_ID]


def build_cql(ids: list[str]) -> str:
    """Each given page plus every page under it. Ids are digits only, so the query is always valid."""
    return " OR ".join(f"id = {i} OR ancestor = {i}" for i in ids)


# ---------- state ----------
class AgentState(TypedDict):
    page_ids: list[str]
    sections: list[str]
    steps: int
    findings: list[dict]


EXTRACT = """Extract facts from this Confluence page for these template sections: {sections}.
Rules:
- One fact per finding, in your own words. Only facts written in the page. Never guess.
- State facts about the product or release, not about the page itself.
- "section" must be exactly one of the section names above.
- Skip sections with no facts. At most 12 findings.
- Every finding must use source="{title}" and url="{url}".

Return ONLY a JSON object in exactly this shape (no markdown, no plain array):
{{"findings": [{{"section": "...", "fact": "...", "source": "...", "url": "..."}}]}}

PAGE:
{content}"""

EXTRACT = EXTRACT.replace("\nReturn ONLY", "\n" + SECTION_RULES.strip() + "\n\nReturn ONLY", 1)
# ---------- graph ----------
def build_graph(tools: list, cache: dict):
    search_pages = tools[0]
    structurer = get_structured("extract", Findings, agent=AGENT)

    async def fetch(state: AgentState) -> dict:
        cql = build_cql(state["page_ids"])
        print(f"[atlassian] CQL: {cql}")
        await search_pages.ainvoke({"cql": cql, "limit": MAX_PAGES})
        return {"steps": state["steps"] + 1}

    async def extract_page(page: dict, sections: list[str]) -> list[dict]:
        prompt = EXTRACT.format(sections=sections, **page)
        for attempt in range(3):
            try:
                result: Findings = await structurer.ainvoke(prompt)
                return [f.model_dump() for f in result.findings]
            except Exception as e:   # rate limit after retries, bad JSON, validation error
                print(f"[atlassian] extract failed for '{page['title']}' "
                      f"(attempt {attempt + 1}): {type(e).__name__}: {str(e)[:150]}")
                await asyncio.sleep(15)
        return []   # skip this page, keep the others

    async def structure(state: AgentState) -> dict:
        sem = asyncio.Semaphore(MAX_CONCURRENCY)

        async def limited(page):
            async with sem:
                return await extract_page(page, state["sections"])

        pages = [p for p in cache.values() if len(p["content"].strip()) > 200]
        results = await asyncio.gather(*[limited(p) for p in pages])
        return {"findings": [f for page_findings in results for f in page_findings],
                "steps": state["steps"] + len(pages)}

    g = StateGraph(AgentState)
    g.add_node("fetch", fetch)
    g.add_node("structure", structure)
    g.add_edge(START, "fetch")
    g.add_edge("fetch", "structure")
    g.add_edge("structure", END)
    return g.compile()


# ---------- entry point (the A2A executor calls this) ----------
async def run_atlassian_agent(request: str, sections: list[str],
                              sources: list[str] | None = None) -> dict:
    """sources: the Confluence links/ids from the UI. If the A2A executor doesn't
    pass them yet, ATLASSIAN_PARENT_PAGE_ID is used."""
    cache: dict = {}
    ids = page_ids_from(sources)
    async with atlassian_client() as client:
        await allowed_tools(client, CONFLUENCE_TOOLS)
        graph = build_graph(make_tools(client, cache), cache)
        final = await graph.ainvoke({
            "page_ids": ids,
            "sections": sections,
            "steps": 0,
            "findings": [],
        })
    print(f"[atlassian] pages read: {[p['title'] for p in cache.values()]}")
    error = None
    if cache and not final["findings"]:
        error = f"Read {len(cache)} pages but extracted 0 findings (all extractions failed; see agent log)"
    elif not cache:
        error = f"No Confluence pages found for page ids {ids}"
    return AgentOutput(agent=AGENT, model=MODEL, steps=final["steps"],
                       findings=final["findings"], error=error).model_dump()


if __name__ == "__main__":
    out = asyncio.run(run_atlassian_agent(
        "Technical documentation for QuickBite v2.4",
        ["Purpose", "Key Features", "Use Cases and Test Cases", "Tech Stack", "References"]))
    print(f"steps: {out['steps']} | findings: {len(out['findings'])} | error: {out['error']}")
    print(json.dumps(out["findings"][:5], indent=2, ensure_ascii=False))