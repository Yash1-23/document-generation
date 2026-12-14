"""TestRail MCP server (FastMCP,HTTP on port 8003)

Read-only tools over the TestRail API v2 for the TestRail research agent:
  list_projects  -> find the project id
  list_test_cases -> compact list (id, title, section, priority, refs, url)
  get_test_case  -> full case: preconditions, steps, expected results

"""


import os

import httpx
from dotenv import load_dotenv
from fastmcp import FastMCP

load_dotenv()

BASE = os.environ["TESTRAIL_URL"].rstrip("/")
API = f"{BASE}/index.php?/api/v2"
AUTH = (os.environ["TESTRAIL_USER"], os.environ["TESTRAIL_API_KEY"])
PORT = 8003

mcp = FastMCP("testrail")


async def _get(endpoint: str) -> dict | list:
    """GET one API v2 endpoint, e.g. 'get_case/12'. Raises with TestRail's own error text."""
    async with httpx.AsyncClient(auth=AUTH, timeout=30,
                                 headers={"Content-Type": "application/json"}) as c:
        r = await c.get(f"{API}/{endpoint}")
    if r.status_code != 200:
        raise RuntimeError(f"TestRail {r.status_code} on {endpoint}: {r.text[:200]}")
    return r.json()


async def _get_all(endpoint: str, key: str, max_items: int) -> list[dict]:
    """Follow TestRail pagination. Newer versions return {key: [...], '_links': {'next': ...}};
    older versions return a plain list."""
    items: list[dict] = []
    offset = 0
    while len(items) < max_items:
        # the URL already contains '?' (index.php?/api/v2/...), so extra params always use '&'
        data = await _get(f"{endpoint}&limit=250&offset={offset}")
        if isinstance(data, list):           # old API: no pagination
            return data[:max_items]
        page = data.get(key, [])
        items += page
        if not data.get("_links", {}).get("next") or not page:
            break
        offset += len(page)
    return items[:max_items]


def _case_url(case_id: int) -> str:
    return f"{BASE}/index.php?/cases/view/{case_id}"


@mcp.tool
async def list_projects() -> list[dict]:
    """List TestRail projects: id, name, suite_mode (1 = single suite, 3 = multiple suites)."""
    projects = await _get_all("get_projects", "projects", 100)
    return [{"id": p["id"], "name": p["name"], "suite_mode": p.get("suite_mode"),
             "url": p.get("url")} for p in projects]


@mcp.tool
async def list_test_cases(project_id: int, suite_id: int | None = None,
                          max_cases: int = 50) -> list[dict]:
    """List test cases in a project (compact). For multi-suite projects pass suite_id.
    Returns id, title, section, priority_id, refs and the case URL to cite."""
    endpoint = f"get_cases/{project_id}" + (f"&suite_id={suite_id}" if suite_id else "")
    cases = await _get_all(endpoint, "cases", max_cases)

    sec_endpoint = f"get_sections/{project_id}" + (f"&suite_id={suite_id}" if suite_id else "")
    sections = {s["id"]: s["name"] for s in await _get_all(sec_endpoint, "sections", 500)}

    return [{"id": c["id"], "title": c["title"],
             "section": sections.get(c.get("section_id"), ""),
             "priority_id": c.get("priority_id"), "refs": c.get("refs"),
             "url": _case_url(c["id"])} for c in cases]


@mcp.tool
async def get_test_case(case_id: int) -> dict:
    """Full test case: preconditions, steps with expected results, priority, refs, URL to cite."""
    c = await _get(f"get_case/{case_id}")
    steps = c.get("custom_steps_separated") or []
    return {
        "id": c["id"],
        "title": c["title"],
        "preconditions": c.get("custom_preconds"),
        "steps": [{"step": s.get("content"), "expected": s.get("expected")} for s in steps]
                 or c.get("custom_steps"),          # text-template cases keep steps as one field
        "expected": c.get("custom_expected"),
        "priority_id": c.get("priority_id"),
        "type_id": c.get("type_id"),
        "refs": c.get("refs"),
        "url": _case_url(c["id"]),
    }


if __name__ == "__main__":
    mcp.run(transport="http", host="0.0.0.0", port=PORT)