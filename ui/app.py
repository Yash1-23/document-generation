"""Streamlit front end for the document generator.

Streamlit is only the UI. All agents run as separate A2A servers (start them first);
Orchestrator 1 calls them in parallel. Streamlit never opens data/qdrant itself.

Each run saves:
  output/<name>_<time>.md            combined document (writer)
  output/<name>_<time>_<agent>.md    one findings report per agent (built in code, no LLM)

Run from the project root:  uv run streamlit run ui/app.py
"""

import asyncio
import inspect
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import streamlit as st

from docgen.agent_reports import AGENT_TITLES, write_agent_reports
from docgen.orchestrator.orchestrator_1 import generate_document
from docgen.orchestrator.orchestrator_2 import now_ist

IST = timezone(timedelta(hours=5, minutes=30), "IST")
UPLOAD_DIR = Path("data/uploads")
OUTPUT_DIR = Path("output")

# A2A servers (must match Orchestrator 1's registry).
# URLs come from env so the same code works locally (localhost) and in Docker (service names).
AGENTS = {
    "github":    ("GitHub",     os.getenv("GITHUB_A2A_URL",    "http://localhost:9001")),
    "atlassian": ("Confluence", os.getenv("ATLASSIAN_A2A_URL", "http://localhost:9002")),
    "testrail":  ("TestRail",   os.getenv("TESTRAIL_A2A_URL",  "http://localhost:9003")),
    "jira":      ("Jira",       os.getenv("JIRA_A2A_URL",      "http://localhost:9004")),
    "documents": ("Documents",  os.getenv("DOCUMENTS_A2A_URL", "http://localhost:9005")),
}
TESTRAIL_MCP_URL = os.getenv("TESTRAIL_MCP_URL", "http://127.0.0.1:8003/mcp")

st.set_page_config(page_title="Document Generator", page_icon="📄", layout="wide")


# ---------- helpers ----------

@st.cache_data(ttl=15)
def agent_health() -> dict[str, bool]:
    """An agent is up if its A2A card answers."""
    status = {}
    for key, (_, url) in AGENTS.items():
        try:
            r = httpx.get(f"{url}/.well-known/agent-card.json", timeout=2)
            status[key] = r.status_code == 200
        except httpx.HTTPError:
            status[key] = False
    return status


@st.cache_data(ttl=300)
def testrail_projects() -> list[str]:
    """Project names for the dropdown, straight from the TestRail MCP server."""
    try:
        from docgen.agents.github_agent import load_mcp_tools
        from docgen.agents.testrail_agent import _as_projects

        async def fetch():
            tools = await load_mcp_tools(TESTRAIL_MCP_URL)
            tool = next(t for t in tools if t.name == "list_projects")
            return [p["name"] for p in _as_projects(await tool.ainvoke({}))]

        return [n for n in asyncio.run(fetch()) if n.lower() != "sample project"]
    except Exception:
        return []


def _norm(s: str) -> str:
    """Lowercase and keep only letters and digits, for loose name matching."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def guess_project(repo_url: str, projects: list[str]) -> int:
    """Preselect the TestRail project whose name matches the repo name."""
    repo = _norm(repo_url.rstrip("/").split("/")[-1]) if repo_url else ""
    for i, p in enumerate(projects):
        if repo and (repo in _norm(p) or _norm(p) in repo):
            return i + 1          # +1: index 0 is "(none)"
    return 0


def save_uploads(files) -> list[str]:
    """Save uploaded files to data/uploads so the documents agent can read them."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for f in files:
        (UPLOAD_DIR / f.name).write_bytes(f.getvalue())
    return [f.name for f in files]


def output_path(request: str) -> Path:
    """Path for the combined document: output/<name>_<YYYYMMDD_HHMM>.md."""
    name = re.sub(r"[^A-Za-z0-9]+", "_", request.removeprefix("Technical documentation for ")).strip("_")
    stamp = datetime.now(IST).strftime("%Y%m%d_%H%M")
    OUTPUT_DIR.mkdir(exist_ok=True)
    return OUTPUT_DIR / f"{name or 'document'}_{stamp}.md"


def as_agent_output(agent: str, out: dict | None) -> dict:
    """Make sure every agent result has the full AgentOutput shape, even a failure
    that only carries an error. The per-agent reports need agent/model/steps/findings/error."""
    out = dict(out or {})
    out.setdefault("agent", agent)
    out.setdefault("model", None)
    out.setdefault("steps", 0)
    out.setdefault("findings", [])
    out.setdefault("error", None)
    return out


def collect_agent_outputs(result, from_events: dict[str, dict], agents: list[str]) -> list[dict]:
    """Get each agent's result for the reports.
    1. If Orchestrator 1 returns them in its result dict, use those.
    2. Otherwise use what the live events delivered.
    Agents that never reported get a 'no result' entry, so every agent still gets a file."""
    if isinstance(result, dict):
        for key in ("agent_outputs", "outputs", "results"):
            if isinstance(result.get(key), list) and result[key]:
                return [as_agent_output(o.get("agent", "?"), o) for o in result[key]]
    outputs = []
    for a in agents:
        if a in from_events:
            outputs.append(as_agent_output(a, from_events[a]))
        else:
            outputs.append(as_agent_output(a, {"error": "No result received from this agent"}))
    return outputs


# ---------- sidebar: server status ----------

with st.sidebar:
    st.header("Agents")
    health = agent_health()
    for key, (label, url) in AGENTS.items():
        st.write(f"{'🟢' if health[key] else '🔴'} **{label}** — `{url.split(':')[-1]}`")
    if st.button("Recheck"):
        agent_health.clear()
        testrail_projects.clear()
        st.rerun()
    if not all(health.values()):
        st.caption("Red agents are not running. Start them before generating, "
                   "or leave their inputs empty.")


# ---------- inputs ----------

st.title("📄 Document Generator")
request = st.text_input("What document?", "Technical documentation for QuickBite v2.4")

col1, col2 = st.columns(2)
with col1:
    repo = st.text_input("GitHub repo URL",
                         value=os.getenv("GITHUB_DEFAULT_REPO", ""),
                         placeholder="https://github.com/user/repo")
    projects = testrail_projects()
    choice = st.selectbox("TestRail project", ["(none)"] + projects,
                          index=guess_project(repo, projects),
                          help="Loaded from TestRail. Preselected from the repo name if one matches.")
with col2:
    atlassian = st.text_input("Confluence (links or keys, comma-separated)",
                              value=os.getenv("CONFLUENCE_DEFAULT_PAGES", ""),
                              placeholder="https://yourname.atlassian.net/wiki/spaces/CF, CF")
    jira = st.text_input("Jira project key",
                         value=os.getenv("JIRA_DEFAULT_KEY", ""),
                         placeholder="KAN",
                         help="The Jira agent runs the JQL from JIRA_JQL in .env; "
                              "filling this in turns the Jira agent on.")
    files = st.file_uploader("Documents (PDF, DOCX)", type=["pdf", "docx"],
                             accept_multiple_files=True)

sources: dict[str, list[str]] = {}
if repo.strip():
    sources["github"] = [repo.strip()]
if choice != "(none)":
    sources["testrail"] = [choice]
if atlassian.strip():
    sources["atlassian"] = [s.strip() for s in atlassian.split(",") if s.strip()]
if jira.strip():
    sources["jira"] = [jira.strip()]
if files:
    sources["documents"] = [f.name for f in files]

agents = list(sources)
down = [AGENTS[a][0] for a in agents if not health.get(a)]
if agents:
    st.caption("Will run in parallel: " + ", ".join(AGENTS[a][0] for a in agents))
if down:
    st.warning(f"Not running: {', '.join(down)}. They will fail; start them or clear their inputs.")


# ---------- run ----------

if st.button("Generate", type="primary", disabled=not agents):
    if files:
        save_uploads(files)

    boxes = {a: st.status(f"{AGENTS[a][0]}: queued", state="running") for a in agents}
    writer_box = st.status("Writer: waiting for agents", state="running")
    agent_results: dict[str, dict] = {}       # filled by on_event, used for the per-agent reports

    def on_event(agent: str, state: str, out: dict | None):
        """Live progress from Orchestrator 1. Also keeps each agent's final result."""
        if agent == "writer":
            writer_box.update(label="Writer: writing sections...", state="running")
            return
        if state != "running":
            agent_results[agent] = out or {}
        box = boxes.get(agent)
        if box is None:
            return
        label = AGENTS.get(agent, (agent,))[0]
        if state == "running":
            box.update(label=f"{label}: working...", state="running")
        elif state == "done":
            box.update(label=f"{label}: {len((out or {}).get('findings', []))} findings", state="complete")
        else:
            err = (out or {}).get("error") or "failed"
            box.update(label=f"{label}: failed — {str(err)[:100]}", state="error")

    kwargs = {"sources": sources, "agents": agents}
    supports_events = "on_event" in inspect.signature(generate_document).parameters
    if supports_events:
        kwargs["on_event"] = on_event

    started = datetime.now(IST)
    try:
        with st.spinner("Agents are working in parallel..."):
            result = asyncio.run(generate_document(request, **kwargs))
    except Exception as e:
        for b in [*boxes.values(), writer_box]:
            b.update(state="error")
        st.error(f"Generation failed: {type(e).__name__}: {e}")
        st.stop()

    secs = (datetime.now(IST) - started).total_seconds()
    if not supports_events:   # no live events: mark everything from the final result
        for a, b in boxes.items():
            b.update(label=f"{AGENTS[a][0]}: finished (see document footer for findings)",
                     state="complete")
    writer_box.update(label=f"Writer: done in {secs:.0f}s", state="complete")

    # 1. combined document
    doc = result["document"] if isinstance(result, dict) else str(result)
    path = output_path(request)
    path.write_text(doc, encoding="utf-8")

    # 2. one findings report per agent, next to the combined document
    agent_outputs = collect_agent_outputs(result, agent_results, agents)
    report_paths = write_agent_reports(agent_outputs, path, request, now_ist())

    st.session_state["doc"], st.session_state["path"] = doc, str(path)
    st.session_state["reports"] = [str(p) for p in report_paths]


# ---------- result (kept across reruns, e.g. when Download is clicked) ----------

if "doc" in st.session_state:
    st.divider()
    report_paths = [Path(p) for p in st.session_state.get("reports", [])]

    c1, c2 = st.columns([3, 1])
    c1.success(f"Saved to {st.session_state['path']}"
               + (f" + {len(report_paths)} agent reports" if report_paths else ""))
    c2.download_button("Download .md", st.session_state["doc"],
                       file_name=Path(st.session_state["path"]).name, mime="text/markdown")

    # One tab for the combined document, one per agent report, one for the raw markdown.
    agent_names = [p.stem.rsplit("_", 1)[-1] for p in report_paths]
    labels = ["Document"] + [AGENT_TITLES.get(a, a) for a in agent_names] + ["Markdown"]
    tabs = st.tabs(labels)

    tabs[0].markdown(st.session_state["doc"])
    for tab, p in zip(tabs[1:-1], report_paths):
        with tab:
            text = p.read_text(encoding="utf-8") if p.exists() else "_Report file not found._"
            st.download_button(f"Download {p.name}", text, file_name=p.name,
                               mime="text/markdown", key=f"dl_{p.name}")
            st.markdown(text)
    tabs[-1].code(st.session_state["doc"], language="markdown")