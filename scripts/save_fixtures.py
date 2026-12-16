"""Run each agent once, sequentially, and save its output as a fixed eval input."""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from docgen.agents.jira_agent import run_jira_agent
from docgen.agents.atlassian_agent import run_atlassian_agent
from docgen.agents.github_agent import run_github_agent
from docgen.agents.testrail_agent import run_testrail_agent
from docgen.agents.document_agent import run_documents_agent

SECTIONS = ["Purpose", "Key Features", "Architecture", "Use Cases and Test Cases", "Tech Stack", "References"]

# each sample = one request + the agents that run for it (each sample stays one product)
SAMPLES = {
    "sample1": {
        "request": "Technical documentation for QuickBite v2.4 Release",
        "agents": {
            "atlassian": lambda r: run_atlassian_agent(r, SECTIONS),
            "jira":      lambda r: run_jira_agent(r, SECTIONS),
        },
    },
    "sample2": {
        "request": "Technical documentation for ClaimFlow",
        "agents": {
            "github":   lambda r: run_github_agent("https://github.com/Yash1-23/ClaimFlow", SECTIONS),
            "testrail": lambda r: run_testrail_agent(r, SECTIONS, sources=["ClaimFlow"]),
        },
    },
       "sample3": {
        "request": "Technical documentation for Ragas research paper",
        "agents": {
            "documents": lambda r: run_documents_agent(r, SECTIONS, sources=["/app/data/uploads/sample3_paper.pdf"]),
        },
    },
}

NAME = sys.argv[1] if len(sys.argv) > 1 else "sample1"
if NAME not in SAMPLES:
    sys.exit(f"unknown sample '{NAME}'. Choose from: {', '.join(SAMPLES)}")
REQUEST = SAMPLES[NAME]["request"]
AGENTS = SAMPLES[NAME]["agents"]
OUT = Path(f"evals/fixtures/{NAME}")


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, run in AGENTS.items():
        path = OUT / f"{name}.json"
        if path.exists():
            print(f"skip {name} (already saved)")
            continue
        print(f"running {name}...")
        try:
            result = await run(REQUEST)
        except Exception as e:
            print(f"  {name} FAILED: {type(e).__name__}: {e}")
            continue

        # ↓ NEW: don't save a failed or empty result
        if result.get("error") or not result.get("findings"):
            print(f"  {name} NOT saved: error={result.get('error')}, findings={len(result.get('findings', []))}")
            continue
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        # ↑ this replaces your old write_text line

        print(f"  {name}: {len(result.get('findings', []))} findings, error={result.get('error')}")
        await asyncio.sleep(5)


asyncio.run(main())