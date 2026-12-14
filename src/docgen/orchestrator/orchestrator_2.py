"""Orchestrator 2: turns all agents' findings into the final template document.

Graph: START -> index_sources -> write_sections -> assemble -> END
"""

import asyncio
import os
from datetime import datetime, timezone, timedelta
from typing import TypedDict
from pathlib import Path
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from docgen.agent_reports import short_error
from docgen.llm import get_structured, model_for
from docgen.schemas import AgentOutput

MAX_CONCURRENCY = int(os.getenv("WRITER_CONCURRENCY", "1"))
IST= timezone(timedelta(hours=5, minutes=30),"IST")


def now_ist() -> str:
    """Current time in IST as 'YYYY-MM-DD HH:MM IST'. Used in the footer and the agent reports,
    so both show the same timestamp format."""
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")

class SectionDraft(BaseModel):
    text: str = Field(description="Section text in markdown, with [n] citations after facts")
    conflicts: list[str] = Field(default_factory=list,
                                 description="Facts that disagree between sources, with both citations")


class O2State(TypedDict):
    request: str
    sections: list[str]
    findings: list[dict]
    agent_runs: list[dict]
    refs: dict[str, dict]
    drafts: dict[str, dict]
    document: str


WRITE = (Path(__file__).resolve().parent.parent / "prompts"/"section_writer.txt").read_text(encoding="utf-8")


def build_orchestrator2():
    writer = get_structured("writer", SectionDraft)

    # 1. number every unique source
    def index_sources(state: O2State) -> dict:
        refs: dict[str, dict] = {}
        for f in state["findings"]:
            key = f"{f['url']}#{f.get('location') or ''}"
            if key not in refs:
                label = f["source"] + (f" ({f['location']})" if f.get("location") else "")
                refs[key] = {"n": len(refs) + 1, "source": label, "url": f["url"]}
            f["ref"] = refs[key]["n"]
        return {"refs": refs, "findings": state["findings"]}

    # 2. write one section from its findings only
    async def write_one(state: O2State, section: str) -> dict:
        if section.strip().lower() == "references":
            refs = sorted(state["refs"].values(), key=lambda r: r["n"])
            return {"text": "\n".join(f"- [{r['n']}] [{r['source']}]({r['url']})" for r in refs)
                    or "_No sources._", "conflicts": []}
        facts = [f for f in state["findings"] if f["section"].strip().lower() == section.strip().lower()]
        if not facts:
            return {"text": "_No information found in the provided sources._", "conflicts": []}

        grouped: dict[str, set[int]] = {}
        for f in facts:
            grouped.setdefault(f["fact"].strip(), set()).add(f["ref"])
        lines = "\n".join(f"- {fact} " + "".join(f"[{n}]" for n in sorted(ns))
                          for fact, ns in grouped.items())

        prompt = (WRITE.replace("{{section}}", section)
                        .replace("{{request}}",state["request"])
                        .replace("{{facts}}",lines))
        
        for attempt in range(3):
            try:
                return (await writer.ainvoke(prompt)).model_dump()
            except Exception as e:
                print(f"[orchestrator-2] writing '{section}' failed (attempt {attempt + 1}): "
                      f"{type(e).__name__}: {str(e)[:150]}")
                await asyncio.sleep(15)
        # last resort: keep the facts instead of losing the section
        return {"text": "_Section could not be written by the LLM; raw facts:_\n\n" + lines,
                "conflicts": []}

    async def write_sections(state: O2State) -> dict:
        sem = asyncio.Semaphore(MAX_CONCURRENCY)

        async def limited(section):
            async with sem:
                return section, await write_one(state, section)

        results = await asyncio.gather(*[limited(s) for s in state["sections"]])
        return {"drafts": dict(results)}

    # 3. build the final markdown
    def assemble(state: O2State) -> dict:
        """Build the final markdown: title, numbered sections, conflicts, and the footer.
        Sources are listed only in the template's References section (no duplicate list)."""
        out = [f"# {state['request']}", ""]

        for i, section in enumerate(state["sections"], 1):
            out += [f"## {i}. {section}", "", state["drafts"][section]["text"], ""]

        conflicts = [c for d in state["drafts"].values() for c in d["conflicts"]]
        if conflicts:
            out += ["## Source conflicts", "", *[f"- ⚠️ {c}" for c in conflicts], ""]

        # Template has no References section -> add one, so citations always resolve.
        if not any(s.strip().lower() == "references" for s in state["sections"]):
            out += ["## References", ""]
            out += [f"- [{r['n']}] [{r['source']}]({r['url']})"
                    for r in sorted(state["refs"].values(), key=lambda r: r["n"])]
            out.append("")

        out += ["---", "### How this document was generated", "",
                f"- Generated: {now_ist()}",
                f"- Writer: orchestrator-2 ({model_for('writer')})"]
        for a in state["agent_runs"]:
            if a["error"]:
                out.append(f"- Agent: {a['agent']} ❌ failed: {short_error(a['error'])}")
            else:
                out.append(f"- Agent: {a['agent']} ({a['model']}, {a['steps']} steps, "
                           f"{a['findings']} findings)")
        return {"document": "\n".join(out)}


    g = StateGraph(O2State)
    g.add_node("index_sources", index_sources)
    g.add_node("write_sections", write_sections)
    g.add_node("assemble", assemble)
    g.add_edge(START, "index_sources")
    g.add_edge("index_sources", "write_sections")
    g.add_edge("write_sections", "assemble")
    g.add_edge("assemble", END)
    return g.compile()


async def run_orchestrator2(request: str, sections: list[str], agent_outputs: list[dict]) -> str:
    outputs = [AgentOutput.model_validate(o) for o in agent_outputs]
    findings = [{**f.model_dump(), "agent": o.agent} for o in outputs for f in o.findings]
    runs = [{"agent": o.agent, "model": o.model, "steps": o.steps,
             "findings": len(o.findings), "error": o.error} for o in outputs]

    graph = build_orchestrator2()
    final = await graph.ainvoke({
        "request": request, "sections": sections, "findings": findings,
        "agent_runs": runs, "refs": {}, "drafts": {}, "document": "",
    })
    return final["document"]  