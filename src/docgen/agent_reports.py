"""Per-agent findings reports: one Markdown file per agent, built from its findings in code (no LLM)."""

from pathlib import Path

AGENT_TITLES = {
  "atlassian": "Confluence",
  "github": "GitHub",
  "testrail":"TestRail",
  "documents": "Uploaded Documents",
  "jira": "jira",
}

def short_error(err: str | None, limit: int = 140) -> str:
    """First line of an error message, cut to `limit` characters.
    Used in reports and the document footer; the full error stays in the console log."""
    if not err:
        return ""
    first = err.splitlines()[0]
    return first if len(first) <= limit else first[:limit] + "…"



def render_agent_report(output:dict, request:str, generated:str)->str:
  """Render one agent's AgentOutput dict as Markdown: status, then findings grouped by section,
    each with its source and link. Failed agents get a report that shows the error."""
    
  agent = output["agent"]
  title = AGENT_TITLES.get(agent, agent)
  
  lines = [
    f"# {title} findings",
        "",
        f"**Request:** {request}  ",
        f"**Generated:** {generated}  ",
        f"**Model:** {output.get('model')}  ",
        f"**Tool calls:** {output.get('steps', 0)}  ",
        f"**Findings:** {len(output.get('findings') or [])}",
        "",
  ]
  if output.get("error"):
    lines += ["## Status","", f"Failed: '{output['error'][:300]}'",""]
    return "\n".join(lines)
  # Group findings by template section, keeping the order the agent returned them in.
  by_section: dict[str, list[dict]] ={}
  for f in output.get("findings") or []:
    by_section.setdefault(f["section"],[]).append(f)
    
  
  if not by_section:
    lines += ["No findings.",""]
  for section, findings in by_section.items():
    lines += [f"## {section}",""]
    for f in findings:
      where = f"({f['location']})" if f.get("location") else ""
      lines.append(f"- {f['fact']} \n  Source: [{f['source']}{where}]({f['url']})")
    
    lines.append("")
  return "\n".join(lines)


def write_agent_reports(outputs: list[dict], combined_path: str | Path,
                        request: str, generated: str) -> list[Path]:
    """Write one report per agent next to the combined document:
    <combined name>_<agent>.md. Returns the paths written."""
    combined_path = Path(combined_path)
    paths = []
    for out in outputs:
        path = combined_path.with_name(f"{combined_path.stem}_{out['agent']}.md")
        path.write_text(render_agent_report(out, request, generated), encoding="utf-8")
        paths.append(path)
    return paths
    
    