"""Template loading and validation."""

from pathlib import Path

import yaml

VALID_AGENTS = {"atlassian", "github", "testrail", "documents","jira"}
REQUIRED_FIELDS = {"id", "name", "instruction", "agents"}


def load_template(path: str | Path = "config/template.yaml") -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Template not found: {path}")

    with path.open(encoding="utf-8") as f:
        template = yaml.safe_load(f)

    sections = template.get("sections")
    if not sections:
        raise ValueError("Template has no 'sections'")

    seen_ids = set()
    for section in sections:
        missing = REQUIRED_FIELDS - section.keys()
        if missing:
            raise ValueError(f"Section {section.get('id', '?')} is missing: {missing}")

        if section["id"] in seen_ids:
            raise ValueError(f"Duplicate section id: {section['id']}")
        seen_ids.add(section["id"])

        unknown = set(section["agents"]) - VALID_AGENTS
        if unknown:
            raise ValueError(f"Section {section['id']} has unknown agents: {unknown}")

    return template


def section_by_agent(template: dict) -> dict[str, list[dict]]:
    tasks = {agent: [] for agent in VALID_AGENTS}
    for section in template["sections"]:
        for agent in section["agents"]:
            tasks[agent].append({"id": section["id"], "name": section["name"]})
    return tasks