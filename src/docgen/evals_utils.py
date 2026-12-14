"""Helpers for capturing agent eval fixtures (context + findings) for promptfoo."""

from pathlib import Path

FIXTURE_DIR = Path("evals/fixtures/agents")


def dump_fixture(agent_name: str, context: str, findings: list[dict]) -> None:
    """Write what an agent read (context.txt) and what it concluded (findings.txt)."""
    out = FIXTURE_DIR / agent_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "context.txt").write_text(context, encoding="utf-8")
    lines = [f"- [{f['section']}] {f['fact']} (source: {f['source']})" for f in findings]
    (out / "findings.txt").write_text("\n".join(lines), encoding="utf-8")
