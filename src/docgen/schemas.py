"""Shared data contract between agents and orchestrators.

Every agent returns an AgentOutput; Orchestrator 2 reads a list of them.
"""

from pydantic import BaseModel, Field


class Finding(BaseModel):
    section: str = Field(description="Template section this fact belongs to")
    fact: str = Field(description="One specific fact, in your own words")
    source: str = Field(description="Human-readable source: page title, file path, test case title")
    url: str = Field(description="Link to the source (Confluence page, GitHub file, TestRail case, or file path)")
    location: str | None = Field(default=None, description="Optional detail: PDF page number, line range, section")


class Findings(BaseModel):
    findings: list[Finding]


class AgentOutput(BaseModel):
    agent: str                    # "atlassian", "github", "testrail", "jira/figma/loom", "local_files"
    model: str
    steps: int = 0
    findings: list[Finding] = []
    error: str | None = None      # set when the agent failed; findings will be empty