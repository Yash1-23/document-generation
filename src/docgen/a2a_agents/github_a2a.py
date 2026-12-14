"""GitHub agent: A2A server on port 9001.
Receives a task from Orchestrator 1, runs the real LangGraph GitHub agent
(docgen.agents.github_agent), and returns its findings as JSON text."""

import os
import json
import re
import logging
import uvicorn
from starlette.applications import Starlette

from a2a.helpers import new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill

from docgen.agents.github_agent import MODEL,run_github_agent
from docgen.schemas import AgentOutput

PORT = 9001
PUBLIC_URL = os.getenv("PUBLIC_URL",f"http://localhost:{PORT}/")
log = logging.getLogger("github_a2a")

#1. Agent Card: the agent public profile, read by orchestrator1
skill = AgentSkill(
  id = "github_repo_analysis",
  name= "GitHub repo analysis",
  description= "Reads a GitHub repo (README, structure, dependencies) and "
                "returns findings for the requested template sections.",
  tags = ["purpose", "key_features","tech_stack","references"],
  examples=["Analyse https://github.com/org/repo for the tech stack section"],
  
)


agent_card = AgentCard(
  name= "GitHub Agent",
  description="Pulls README, repo structure and tech stack from GitHub.",
  supported_interfaces=[
    AgentInterface(url=PUBLIC_URL,protocol_binding="JSONRPC",protocol_version="1.0")
  ],
  version="0.2.0",
  capabilities=AgentCapabilities(streaming=False),
  default_input_modes=["text"],
  default_output_modes=["text"],
  skills=[skill],
)


# 2. parse the task Ochestrator 1 sent
REPO_RE = re.compile(r"https://github\.com/[\w.-]+/[\w.-]+")
GIST_RE = re.compile(r"https://gist\.github\.com/\S+")


def parse_task(text: str) -> tuple[str | None, list[str] | None, list[str]]:
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        data = None

    if isinstance(data, dict):
        blob = " ".join([data.get("request", ""), *data.get("sources", [])])
        repo = data.get("repo_url") or next(iter(REPO_RE.findall(blob)), None)
        gists = data.get("gist_urls") or GIST_RE.findall(blob)
        return repo, data.get("sections"), gists

    m = REPO_RE.search(text)
    return (m.group(0) if m else None), None, GIST_RE.findall(text)

 
 
 # 3. AgentExecutor: runs the real agent
class GitHubAgentExecutor(AgentExecutor):
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        try:
            repo_url, sections, gist_urls = parse_task(context.get_user_input())
            if not repo_url:
                raise ValueError("No GitHub repo URL found in task")
            log.info("task: repo=%s sections=%s gists=%s", repo_url, sections, gist_urls)
            result = await run_github_agent(repo_url, sections=sections, gist_urls=gist_urls)
            output = AgentOutput.model_validate(result)
        except Exception as e:
            log.exception("github agent failed")
            output = AgentOutput(agent="github", model=MODEL, error=f"{type(e).__name__}: {e}")

        await event_queue.enqueue_event(
            new_text_message(output.model_dump_json(), context_id=context.context_id)
        )
    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("cancel not supported")
      
      
# 4. Wire it up on plain Starlette (a2a-sdk 1.x style)
handler = DefaultRequestHandler(
    agent_executor=GitHubAgentExecutor(),
    task_store=InMemoryTaskStore(),
    agent_card=agent_card,
)

app = Starlette(
    routes=[
        *create_agent_card_routes(agent_card),
        *create_jsonrpc_routes(handler, rpc_url="/"),
    ]
)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(messages)s")
    uvicorn.run(app, host="0.0.0.0", port=PORT)