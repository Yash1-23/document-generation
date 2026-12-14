"""Documents agent as an A2A server on port 9005.
Receives a task from Orchestrator 1, runs the LangGraph documents agent,
and returns its AgentOutput as JSON text."""


import json
import logging
import os

import uvicorn
from starlette.applications import Starlette

from a2a.helpers import new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill

from docgen.agents.document_agent import MODEL, run_documents_agent
from docgen.schemas import AgentOutput


PORT = 9005
PUBLIC_URL = os.getenv("PUBLIC_URL",f"http://localhost:{PORT}/")
log = logging.getLogger("document_a2a")


# 1. Agent card: what Orchestrator 1 discovers
skill = AgentSkill(
    id="uploaded_documents",
    name="Uploaded documents",
    description="Searches uploaded PDF and DOCX files and returns facts for the requested "
                "template sections, each cited with file and page or section.",
    tags=["purpose", "key_features", "architecture", "tech_stack", "documents", "pdf", "docx"],
    examples=['{"request": "Technical documentation for ClaimFlow", '
              '"sections": ["Purpose", "Architecture"], "sources": ["paper.pdf"]}'],
)

agent_card = AgentCard(
    name="Documents Agent",
    description="Pulls facts from uploaded PDF/DOCX files with page-level citations.",
    supported_interfaces=[
        AgentInterface(url=PUBLIC_URL, protocol_binding="JSONRPC", protocol_version="1.0")
    ],
    version="0.1.0",
    capabilities=AgentCapabilities(streaming=False),
    default_input_modes=["text"],
    default_output_modes=["text"],
    skills=[skill],
)


# 2. Executor: parse the task, run the agent, always return a valid AgentOutput
class DocumentsAgentExecutor(AgentExecutor):
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        try:
            task = json.loads(context.get_user_input())
            request, sections = task["request"], task.get("sections")
            sources = task.get("sources") or []
            log.info("task: %s | sections=%s | sources=%s", request, sections, sources)
            result = await run_documents_agent(request, sections, sources)
            output = AgentOutput.model_validate(result)
        except (json.JSONDecodeError, KeyError) as e:
            output = AgentOutput(agent="documents", model=MODEL,
                                 error=f"Bad task: expected JSON with 'request' ({e!r})")
        except Exception as e:
            log.exception("documents agent failed")
            output = AgentOutput(agent="documents", model=MODEL, error=f"{type(e).__name__}: {e!r}")

        await event_queue.enqueue_event(
            new_text_message(output.model_dump_json(), context_id=context.context_id)
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("cancel not supported")
      
      
# 3. Wire it up on Starlette (a2a-sdk 1.x)
handler = DefaultRequestHandler(
    agent_executor=DocumentsAgentExecutor(),
    task_store=InMemoryTaskStore(),
    agent_card=agent_card,
)

app = Starlette(routes=[
    *create_agent_card_routes(agent_card),
    *create_jsonrpc_routes(handler, rpc_url="/"),
])

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    uvicorn.run(app, host="0.0.0.0", port=PORT)