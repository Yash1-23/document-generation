"""TestRail agent as an A2A
Receives a task from Orchestrator 1, runs the LangGraph TestRail agent,
and returns its AgentOutput as JSON text.
"""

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

from docgen.agents.testrail_agent import MODEL, run_testrail_agent
from docgen.schemas import AgentOutput

PORT = 9003
PUBLIC_URL = os.getenv("PUBLIC_URL", f"http://localhost:{PORT}/")
log = logging.getLogger("testrail_a2a")

#1. Agent card: What orchrestrator 1 dicovers
skill = AgentSkill(
  id="testrail_test_cases",
  name="TestRail test cases",
  description="Finds the product's TestRail project and returns its test cases"
              "(preconditions, steps, expected results) for the requested template sections.",
  tags = ["use_cases", "test_cases","key_features","testrail"],
  examples=['{"request": "Technical documentation for ClaimFlow", "sections": ["Use Cases and Test Cases"], "sources": ["ClaimFlow"]}'],
  
)


agent_card = AgentCard(
  name="TestRail Agent",
  description="Pulls test cases from TestRail with case-level citations.",
  supported_interfaces=[
    AgentInterface(url=PUBLIC_URL, protocol_binding="JSONRPC",protocol_version="1.0")
    
  ],
  version = "0.1.0",
  capabilities=AgentCapabilities(streaming=False),
  default_input_modes=["text"],
  default_output_modes=["text"],
  skills=[skill],
)



#2. Executor parse the task , run the agent always return a valid AgentOutput
class TestRailAgentExecutor(AgentExecutor):
  async def execute(self,context:RequestContext, event_queue:EventQueue)->None:
    try:
      task = json.loads(context.get_user_input())
      request, sections= task["request"],task.get("sections")
      sources = task.get("sources") or []
      log.info("task: %s | sections=%s | source=%s", request, sections, sources)
      result = await run_testrail_agent(request,sections,sources)
      output = AgentOutput.model_validate(result)
    except (json.JSONDecodeError,KeyError) as e:
      output = AgentOutput(agent="testrail",model=MODEL,error=f"Bad task: expected JSON with 'request' ({e!r})")
    
    except Exception as e:
      log.exception("testrail agent failed")
      output = AgentOutput(agent="testrail", model=MODEL, error=f"{type(e).__name__}: {e!r}")
      
    
    await event_queue.enqueue_event(
      new_text_message(output.model_dump_json(), context_id=context.context_id)
    )
    
  async def cancel(self, context: RequestContext,event_queue:EventQueue)->None:
    raise NotImplementedError("cancel not supported")
  
  
  

#3 wire it up to starlette
handler = DefaultRequestHandler(
  agent_executor=TestRailAgentExecutor(),
  task_store=InMemoryTaskStore(),
  agent_card = agent_card,
)


app = Starlette(routes=[
  *create_agent_card_routes(agent_card),
  *create_jsonrpc_routes(handler,rpc_url="/"),
])



if __name__ == "__main__":
  logging.basicConfig(level=logging.INFO,format="%(name)s: %(message)s")
  uvicorn.run(app, host="0.0.0.0",port=PORT)