"""Atlassian agent as an A2A server on port 9002."""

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

from docgen.agents.atlassian_agent import MODEL, run_atlassian_agent
from docgen.schemas import AgentOutput

PORT = 9002
PUBLIC_URL = os.getenv("PUBLIC_URL",f"http://localhost:{PORT}/")
log = logging.getLogger("atlassian_a2a")



# 1. Agent card : What orchestrator 1 discovers
skill = AgentSkill(
  id ="confluence_facts",
  name="confluence facts",
  description="Searches and reads Confluence pages through the official Atlassian MCP server"
              "and returns cited facts for the requested template sections.",
  tags =["purpose","key_features", "use_cases","tech_stack","references","confluence"],
  examples = ['{"request": "Technical documentation for QuickBite", "sections":["Tech stack"]}'],
)

agent_card = AgentCard(
  name= "Atlassian Agent",
  description = "Finds facts in Confluence for template sections, with page citations.",
  supported_interfaces=[
    AgentInterface(url=PUBLIC_URL,protocol_binding="JSONRPC",protocol_version="1.0")
  ],
  version="0.1.0",
  capabilities=AgentCapabilities(streaming=False),
  default_input_modes=["text"],
  default_output_modes=["text"],
  skills =[skill],
)



# 2. Executor parse the task run the langgraph agent, return Agent output as JSON
class AtlassianAgentExecutor(AgentExecutor):
  async def execute(self, context:RequestContext, event_queue:EventQueue)->None:
    try:
      task = json.loads(context.get_user_input())
      request, sections = task["request"], task["sections"]
      log.info("task received: %s | sections=%s", request, sections)
      result = await run_atlassian_agent(request, sections)
      output = AgentOutput.model_validate(result)
    except (json.JSONDecodeError,KeyError) as e:
      output = AgentOutput(agent="atlassian", model=MODEL,error=f"Bad task: excepted JSON with 'request' and 'sections' ({e})")
    
    except Exception as e:
      log.exception("agent failed")
      output= AgentOutput(agent="atlassian", model=MODEL,error=f"{type(e).__name__}:{e}")
      
    await event_queue.enqueue_event(
      new_text_message(output.model_dump_json(),context_id=context.context_id)
      
    )
  async def cancel(self, context:RequestContext, event_queue:EventQueue)->None:
    raise NotImplementedError("cancel not supported")
  
  
  
#3. wire it up starlette a2a-sdk
handler = DefaultRequestHandler(
  agent_executor= AtlassianAgentExecutor(),
  task_store=InMemoryTaskStore(),
  agent_card=agent_card,
)

app = Starlette(routes=[
  *create_agent_card_routes(agent_card),
  *create_jsonrpc_routes(handler, rpc_url="/"),
])
 
 
 
if __name__=="__main__":
  logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
  uvicorn.run(app, host="0.0.0.0",port=PORT)  
