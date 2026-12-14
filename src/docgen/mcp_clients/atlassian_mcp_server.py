"""Connection to Atlassian official MCP server.

Quirks handled here so agents never see them:
- auth must go through httpx2.BasicAuth (a manual Authorization header gets dropped -> 401)
- mode="legacy" skips the server/discover probe Atlassian doesn't support
- only an allowlist of read tools is exposed to the LLM (server has 255)


"""

import os
import asyncio
import json
import httpx2
from dotenv import load_dotenv
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
import mcp

load_dotenv()

URL = "https://mcp.atlassian.com/v2/mcp"
CLOUD_ID = os.environ["ATLASSIAN_BASE_URL"].removeprefix("https://").rstrip("/")
# One allowlist per agent -> agents can't wander into each other's tools
CONFLUENCE_TOOLS = {"searchConfluence", "getConfluenceContent"}
JIRA_TOOLS = {"searchJiraIssuesUsingJql", "getJiraIssue"}


def atlassian_client() -> Client:
  auth = httpx2.BasicAuth(os.environ["ATLASSIAN_EMAIL"], os.environ["ATLASSIAN_API_TOKEN"])
  return Client(StreamableHttpTransport(URL,auth=auth), 
                mode="legacy",
                timeout=120,  # each tool call fails after 2 min instead of hanging
                init_timeout=30,
                )


async def allowed_tools(client:Client,names:set[str]) ->list:
  """" Return only the MCP tools the agent is allowed to see."""
  tools = await client.list_tools()
  print(f"[atlassian] server returned {len(tools)} tools: {[t.name for t in tools][:15]}")
  found = [t for t in tools if t.name in names]
  missing = names - {t.name for t in found}
  if missing:
    raise RuntimeError(f"Atlassian MCP is missing excepted tools: {missing}")
  return found
  

if __name__ == "__main__":
    # Connection check only. This file is a client; there is no local server to start.
    import asyncio

    async def _check():
        async with atlassian_client() as c:
          for label, names in [("confluence",CONFLUENCE_TOOLS), ("jira",JIRA_TOOLS)]:
            tools = await allowed_tools(c,names)
            print(f"connected, tools: {[t.name for t in tools]}")

    asyncio.run(_check())