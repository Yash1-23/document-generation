import asyncio
import logging
import os

import httpx2
from dotenv import load_dotenv
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from mcp.shared.exceptions import MCPError
from docgen.mcp_clients.atlassian_mcp_server import atlassian_client, allowed_tools, CLOUD_ID


async def main():
  async with atlassian_client() as c:
    tools = await allowed_tools(c)
    print("cloud:",CLOUD_ID)
    for t in tools:
      
      print("-", t.name, "| params:", list(t.input_schema.get("properties",{}).keys()))
asyncio.run(main())