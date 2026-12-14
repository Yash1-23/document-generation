"""Quick check: can we get a Jira search back from Atlassian MCP, and how fast?"""
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Change this import to wherever your Atlassian MCP file lives
from docgen.mcp_clients.atlassian_mcp_server import atlassian_client, CLOUD_ID

PROJECT_KEY = "KAN"  # your Jira project key


async def main():
    async with atlassian_client() as c:
        t = time.time()
        try:
            r = await c.call_tool(
                "searchJiraIssuesUsingJql",
                {
                    "cloudId": CLOUD_ID,
                    "jql": f"project = {PROJECT_KEY} ORDER BY updated DESC",
                    "maxResults": 10,
                    "fields": ["summary", "status", "issuetype"],
                },
                timeout=45,
            )
            print(f"JIRA OK in {time.time() - t:.1f}s")
            print(str(r)[:800])
        except Exception as e:
            print(f"JIRA FAILED after {time.time() - t:.1f}s: {type(e).__name__}: {e}")


asyncio.run(main())