"""Test every tool on the GitHub MCP server. Start the server first."""
import asyncio

from fastmcp import Client

SERVER = "http://127.0.0.1:8002/mcp"
REPO = "https://github.com/langchain-ai/langgraph"
GIST = "https://gist.github.com/Yash1-23/0388b1b124f13b1afdb21eebe88b01ad"# any public gist works


def show(title: str, value, n: int = 400):
    print(f"\n=== {title} ===")
    print(str(value)[:n])


async def main():
    async with Client(SERVER) as c:
        tools = await c.list_tools()
        show("TOOLS", [t.name for t in tools])

        meta = (await c.call_tool("get_repo_metadata", {"repo_url": REPO})).data
        show("1. get_repo_metadata", meta)

        readme = (await c.call_tool("get_readme", {"repo_url": REPO})).data
        show("2. get_readme (truncated=%s, chars=%d)" % (readme.get("truncated"), len(readme.get("content", ""))),
             readme.get("content"))

        tree = (await c.call_tool("get_file_tree", {"repo_url": REPO})).data
        show("3. get_file_tree: dependency_files", tree.get("dependency_files"))
        show("3. get_file_tree: api_spec_files", tree.get("api_spec_files"))
        show("3. get_file_tree: first 15 entries", tree.get("tree", [])[:15])

        if tree.get("dependency_files"):
            path = tree["dependency_files"][0]
            f = (await c.call_tool("get_file", {"repo_url": REPO, "path": path})).data
            show(f"4. get_file ({path})", f.get("content"))

        gist = (await c.call_tool("get_gist", {"gist_url": GIST})).data
        show("5. get_gist", gist)

        bad = (await c.call_tool("get_file", {"repo_url": REPO, "path": "does/not/exist.txt"})).data
        show("6. error case (should be an error dict, not a crash)", bad)


asyncio.run(main())