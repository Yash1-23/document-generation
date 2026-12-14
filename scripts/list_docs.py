import asyncio
from fastmcp import Client

async def main():
    async with Client("http://127.0.0.1:8005/mcp") as c:
        res = await c.call_tool("list_documents", {})
        print(res)

asyncio.run(main())