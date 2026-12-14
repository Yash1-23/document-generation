"""Documents MCP server (FastMCP, streamable HTTP on :8005/mcp).

Tools the documents agent uses:
    list_documents   -> indexes any new uploads first, then lists what's searchable
    search_documents -> semantic search over chunks (optionally one file)
    read_pages       -> full text of up to 2 PDF pages

Indexing is incremental and runs inside list_documents, so files uploaded
after the server started are picked up on the next agent run.
"""

import asyncio
import os

from fastmcp import FastMCP

# change this import if your indexer module has a different name
from docgen.ingestion.index import embed, index_folder, list_documents as _list_docs
from docgen.ingestion.index import read_pages as _read_pages
from docgen.ingestion.index import search as _search

HOST = os.getenv("DOCUMENTS_MCP_HOST", "0.0.0.0")   # 0.0.0.0 so other containers can reach it
PORT = int(os.getenv("DOCUMENTS_MCP_PORT", "8005"))

mcp = FastMCP("documents")
_index_lock = asyncio.Lock()          # two agent runs must not index the same files at once


@mcp.tool
async def list_documents() -> dict:
    """List the uploaded documents (PDF, DOCX) available for search.
    Call this first. New uploads are indexed automatically before listing.
    Returns each document's file name, url, page count (PDF) and chunk count."""
    try:
        async with _index_lock:
            stats = await asyncio.to_thread(index_folder)
        docs = await asyncio.to_thread(_list_docs)
        return {"documents": docs, "count": len(docs), "indexed_now": stats["new_documents"]}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "documents": [], "count": 0}


@mcp.tool
async def search_documents(query: str, k: int = 4, file: str | None = None) -> dict:
    """Semantic search over the uploaded documents.

    Args:
        query: a focused question or keywords, e.g. "system architecture components".
        k: number of passages to return (1-8).
        file: optional exact file name (from list_documents) to search only that file.

    Each hit has score, file, url (file:///...), location ("page 4" or "section: X")
    and text (clipped; use read_pages for the full page)."""
    try:
        k = max(1, min(int(k), 5))
        hits = await asyncio.to_thread(_search, query, k, file)
        if not hits:
            return {"hits": [], "note": "No matches. Try other keywords or check the file name."}
        return {"hits": hits}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "hits": []}


@mcp.tool
async def read_pages(file: str, pages: list[int]) -> dict:
    """Full text of specific PDF pages (max 2 per call). PDF only; DOCX has no pages.

    Args:
        file: exact file name from list_documents.
        pages: page numbers, e.g. [4] or [4, 5]."""
    try:
        result = await asyncio.to_thread(_read_pages, file, [int(p) for p in pages])
        if not result:
            return {"pages": [], "note": f"No text for pages {pages[:2]} in {file}."}
        return {"pages": result}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "pages": []}


if __name__ == "__main__":
    embed(["warmup"])                 # download/load the embedding model before the first request
    print(f"[documents-mcp] serving on http://{HOST}:{PORT}/mcp")
    mcp.run(transport="http", host=HOST, port=PORT, path="/mcp")