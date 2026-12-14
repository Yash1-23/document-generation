"""Chunk parsed blocks, embed them, store in Qdrant (local mode), search.

Dense-only for now (fastembed, runs on CPU, no API key; downloads the model once).
Incremental: a document whose doc_id is already indexed is skipped.
"""

import atexit
import os
import sys
import uuid
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from docgen.ingestion.document_parse import UPLOAD_DIR, Block, parse_folder

QDRANT_URL = os.getenv("QDRANT_URL")          # server mode if set
QDRANT_PATH = os.getenv("QDRANT_PATH", "data/qdrant")
COLLECTION = "documents"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"        # 384-dim, small and fast on CPU
EMBED_DIM = 384
CHUNK_CHARS = 1200
OVERLAP_CHARS = 200
SNIPPET_CHARS = 500                           # what the agent sees per search hit
PAGE_CHARS = 1500                             # what the agent sees per page from read_pages

_client: QdrantClient | None = None
_embedder: TextEmbedding | None = None


def client() -> QdrantClient:
    """One client per process."""
    global _client
    if _client is None:
        if QDRANT_URL:
            _client = QdrantClient(url=QDRANT_URL)
        else:
            Path(QDRANT_PATH).mkdir(parents=True, exist_ok=True)
            _client = QdrantClient(path=QDRANT_PATH)
        atexit.register(_client.close)        # avoids noisy shutdown errors
    return _client


def embed(texts: list[str]) -> list[list[float]]:
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedding(EMBED_MODEL)
    return [v.tolist() for v in _embedder.embed(texts)]


def _ensure_collection():
    c = client()
    if not c.collection_exists(COLLECTION):
        c.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=EMBED_DIM, distance=models.Distance.COSINE))
        # payload indexes make the file/page filters fast (required in server mode for big data)
        c.create_payload_index(COLLECTION, "file", models.PayloadSchemaType.KEYWORD)
        c.create_payload_index(COLLECTION, "doc_id", models.PayloadSchemaType.KEYWORD)
        c.create_payload_index(COLLECTION, "page", models.PayloadSchemaType.INTEGER)


# ---------- chunking ----------

assert OVERLAP_CHARS < CHUNK_CHARS, "overlap must be smaller than chunk size"


def _overlap(text: str) -> str:
    """Last OVERLAP_CHARS of text, starting on a word boundary."""
    tail = text[-OVERLAP_CHARS:]
    return tail[tail.find(" ") + 1:] if " " in tail else tail


def chunk_block(b: Block) -> list[dict]:
    """Split one block on paragraph boundaries; every chunk keeps the block's location."""
    chunks: list[str] = []
    cur = ""

    def add_piece(piece: str):
        nonlocal cur
        # one huge paragraph: hard split with overlap
        while len(piece) > CHUNK_CHARS:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(piece[:CHUNK_CHARS])
            piece = piece[CHUNK_CHARS - OVERLAP_CHARS:]
        # current chunk full: flush, carry a small overlap forward
        if cur and len(cur) + len(piece) + 2 > CHUNK_CHARS:
            chunks.append(cur)
            cur = _overlap(cur)
        cur = f"{cur}\n\n{piece}".strip() if cur else piece

    for para in b.text.split("\n\n"):
        para = para.strip()
        if para:
            add_piece(para)
    if cur:
        chunks.append(cur)

    return [{"doc_id": b.doc_id, "file": b.file, "path": b.path, "url": b.url,
             "location": b.location, "page": b.page, "section": b.section,
             "chunk": i, "text": c}
            for i, c in enumerate(chunks)]

# ---------- indexing ----------

def _indexed_doc_ids() -> set[str]:
    c = client()
    if not c.collection_exists(COLLECTION):
        return set()
    ids, offset = set(), None
    while True:
        points, offset = c.scroll(COLLECTION, limit=256, offset=offset,
                                  with_payload=["doc_id"], with_vectors=False)
        ids.update(p.payload["doc_id"] for p in points)
        if offset is None:
            return ids


def index_folder(folder: Path = UPLOAD_DIR) -> dict:
    c = client()
    blocks = parse_folder(folder)
    done = _indexed_doc_ids()
    new = [b for b in blocks if b.doc_id not in done]
    chunks = [ch for b in new for ch in chunk_block(b)]
    if chunks:
        _ensure_collection()
        vectors = embed([ch["text"] for ch in chunks])
        c.upsert(COLLECTION, points=[
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL,
                                  f"{ch['doc_id']}:{ch['location']}:{ch['chunk']}")),
                vector=v, payload=ch)
            for ch, v in zip(chunks, vectors)])
    stats = {"documents": len({b.doc_id for b in blocks}),
             "new_documents": len({b.doc_id for b in new}),
             "new_chunks": len(chunks)}
    print(f"[index] {stats}")
    return stats


# ---------- query ----------

def list_documents() -> list[dict]:
    c = client()
    if not c.collection_exists(COLLECTION):
        return []
    docs, offset = {}, None
    while True:
        points, offset = c.scroll(COLLECTION, limit=256, offset=offset,
                                  with_payload=["doc_id", "file", "url", "page"],
                                  with_vectors=False)
        for p in points:
            d = docs.setdefault(p.payload["doc_id"], {
                "doc_id": p.payload["doc_id"], "file": p.payload["file"],
                "url": p.payload.get("url"), "pages": set(), "chunks": 0})
            d["chunks"] += 1
            if p.payload.get("page"):
                d["pages"].add(p.payload["page"])
        if offset is None:
            break
    return [{**d, "pages": len(d["pages"]) or None} for d in docs.values()]


def search(query: str, k: int = 4, file: str | None = None) -> list[dict]:
    c = client()
    if not c.collection_exists(COLLECTION):
        return []
    flt = None
    if file:
        flt = models.Filter(must=[models.FieldCondition(
            key="file", match=models.MatchValue(value=file))])
    hits = c.query_points(COLLECTION, query=embed([query])[0], limit=k,
                          query_filter=flt, with_payload=True).points
    return [{"score": round(h.score, 3), "file": h.payload["file"],
             "url": h.payload.get("url"), "location": h.payload["location"],
             "text": _clip(h.payload["text"], SNIPPET_CHARS)}
            for h in hits]


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n].rstrip() + " …[truncated]"


def read_pages(file: str, pages: list[int]) -> list[dict]:
    """Full text of specific PDF pages (PDF only; DOCX has no pages). Max 2 pages per call."""
    pages = pages[:2]
    c = client()
    if not c.collection_exists(COLLECTION):
        return []
    flt = models.Filter(must=[
        models.FieldCondition(key="file", match=models.MatchValue(value=file)),
        models.FieldCondition(key="page", match=models.MatchAny(any=pages)),
    ])
    points, _ = c.scroll(COLLECTION, scroll_filter=flt, limit=500, with_vectors=False)
    by_page: dict[int, list] = {}
    for p in points:
        by_page.setdefault(p.payload["page"], []).append(p.payload)
    return [{"file": file, "url": chs[0].get("url"), "location": f"page {pg}",
             "text": _clip(_join_chunks(chs), PAGE_CHARS)}
            for pg, chs in sorted(by_page.items())]


def _join_chunks(chs: list[dict]) -> str:
    """Page text from its chunks, in order (overlap text repeats; fine for the agent)."""
    return "\n".join(ch["text"] for ch in sorted(chs, key=lambda x: x["chunk"]))


if __name__ == "__main__":
    index_folder()
    for d in list_documents():
        print(f"  {d['file']}: {d['chunks']} chunks, pages={d['pages']}, url={d['url']}")
    q = " ".join(sys.argv[1:]) or "What model architecture is used?"
    print(f"\nquery: {q}")
    for h in search(q, k=5):
        print(f"  {h['score']} | {h['file']} | {h['location']} | {h['url']} | "
              f"{h['text'][:100].replace(chr(10), ' ')}...")