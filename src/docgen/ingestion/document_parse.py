"""Document parser: PDF + DOCX -> blocks with page / section locations.

Every block keeps where it came from, so findings can cite "page 4" or
"section: 3.2 Method", plus a file:/// url the agent can quote.
"""

import hashlib
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

UPLOAD_DIR = Path("data/uploads")
SUPPORTED = {".pdf", ".docx"}


@dataclass
class Block:
    doc_id: str
    file: str
    path: str
    url: str              # file:///... — the agent cites this
    text: str
    location: str
    page: int | None
    section: str | None


def _doc_id(path: Path) -> str:
    h = hashlib.sha1(path.read_bytes()).hexdigest()[:10]
    return f"{path.stem}-{h}"


def _clean(text: str) -> str:
    text = text.replace("\x00", "")                      # null bytes from bad PDFs
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)                   # collapse spaces/tabs
    text = re.sub(r" *\n *", "\n", text)                  # trim spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)                # keep paragraph breaks (\n\n)
    return text.strip()


def parse_pdf(path: Path) -> list[Block]:
    """One block per page. Text blocks on a page are joined with blank lines,
    so the chunker can split on paragraph boundaries."""
    doc_id, blocks = _doc_id(path), []
    resolved = path.resolve()
    with pymupdf.open(path) as pdf:
        for i, page in enumerate(pdf, 1):
            # get_text("blocks") -> (x0, y0, x1, y1, text, block_no, block_type); type 0 = text
            paras = [b[4] for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
            text = _clean("\n\n".join(paras))
            if text:
                blocks.append(Block(doc_id, path.name, str(resolved), resolved.as_uri(),
                                    text, f"page {i}", i, None))
    if not blocks:
        print(f"[parser] {path.name}: no text layer (scanned PDF?) — needs OCR")
    return blocks


def parse_docx(path: Path) -> list[Block]:
    """One block per heading section. Tables are appended to the section they follow."""
    doc_id, blocks = _doc_id(path), []
    resolved = path.resolve()
    doc = Document(path)
    heading, buf = "Introduction", []

    def flush():
        text = _clean("\n\n".join(buf))
        if text:
            blocks.append(Block(doc_id, path.name, str(resolved), resolved.as_uri(),
                                text, f"section: {heading}", None, heading))

    for child in doc.element.body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            p = Paragraph(child, doc)
            style = (p.style.name or "") if p.style is not None else ""
            if style.lower().startswith(("heading", "title")) and p.text.strip():
                flush()
                heading, buf = p.text.strip(), []
            elif p.text.strip():
                buf.append(p.text)
        elif tag == "tbl":
            rows = []
            for row in Table(child, doc).rows:
                cells = [c.text.strip() for c in row.cells]
                rows.append(" | ".join(dict.fromkeys(cells)))   # dedupe merged cells
            buf.append("\n".join(rows))                          # whole table = one paragraph

    flush()          # last section — runs once, AFTER the loop
    return blocks


def parse_file(path: Path) -> list[Block]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return parse_pdf(path)
    if ext == ".docx":
        return parse_docx(path)
    raise ValueError(f"Unsupported file type: {ext} (supported: {sorted(SUPPORTED)})")


def parse_folder(folder: Path = UPLOAD_DIR) -> list[Block]:
    folder.mkdir(parents=True, exist_ok=True)
    blocks = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in SUPPORTED and not path.name.startswith("~$"):
            try:
                file_blocks = parse_file(path)
                print(f"[parser] {path.name}: {len(file_blocks)} blocks")
                blocks.extend(file_blocks)
            except Exception as e:
                print(f"[parser] {path.name}: FAILED {type(e).__name__}: {e}")
    return blocks


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else UPLOAD_DIR
    blocks = parse_folder(folder)
    print(f"\n[parser] total: {len(blocks)} blocks from "
          f"{len({b.doc_id for b in blocks})} documents\n")
    for b in blocks:
        preview = b.text[:120].replace("\n", " ")
        print(f"{b.file} | {b.location} | {len(b.text)} chars | {preview}...")
    if blocks:
        print("\nfirst block as dict:", {k: v for k, v in asdict(blocks[0]).items() if k != "text"})