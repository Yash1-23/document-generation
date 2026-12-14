"""Full run:   uv run python scripts/test_oches1.py
Cached run: uv run python scripts/test_oches1.py --cached   (reuses agent outputs, runs only Orchestrator 2)"""

import asyncio
import json
import sys
import time
from pathlib import Path

from docgen.orchestrator.orchestrator_1 import generate_document
from docgen.orchestrator.orchestrator_2 import run_orchestrator2

REQUEST = "HydroGrid – Technical Documentation"
OUT = Path("output")
CACHE = OUT / "cache_run.json"
DOC = OUT / "hydrogrid_doc.md"


async def main():
    OUT.mkdir(exist_ok=True)
    t0 = time.perf_counter()

    if "--cached" in sys.argv and CACHE.exists():
        run = json.loads(CACHE.read_text(encoding="utf-8"))
        print("using cached agent outputs")
        document = await run_orchestrator2(REQUEST, run["sections"], run["outputs"])
    else:
        final = await generate_document(REQUEST)
        run = {"sections": final["sections"], "plan": final["plan"], "outputs": final["outputs"]}
        CACHE.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        document = final["document"]

    print("sections:", run["sections"])
    for o in run["outputs"]:
        print(f"- {o['agent']}: {len(o['findings'])} findings | error: {o['error']}")

    DOC.write_text(document, encoding="utf-8")
    print(f"\nsaved {DOC}  ({time.perf_counter() - t0:.0f}s)")


asyncio.run(main())