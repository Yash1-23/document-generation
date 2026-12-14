"""Build promptfoo test files with context/findings text inlined.

Why: promptfoo passes file:// vars to the context-based judges (context-relevance,
context-faithfulness, context-recall) as the raw path string, not the file contents.
So we read context.txt / findings.txt ourselves and write the real text into the test.

Input : evals/fixtures/agents/<agent>/{context.txt, findings.txt, test.yaml}
Output: evals/generated/<agent>.yaml

Run from the project root:
    uv run python scripts/build_agent_tests.py
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent          # D:\Document_Generation
SRC = ROOT / "evals" / "fixtures" / "agents"
OUT = ROOT / "evals" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

DEFAULT_QUERY = "Generate technical documentation for QuickBite v2.4 release"

built = 0
for agent_dir in sorted(p for p in SRC.iterdir() if p.is_dir()):
    ctx = agent_dir / "context.txt"
    fnd = agent_dir / "findings.txt"
    test = agent_dir / "test.yaml"

    if not test.exists():
        print(f"skip {agent_dir.name}: no test.yaml")
        continue
    if not ctx.exists() or ctx.stat().st_size == 0:
        print(f"skip {agent_dir.name}: context.txt missing or empty (run the capture first)")
        continue
    if not fnd.exists() or fnd.stat().st_size == 0:
        print(f"skip {agent_dir.name}: findings.txt missing or empty (run the capture first)")
        continue

    tests = yaml.safe_load(test.read_text(encoding="utf-8")) or []
    for t in tests:
        t.setdefault("vars", {})
        t["vars"].setdefault("query", DEFAULT_QUERY)   # context-relevance needs a query
        t["vars"]["context"] = ctx.read_text(encoding="utf-8")
        t["vars"]["findings"] = fnd.read_text(encoding="utf-8")

    out_file = OUT / f"{agent_dir.name}.yaml"
    out_file.write_text(
        yaml.safe_dump(tests, allow_unicode=True, sort_keys=False, width=1000),
        encoding="utf-8",
    )
    built += 1
    print(f"built {agent_dir.name} -> {out_file}")

print(f"\n{built} agent test file(s) written to {OUT}")