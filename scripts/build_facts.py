"""Rebuild Orchestrator 2's per-section 'facts' input from saved agent fixtures.

Usage:
    uv run python scripts/build_facts.py sample1
    uv run python scripts/build_facts.py sample2
"""
import json
import sys
from pathlib import Path

NAME = sys.argv[1] if len(sys.argv) > 1 else "sample1"
FIX = Path(f"evals/fixtures/{NAME}")
if not FIX.exists():
    sys.exit(f"{FIX} not found. Run save_fixtures.py {NAME} first.")

# remove old facts files so a section that no longer has facts doesn't leave a stale file
for old in FIX.glob("facts_*.txt"):
    old.unlink()

# 1. load every saved agent output and flatten findings (same as run_orchestrator2)
findings = []
for p in sorted(FIX.glob("*.json")):
    out = json.loads(p.read_text(encoding="utf-8"))
    findings += [{**f, "agent": out.get("agent", p.stem)} for f in out.get("findings", [])]
print(f"[{NAME}] {len(findings)} findings loaded")

# 2. number every unique source (same as index_sources)
refs = {}
for f in findings:
    key = f"{f['url']}#{f.get('location') or ''}"
    if key not in refs:
        refs[key] = len(refs) + 1
    f["ref"] = refs[key]

# 3. group facts per section (same as write_one)
sections = {f["section"].strip() for f in findings}
for section in sorted(sections):
    if section.lower() == "references":
        continue
    grouped = {}
    for f in findings:
        if f["section"].strip().lower() == section.lower():
            grouped.setdefault(f["fact"].strip(), set()).add(f["ref"])
    lines = "\n".join(f"- {fact} " + "".join(f"[{n}]" for n in sorted(ns))
                      for fact, ns in grouped.items())
    slug = section.lower().replace(" ", "_")
    (FIX / f"facts_{slug}.txt").write_text(lines, encoding="utf-8")
    print(f"facts_{slug}.txt  ({len(grouped)} facts)")