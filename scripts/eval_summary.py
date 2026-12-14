import json
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "evals/agents_results.json"
rows = json.load(open(path, encoding="utf-8"))["results"]["results"]

stats = defaultdict(lambda: {"pass": 0, "n": 0, "scores": []})
errors = 0

for r in rows:
    name = r.get("description") or (r.get("testCase") or {}).get("description", "?")

    if r.get("error"):
        errors += 1
        print(f"ERROR in '{name}': {str(r['error'])[:200]}")

    for c in (r.get("gradingResult") or {}).get("componentResults") or []:
        t = (c.get("assertion") or {}).get("type", "unknown")
        stats[t]["n"] += 1
        stats[t]["pass"] += int(c.get("pass", False))
        stats[t]["scores"].append(c.get("score") or 0)

passed = sum(1 for r in rows if r.get("success"))
print(f"\nOverall: {passed}/{len(rows)} test cases passed ({errors} errored)")
for t, s in stats.items():
    avg = sum(s["scores"]) / len(s["scores"]) if s["scores"] else 0
    print(f"  {t:22} pass {s['pass']}/{s['n']}   avg score {avg:.2f}")
print("\n--- judge reasons ---")
for r in rows:
    for c in (r.get("gradingResult") or {}).get("componentResults") or []:
        t = (c.get("assertion") or {}).get("type", "unknown")
        print(f"\n[{t}] pass={c.get('pass')} score={c.get('score')}")
        print(f"  {str(c.get('reason'))[:600]}")   