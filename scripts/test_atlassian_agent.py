import asyncio, json
from docgen.agents.atlassian_agent import run_atlassian_agent

async def main():
    out = await run_atlassian_agent(
        "Collect facts for technical documentation of HydroGrid.",
        ["Purpose", "Key features", "Tech stack", "References"],
    )
    print("model:", out["model"], "| steps:", out["steps"], "| findings:", len(out["findings"]))
    print(json.dumps(out["findings"][:8], indent=2, ensure_ascii=False))

asyncio.run(main())