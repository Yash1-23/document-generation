import json
import httpx

task = {"request": "HydroGrid – Technical Documentation",
        "sections": ["Purpose", "Key features", "Tech stack", "References"]}

body = {
    "jsonrpc": "2.0", "id": 1, "method": "SendMessage",
    "params": {"message": {"messageId": "m1", "role": "ROLE_USER",
                           "parts": [{"text": json.dumps(task)}]}},
}

r = httpx.post("http://localhost:9002/", json=body,
               headers={"A2A-Version": "1.0"}, timeout=600)   # the agent takes minutes, not seconds
r.raise_for_status()

data = r.json()
if "error" in data:
  print("A2A ERROR:", json.dumps(data["error"], indent=2))
  raise SystemExit(1)

out = json.loads(r.json()["result"]["message"]["parts"][0]["text"])
print("agent:", out["agent"], "| model:", out["model"], "| steps:", out["steps"],
      "| findings:", len(out["findings"]), "| error:", out["error"])
print(json.dumps(out["findings"][:3], indent=2, ensure_ascii=False))

