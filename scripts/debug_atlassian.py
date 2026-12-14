import base64 , os, httpx
from dotenv import load_dotenv

load_dotenv()

email = os.environ["ATLASSIAN_EMAIL"]
token = os.environ["ATLASSIAN_API_TOKEN"]
auth = base64.b64encode(f"{email}:{token}".encode()).decode()

print("email",email)
print("token starts:", token[:6], "length:", len(token))


body = {
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "docgen-test", "version": "0.1"},
    },
}
headers = {
    "Authorization": f"Basic {auth}",
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}
url = "https://mcp.atlassian.com/v2/mcp?tools=all"

for version in ["2025-06-18", "2025-11-25", "2026-07-28"]:
    body = {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {
            "protocolVersion": version,
            "capabilities": {},
            "clientInfo": {"name": "docgen-test", "version": "0.1"},
        },
    }
    r = httpx.post(url, headers=headers, json=body, timeout=30)
    print(f"{version} -> HTTP {r.status_code}\n    {r.text[:250]!r}\n")