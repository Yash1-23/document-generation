"""One-off: create a 'ClaimFlow' project in TestRail with sections and test cases,
so the TestRail agent has realistic data for the demo. Safe to run once.

uv run python scripts/seed_testrail.py
"""

import os

import httpx
from dotenv import load_dotenv

load_dotenv()

API = os.environ["TESTRAIL_URL"].rstrip("/") + "/index.php?/api/v2"
client = httpx.Client(auth=(os.environ["TESTRAIL_USER"], os.environ["TESTRAIL_API_KEY"]),
                      headers={"Content-Type": "application/json"}, timeout=30)


def post(endpoint: str, body: dict) -> dict:
    r = client.post(f"{API}/{endpoint}", json=body)
    if r.status_code != 200:
        raise RuntimeError(f"{endpoint} -> {r.status_code}: {r.text[:300]}")
    return r.json()


# section -> list of (title, priority_id 1-4, preconditions, [(step, expected), ...])
CASES = {
    "Claims submission": [
        ("Employee submits a valid expense claim with receipt", 3,
         "Employee is logged in; receipt image is clear",
         [("Create a claim with amount, category and date", "Claim is saved as DRAFT"),
          ("Upload the receipt and submit the claim", "Claim status changes to SUBMITTED")]),
        ("Submission is blocked when receipt is missing", 3,
         "Employee is logged in",
         [("Create a claim without a receipt and submit", "Submission is rejected with a 'receipt required' error")]),
    ],
    "Receipt OCR": [
        ("OCR extracts merchant, amount and date from a receipt", 3,
         "A printed receipt PDF is available",
         [("Upload the receipt and run OCR extract", "Merchant, amount and date fields are filled"),
          ("Compare extracted amount with the claimed amount", "Mismatch is flagged as a WARNING")]),
    ],
    "Fraud detection": [
        ("Duplicate receipt is flagged as fraud", 4,
         "The same receipt was already used in an approved claim",
         [("Submit a new claim with the duplicate receipt", "A HIGH severity fraud alert is created"),
          ("Open the manager review queue", "The claim shows the fraud alert and is not auto-approved")]),
    ],
    "Policy validation (RAG)": [
        ("Claim above the policy limit is flagged", 3,
         "Travel policy PDF is ingested; limit for meals is set in the policy",
         [("Submit a meal claim above the policy limit", "Policy check returns a violation citing the policy clause")]),
    ],
    "Manager approval": [
        ("Manager approves a claim from the review queue", 3,
         "A submitted claim exists; user has the manager role",
         [("Open the review queue and select the claim", "Agent analysis and recommendation are shown"),
          ("Approve the claim", "Status changes to APPROVED and an audit log entry is written")]),
        ("Employee cannot approve their own claim", 4,
         "User has the employee role only",
         [("Call the approve endpoint for own claim", "Request is rejected with 403 Forbidden")]),
    ],
}

project = post("add_project", {"name": "ClaimFlow", "suite_mode": 1,
                               "announcement": "Test cases for the ClaimFlow expense claims platform"})
print(f"project {project['id']} created")

for section_name, cases in CASES.items():
    section = post(f"add_section/{project['id']}", {"name": section_name})
    for title, priority, preconds, steps in CASES[section_name]:
        case = post(f"add_case/{section['id']}", {
            "title": title,
            "template_id": 2,              # 'Test Case (Steps)' template
            "priority_id": priority,
            "refs": "CLAIMFLOW",
            "custom_preconds": preconds,
            "custom_steps_separated": [{"content": s, "expected": e} for s, e in steps],
        })
        print(f"  case C{case['id']}: {title}")

print("done")