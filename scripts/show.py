import inspect, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from docgen.agents.github_agent import run_github_agent
from docgen.agents.testrail_agent import run_testrail_agent
from docgen.agents.document_agent import run_documents_agent


REPO_URL = "https://github.com/Yash1-23/ClaimFlow"
TESTRAIL_SOURCES = ["QuickBite"]          # the TestRail project name the UI sends
DOC_SOURCES = ["data/uploads/quickbite_v2.4.pdf"]   # path to the QuickBite PDF
for fn in (run_github_agent, run_testrail_agent, run_documents_agent):
    print(f"{fn.__name__}{inspect.signature(fn)}")