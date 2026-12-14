"""
GitHub MCP server for the Document Generation.
Read only tools the GitHub agent uses to fill template section:
Purpose,Key features,Tech stack, References (repo link, swagger/OpenAPI).
"""


import os
import re

import httpx
from dotenv import load_dotenv
from fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("github")


API = "https://api.github.com"

HEADERS = {
  "Accept": "application/vnd.github+json",
  "Authorization": f"Bearer {os.getenv('GITHUB_TOKEN')}",
  "X-GitHub-Api-Version":"2022-11-28",
}
if os.getenv("GITHUB_TOKEN"):
    HEADERS["Authorization"] = f"Bearer {os.getenv('GITHUB_TOKEN')}"

RAW = {"Accept":"application/vnd.github.raw+json"}  #returns file content as plain text

#Token 

README_MAX_CHARS= 6_000
FILE_MAX_CHARS=3_000
GIST_FILE_MAX_CHARS=3_000
TREE_MAX_ENTRIES=80



SKIP_DIRS= {"node_modules", ".git","dist","build","__pycache__",".venv","venv",".idea",".vscode"}

DEPENDENCY_FILES={
  "requirements.txt", "pyproject.toml", "setup.py", "Pipfile", "environment.yml",
    "package.json", "go.mod", "Cargo.toml", "pom.xml", "build.gradle", "Gemfile",
    "Dockerfile", "docker-compose.yml", "docker-compose.yaml",
}


API_SPEC_PATTERN = re.compile(r"(openapi|swagger)[^/]*\.(ya?ml|json)$", re.IGNORECASE)

#helpers

def parse_repo_url(url:str) -> tuple[str,str]:
  """'https://github.com/owner/repo(.git)(/anything)' -> (owner, repo)"""
  m = re.search(r"github\.com/([^/]+)/([^/#?]+)",url)
  if not m:
    raise ValueError(f"Not a Github repo URL: {url}")
  return m.group(1), m.group(2).removesuffix(".git")



def parse_gist_url(url:str)->str:
  """'https://gist.github.com/user/<id>' or a bare id -> id"""
  m= re.search(r"([0-9a-f]{20,})", url)
  if not m :
    raise ValueError(f"Not a gist URL or id:{url}")
  return m.group(1)


async def _get(path: str, raw: bool = False) -> httpx.Response:
    headers = {**HEADERS, **RAW} if raw else HEADERS
    async with httpx.AsyncClient(headers=headers, timeout=20) as client:
        return await client.get(f"{API}{path}")


def _error(r: httpx.Response, what: str) -> dict:
    """Return errors as data so the ReAct agent can read them and recover."""
    if r.status_code == 404:
        return {"error": f"{what} not found (404). Check the URL or path."}
    if r.status_code in (401, 403):
        return {"error": f"Access denied ({r.status_code}) for {what}. Token missing, invalid or rate-limited."}
    return {"error": f"GitHub returned {r.status_code} for {what}."}



def _clean_markdown(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)           # HTML comments
    text = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)", "", text)      # linked badges
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                   # images
    text = re.sub(r"<img[^>]*>", "", text, flags=re.IGNORECASE)        # html images
    text = re.sub(r"<[^>]+>", "", text) # other html tags
    text = re.sub(r"[ \t]+\n", "\n", text)                             # whitespace-only lines
    text = re.sub(r"\n{3,}", "\n\n", text)                             # extra blank lines
    return text.strip()
  
  
  
#Tools

@mcp.tool
async def get_repo_metadata(repo_url:str)->dict:
  """Get a GitHub repo description, language, topics and links
  Use this FIRST for any repo to understand what it is."""
  owner, repo = parse_repo_url(repo_url)
  r = await _get(f"/repos/{owner}/{repo}")
  if r.status_code !=200:
    return _error(r, f"repo {owner}/{repo}")
  data = r.json()
  langs = await _get(f"/repos/{owner}/{repo}/languages")
  
  
  return {
    "full_name": data["full_name"],
    "description": data["description"],
    "html_url": data["html_url"],
    "homepage": data["homepage"],
    "topics": data.get("topics", []),
    "languages": list(langs.json().keys()) if langs.status_code == 200 else [],
    "default_branch": data["default_branch"],
  }
  


@mcp.tool
async def get_readme(repo_url:str)->dict:
  """Get the repo's README as cleaned markdown (badges/images/html removed).
    Main source for Purpose and Key features."""
  owner, repo = parse_repo_url(repo_url)
  r = await _get(f"/repos/{owner}/{repo}/readme",raw=True)
  if r.status_code!=200:
    return _error(r, f"README of {owner}/{repo}")
  text = _clean_markdown(r.text)
  return {
    "repo":f"{owner}/{repo}",
    "url":f"https://github.com/{owner}/{repo}#readme",
    "content":text[:README_MAX_CHARS],
    "truncated":len(text) > README_MAX_CHARS,
  }

@mcp.tool
async def get_file_tree(repo_url: str) ->dict:
  """List the repos folder structure (max 2 levels deep) and point out
  dependency files and OpenAPI/Swagger specs. Use it to decide which files to read"""
  owner, repo = parse_repo_url(repo_url)
  r = await _get(f"/repos/{owner}/{repo}/git/trees/HEAD?recursive=1")
  if r.status_code !=200:
    return _error(r, f"file tree of  {owner}/{repo}")
  
  
  tree, deps, specs = [],[],[]
  for item in r.json().get("tree",[]):
    path = item["path"]
    parts = path.split("/")
    if any(p in SKIP_DIRS for p in parts):
      continue
    name = parts[-1]
    if item["type"] == "blob" and name in DEPENDENCY_FILES:
      deps.append(path)
    if item["type"] == "blob" and API_SPEC_PATTERN.search(name):
      specs.append(path)
    if len(parts) <=2 and len(tree) < TREE_MAX_ENTRIES:
      tree.append(path + ("/" if item["type"] == "tree" else ""))
  
  
  NOISE = ("example", "test", "docs", "sample", "fixture", "bench")
  deps = [d for d in deps if not any(n in d.lower() for n in NOISE)]
  deps = sorted(deps, key=lambda p:(repo.lower() not in p.lower(), (p.count("/"), len(p))))[:10]
  return {
    "repo":f"{owner}/{repo}",
    "tree": tree,
    "url":f"https://github.com/{owner}/{repo}",
    "dependency_files": deps,
    "api_spec_files": specs,
    "truncated":r.json().get("truncated",False) or len(tree)>=TREE_MAX_ENTRIES,
  }
  

@mcp.tool
async def get_file(repo_url: str, path:str)->dict:
   """Read one file from the repo e.g. requirements.txt, pyproject.toml,
    package.json, Dockerfile, or an openapi.yaml. Use paths from get_file_tree."""
   owner, repo = parse_repo_url(repo_url)
   r = await _get(f"/repos/{owner}/{repo}/contents/{path.lstrip('/')}",raw=True)
   if r.status_code !=200:
     return _error(r, f"file {path} in {owner}/{repo}")
   return {
      "repo": f"{owner}/{repo}",
        "path": path,
        "url": f"https://github.com/{owner}/{repo}/blob/HEAD/{path.lstrip('/')}",
        "content": r.text[:FILE_MAX_CHARS],
        "truncated": len(r.text) > FILE_MAX_CHARS,
   }
   
   
   
@mcp.tool
async def get_gist(gist_url:str)->dict:
  """Get the files and content of Github gist (notes, snippets, configs).
  Use Only when a gist URL is provided as a source."""
  gist_id = parse_gist_url(gist_url)
  r = await _get(f"/gists/{gist_id}")
  if r.status_code !=200:
    return _error(r, f"gist {gist_id}")
  
  data = r.json()
  
  files =[]
  for name, f in data["files"].items():
    content = f.get("content") or ""
    files.append({
      "filename":name,
      "language":f.get("language"),
      "content":content[:GIST_FILE_MAX_CHARS],
      "truncated":len(content) > GIST_FILE_MAX_CHARS or f.get("truncated",False),
    })
    
  
  return {
    "html_url":data["html_url"],
    "description":data["description"],
    "files":files,
  }
  


if __name__=="__main__":
  mcp.run(transport="http", host="0.0.0.0",port=8002)
  