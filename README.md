## Document Generation -- Multi-Agent Technical Documentation System
Turn scattered engineering knowledge — Confluence pages, GitHub repos, Jira tickets, TestRail cases and uploaded files — into a structured, source-cited technical document in minutes.

Live demo: http://16.178.238.86:8501/
Stack: LangGraph · MCP (FastMCP) · A2A · Qdrant · Groq · Streamlit · promptfoo · LangSmith · Docker · AWS EC2


## 1. The Problem

Before an engineer can write a release doc, onboarding guide or feature spec, they spend hours collecting information that is spread across many tools:

Requirements and design notes in Confluence
Code and README in GitHub
Tickets and scope in Jira
Test cases in TestRail
PDFs, spreadsheets and docs sitting on someone's laptop

Pulling this together manually is slow, inconsistent and hard to verify — you can't tell which statement came from which source

## 2. The Solution

A multi-agent system where each agent is a specialist for one source. Agents run in parallel, collect evidence through MCP servers, and report back to an orchestrator over A2A (Agent-to-Agent) protocol. A second orchestrator writes the final document from a fixed template.

Every document records which agent found what and which model generated it, so the output is traceable, not a black box.

ways to generate:

From links & files — paste Confluence/GitHub/Jira links and upload PDFs/docs

## 3.Architecture
<img width="2640" height="1580" alt="architecture (1)" src="https://github.com/user-attachments/assets/86492028-c1f7-42fe-a88b-d446cfdbd4bf" />
Flow

1. User submits sources in the Streamlit UI.
2. Orchestrator 1 routes each source to the right agent over A2A.
3. 5 agents run in parallel (fan-out). Each is a LangGraph ReAct agent with one goal, calling tools on its own MCP server.
4. Agents return structured findings (fan-in).
5. Orchestrator 2 writes the final document into the template and saves a separate report per agent, so you can see exactly what each source contributed.


## 4.Agents
Agent	                 Source	                             Access                                    	       What it extracts

Atlassian	      Confluence pages	                    Atlassian MCP	                                 Purpose, features, design decisions

GitHub	      Repos, README, gists	                GitHub MCP server	                             Tech stack, structure, API/Swagger links

Jira	            Issues, epics           	          Atlassian MCP	                                 Scope, use cases, status

TestRail	           Test cases	                   Custom TestRail MCP	                               Test coverage, test cases

Documents   	Uploaded PDF/DOC/XLSX/CSV	         Custom Documents MCP + Qdrant	                  Retrieved chunks with page-number citations


## 5.Output Template

| S.No. | Section | Description |
|-------|---------|-------------|
| 1 | Purpose | Explains what the product or feature does and why it exists. |
| 2 | Key Features | Highlights the main capabilities and functionalities. |
| 3 | Architecture | Describes system components, architecture diagrams, and how they interact. |
| 4 | Use Cases & Test Cases | Maps user scenarios to corresponding test cases and expected results. |
| 5 | Tech Stack | Lists programming languages, frameworks, libraries, tools, and infrastructure. |
| 6 | API Reference | Documents API endpoints, request/response details, and Swagger documentation. |
| 7 | References | Provides Git repository links, Swagger/API URLs, and relevant source documentation. |

## 6. Key Engineering Decisions
One agent per source — keeps each prompt small and focused; failures are isolated to one agent instead of breaking the whole run.

MCP for tool access — agents don't hard-code API calls; adding a new source means adding an MCP server and an agent, not rewriting the orchestrator.

A2A between agents — agents run as independent services, so they can be scaled, restarted or replaced separately.

Two orchestrators — separating dispatching from writing keeps routing logic deterministic and the writing step testable.

Per-agent reports — in one merged document you can't tell who found what; separate reports make the output auditable.

Model provenance — each document ends with a "How this document was generated" block: timestamp, writer model, and for every agent its model, number of reasoning steps and number of findings.

No evidence, no content — if no source supports a section, the composer writes "No information found in the provided sources" instead of inventing content.

Model per agent — each agent can use a different LLM (Groq gpt-oss-20b / gpt-oss-120b, Gemini Flash-Lite, Qwen), so light agents use small fast models and the writer uses a stronger one — and the load is spread across free-tier rate limits.

Free-tier friendly — built to run without paid LLM subscriptions.

## 7. Evaluation & Observability

**promptfoo:** prompts are versioned in the repo and evaluated by two gates that run in
GitHub Actions on every pull request that changes a prompt, an agent or an eval.

### Writer gate: Orchestrator 2 

| What is tested     |                  Test cases |                    Pass rate |
|---|---|---|
| Structure: valid JSON, section length, no stray headings | 14 | 100% |

| Every claim has a citation, and every citation maps to a real fact | 14 | 100% |

| "No information found" when there is no evidence (no hallucination) | 1 | 100% |

| Output matches the facts: faithfulness (LLM-as-judge) | 14 | 100% |

| **Overall** | **14 tests / 84 checks** | **100%** |

Judge: Groq gpt-oss-120b, temperature 0, a different model family from the Gemini writer.
The gate also caught a real regression: an edit that removed the writer's JSON output
instruction failed every test on `is-json` before reaching the app.


### Agent gate: all 5 agents 

| Agent | Deterministic checks | LLM-as-judge quality (threshold 0.8) |
|---|---|---|
| GitHub | 6/6 |        Pass |

| TestRail | 6/6 | 1.00 |

| Documents | 6/6 | Pass |

| Jira | 6/6 | 0.95 (21/22 findings) |

| Atlassian | 6/6 | 0.87 (34/39 findings) |

| **Overall** | **30/30 (100%)** | **5/5 agents ≥ 0.8** |

**LangSmith:** full traces of every agent run, including tool calls, LLM calls, latency and token usage.

## 8. Tech Stack

Layer                  	                     Tools

Agents & orchestration	             LangGraph, LangChain

Tool protocol	                           MCP (FastMCP)

Agent                                   communication	A2A

LLMs	                         Groq (gpt-oss-120b, gpt-oss-20b), Google Gemini, Qwen — selectable per agent

Retrieval                                Qdrant, FastEmbed

UI	                                           Streamlit

Evaluation	                                    promptfoo

Observability	                                  LangSmith

Packaging	                              uv, Docker, Docker Compose

Deployment	                               AWS EC2 (Ubuntu 24.04)

## 9. Project Structure
document-generation/

├── src/docgen/

│   ├── a2a_agents/  # 5 A2A agent services

│   └── mcp_clients/       # MCP servers (GitHub, TestRail, Documents)

├── ui/app.py              # Streamlit front end

├── evals/                 # promptfoo evaluation configs

├── config/                # configuration

├── scripts/               # test & utility scripts

├── Dockerfile

├── docker-compose.yml     # 10 services

└── pyproject.toml / uv.lock


## 10. Running Locally

Prerequisites: Docker + Docker Compose, API keys for Groq, GitHub, Atlassian and TestRail.

bash
git clone https://github.com/Yash1-23/document-generation.git
cd document-generation
cp .env.example .env      # fill in your keys
mkdir -p data output
docker compose up -d --build
Open http://localhost:8501

Services
Service	                                          Port	                    Role
ui	                          	                   8501                  Streamlit app
github-mcp	                   	                   8002                  GitHub MCP server
testrail-mcp             	    	                   8003                  TestRail MCP server
documents-mcp           	    	                   8005                  Documents MCP server
github / atlassian / testrail / jira / documents	9001–9005	             A2A agents (internal)
qdrant	                                           6333	                 Vector database

## 11. Commands
Run everything with Docker (recommended)

bash

docker compose up -d --build        # build and start all 10 services

docker compose ps                   # check every service is Up

docker compose logs -f              # follow all logs

docker compose logs -f documents-mcp   # follow one service

docker compose restart jira         # restart one service

docker compose down                 # stop everything


Run services locally without Docker

Install dependencies once:

bash
uv sync

Start each service in its own terminal, in this order.

## 1. Vector database

bash
docker run -p 6333:6333 qdrant/qdrant

## 2. MCP servers

bash
uv run python -m docgen.mcp_clients.github_mcp_server     # :8002
uv run python -m docgen.mcp_clients.testrail_mcp_server   # :8003
uv run python -m docgen.mcp_clients.documents_server      # :8005

Confluence and Jira are reached through the Atlassian MCP server, so there is no local server for them.

## 3. A2A agents

bash
uv run python -m docgen.a2a_agents.github_a2a       # :9001
uv run python -m docgen.a2a_agents.atlassian_a2a    # :9002
uv run python -m docgen.a2a_agents.testrail_a2a     # :9003
uv run python -m docgen.a2a_agents.jira_a2a         # :9004
uv run python -m docgen.a2a_agents.document_a2a     # :9005

## 4. UI

bash
uv run streamlit run ui/app.py --server.port 8501

Open http://localhost:8501

When running outside Docker, point services at localhost instead of Docker service names, for example GITHUB_MCP_URL=http://localhost:8002/mcp and GITHUB_A2A_URL=http://localhost:9001. <!-- TODO: confirm the default URLs in your code -->

## Evaluation
bash
from the project root
npx promptfoo eval -c evals/promptfooconfig.yaml --env-file .env
npx promptfoo view                  # open results in the browser
The writer gate needs GOOGLE_API_KEY (writer) and GROQ_API_KEY (grader) in .env.


## 12. Deployment (AWS EC2)
- Ubuntu 24.04 on m7i-flex.large (2 vCPU, 8 GB)
- Docker Compose runs all 10 services; services talk to each other by service name on the Docker network
- Only port 8501 is open to the public; MCP servers, agents and Qdrant stay internal
- Secrets live in .env on the server and are never committed

## 13. Demo

Demo product: QuickBite v2.4 Release (a food-delivery app: one-tap UPI checkout + live order tracking) — Confluence pages, a GitHub repo, Jira tickets, TestRail cases and an uploaded payments runbook PDF are combined into one technical document.
Example output footer:  

How this document was generated

Generated: 2026-12-15 23:41 IST

Writer: orchestrator-2 (gemini-3.8-flash)
Agent: github (openai/gpt-oss-120b, 4 steps, 17 findings)
Agent: jira (gemini-3.1-flash-lite, 2 steps, 21 findings)
Agent: testrail (gemini-3.5-flash-lite, 8 steps, 7 findings)
Agent: atlassian (qwen/qwen3.8-27b, 6 steps, 46 findings)
Every statement in the document carries a citation like [3] that links to the Jira ticket, Confluence page, TestRail case or PDF page it came from.
<img width="2766" height="1598" alt="Screenshot 2026-12-16 000544" src="https://github.com/user-attachments/assets/26fc0002-ee30-4a8e-b048-51d2f484adb2" />
<img width="2856" height="1424" alt="Screenshot 2026-12-16 000601" src="https://github.com/user-attachments/assets/ebeec3bb-d5fd-4824-a724-971cc4c08711" />
