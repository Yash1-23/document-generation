# Document Generation -- Multi-Agent Technical Documentation System

Turn scattered engineering knowledge — Confluence pages, GitHub repos, Jira tickets, TestRail cases and uploaded files — into a structured, source-cited technical document in minutes.

**Live demo:** http://16.178.238.86:8501/

**Stack:** LangGraph · MCP (FastMCP) · A2A · Qdrant · Groq · Streamlit · promptfoo · LangSmith · Docker · AWS EC2

---

## 1. The Problem

Before an engineer can write a release doc, onboarding guide or feature spec, they spend hours collecting information that is spread across many tools:

- Requirements and design notes in Confluence
- Code and README in GitHub
- Tickets and scope in Jira
- Test cases in TestRail
- PDFs and  word docs sitting on someone's laptop

Pulling this together manually is slow, inconsistent and hard to verify — you can't tell which statement came from which source.

## 2. The Solution

A multi-agent system where each agent is a specialist for one source. Agents run in parallel, collect evidence through MCP servers, and report back to an orchestrator over A2A (Agent-to-Agent) protocol. A second orchestrator writes the final document from a fixed template.

Every document records which agent found what and which model generated it, so the output is traceable, not a black box.

**How it works:**

- From links & files — paste Confluence/GitHub/Testrail/Jira links and upload PDFs/docs

## 3. Architecture

<img width="2640" height="1580" alt="architecture (1)" src="https://github.com/user-attachments/assets/86492028-c1f7-42fe-a88b-d446cfdbd4bf" />

### Flow

1. User submits sources in the Streamlit UI.
2. Orchestrator 1 routes each source to the right agent over A2A.
3. 5 agents run in parallel (fan-out). Each is a LangGraph ReAct agent with one goal that reads its source through MCP. GitHub, Jira, TestRail and Documents use a ReAct tool-calling loop; Confluence uses a fixed fetch → extract workflow.
4. Agents return structured findings (fan-in).
5. Orchestrator 2 writes the final document into the template and saves a separate report per agent, so you can see exactly what each source contributed.

## 4. Agents

| Agent | Source | Access | What It Extracts |
|---|---|---|---|
| Atlassian | Confluence Pages | Official Remote Atlassian MCP | Purpose, features, design decisions |
| GitHub | Repositories, README, Gists | Custom GitHub FastMCP Server | Tech stack, project structure, API/Swagger links |
| Jira | Issues, Epics | Official Remote Atlassian MCP | Scope, use cases, project status |
| TestRail | Test Cases | Custom TestRail FastMCP Server | Test coverage, test cases |
| Documents | Uploaded PDF/DOCX Files | Custom Documents FastMCP Server + Qdrant | Retrieved chunks with page-number citations |

## 5. Output Template

| S.No. | Section | Description |
|---|---|---|
| 1 | Purpose | Explains what the product or feature does and why it exists. |
| 2 | Key Features | Highlights the main capabilities and functionalities. |
| 3 | Architecture | Describes system components, architecture diagrams, and how they interact. |
| 4 | Use Cases & Test Cases | Maps user scenarios to corresponding test cases and expected results. |
| 5 | Tech Stack | Lists programming languages, frameworks, libraries, tools, and infrastructure. |
| 6 | API Reference | Documents API endpoints, request/response details, and Swagger documentation. |
| 7 | References | Provides Git repository links, Swagger/API URLs, and relevant source documentation. |

## 6. Key Engineering Decisions

**One agent per source** — keeps each prompt small and focused; failures are isolated to one agent instead of breaking the whole run.

**MCP for tool access** — agents don't hard-code API calls; adding a new source means adding an MCP server and an agent, not rewriting the orchestrator.

**A2A between agents** — agents run as independent services, so they can be scaled, restarted or replaced separately.

**Two orchestrators** — separating dispatching from writing keeps routing logic deterministic and the writing step testable.

**Per-agent reports** — in one merged document you can't tell who found what; separate reports make the output auditable.

**Model provenance** — each document ends with a "How this document was generated" block: timestamp, writer model, and for every agent its model, number of reasoning steps and number of findings.

**No evidence, no content** — if no source supports a section, the composer writes "No information found in the provided sources" instead of inventing content.

**Model per agent** — each agent can use a different LLM (Groq gpt-oss-20b / gpt-oss-120b, Gemini Flash-Lite, Qwen), so light agents use small fast models and the writer uses a stronger one — and the load is spread across free-tier rate limits.

**Free-tier friendly** — built to run without paid LLM subscriptions.

## 7. Evaluation & Observability

**promptfoo:** prompts are versioned in the repo. Two gates are configured in GitHub Actions for pull requests that change a shared prompt or an eval. The agent gate there checks saved outputs; the live eval below runs the agents fresh.

### Writer gate: Orchestrator 2 (last recorded run: 14 Dec 2026)

| What is tested | Checks passed |
|---|---:|
| Valid JSON, minimum length, no stray headings | 42/42 |
| Section is cited, and every citation number exists in the facts | 28/28 |
| Faithfulness to the supplied facts (LLM-as-judge) | 14/14 |
| **Overall: 14 tests** | **84/84** |

Judge: Groq gpt-oss-120b, temperature 0, a different model family from the Gemini writer.

The gate also caught a real regression: an edit that removed the writer's JSON output instruction failed on `is-json` before reaching the app.

### Live agent eval (28 Dec 2026)

All 5 agents were run fresh and returned 90 findings.

| Agent | Findings | Rule checks | LLM judge (pass at 0.8 or above) |
|---|---:|---:|---:|
| Atlassian | 39 | 6/6 | 0.90 |
| Jira | 20 | 6/6 | 1.00 |
| GitHub | 15 | 6/6 | 1.00 |
| TestRail | 12 | 5/6 | 1.00 |
| Documents | 4 | 6/6 | 1.00 |
| **Overall** | **90** | **29/30** | **5/5 pass** |

**What this run found, and what changed:**

- **GitHub** passed every check but returned no Tech Stack findings: it had stopped before reading the dependency files. The graph now checks which tools were called and sends the model back once if a required one is missing. In the first run after the fix, the check triggered and Tech Stack returned 6 findings.
- **Coverage check** added, so a missing required section now fails the agent gate.
- **TestRail** cited the right cases, but the rule looked for the case ID in the fact text. It now compares the cited source with the link.

**LangSmith:** full traces of every agent run, including tool calls, LLM calls, latency and token usage.

## 8. Tech Stack

| Layer | Tools |
|---|---|
| Agents & orchestration | LangGraph, LangChain |
| Tool protocol | MCP (FastMCP) |
| Agent communication | A2A |
| LLMs | Groq (gpt-oss-120b, gpt-oss-20b), Google Gemini, Qwen — selectable per agent |
| Retrieval | Qdrant, FastEmbed |
| UI | Streamlit |
| Evaluation | promptfoo |
| Observability | LangSmith |
| Packaging | uv, Docker, Docker Compose |
| Deployment | AWS EC2 (Ubuntu 24.04) |

## 9. Project Structure

```text
document-generation/
├── src/docgen/
│   ├── a2a_agents/        # 5 A2A agent services
│   ├── mcp_clients/       # MCP servers (GitHub, TestRail, Documents)
│   ├── agents/            # 5 LangGraph agents (extraction prompts)
│   └── prompts/           # Shared prompts: section_writer.txt, section_rules.txt
├── ui/app.py              # Streamlit front end
├── evals/                 # promptfoo evaluation configs
├── config/                # configuration
├── scripts/               # test & utility scripts
├── Dockerfile
├── docker-compose.yml     # 10 services
└── pyproject.toml / uv.lock
```

## 10. Running Locally

**Prerequisites:** Docker + Docker Compose, API keys for Groq, GitHub, Atlassian and TestRail.

```bash
git clone https://github.com/Yash1-23/document-generation.git
cd document-generation
mkdir -p data output
docker compose up -d --build
```

Open http://localhost:8501

### Services

| Service | Port | Role |
|---|---:|---|
| ui | 8501 | Streamlit app |
| github-mcp | 8002 | GitHub MCP server |
| testrail-mcp | 8003 | TestRail MCP server |
| documents-mcp | 8005 | Documents MCP server |
| github / atlassian / testrail / jira / documents | 9001–9005 | A2A agents (internal) |
| qdrant | 6333 | Vector database |

## 11. Commands

### Run everything with Docker (recommended)

```bash
docker compose up -d --build        # build and start all 10 services

docker compose ps                   # check every service is Up

docker compose logs -f              # follow all logs

docker compose logs -f documents-mcp   # follow one service

docker compose restart jira         # restart one service

docker compose down                 # stop everything
```

### Run services locally without Docker

Install dependencies once:

```bash
uv sync
```

Start each service in its own terminal, in this order.

### 1. Vector database

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 2. MCP server

```bash
uv run python -m docgen.mcp_clients.atlassian_mcp_server   # Atlassian MCP remote hosted by Atlssian ; used by the confulence and jira agents
uv run python -m docgen.mcp_clients.github_mcp_server     # :8002
uv run python -m docgen.mcp_clients.testrail_mcp_server   # :8003
uv run python -m docgen.mcp_clients.documents_server      # :8005
```

Confluence and Jira are reached through the Atlassian MCP server, so there is no local server for them.

### 3. A2A agents

```bash
uv run python -m docgen.a2a_agents.github_a2a       # :9001
uv run python -m docgen.a2a_agents.atlassian_a2a    # :9002
uv run python -m docgen.a2a_agents.testrail_a2a     # :9003
uv run python -m docgen.a2a_agents.jira_a2a         # :9004
uv run python -m docgen.a2a_agents.document_a2a     # :9005
```

### 4. UI

```bash
uv run streamlit run ui/app.py --server.port 8501
```

Open http://localhost:8501

When running outside Docker, point services at localhost instead of Docker service names, for example GITHUB_MCP_URL=http://localhost:8002/mcp and GITHUB_A2A_URL=http://localhost:9001. 

## Evaluation

From the project root:

```bash
npx promptfoo eval -c evals/promptfooconfig.yaml --env-file .env
npx promptfoo eval -c evals/agents_promptfooconfig.yaml --env-file .env
npx promptfoo view                  # open results in the browser
```

The writer gate needs GOOGLE_API_KEY (writer) and GROQ_API_KEY (grader) in .env.

## 12. Deployment (AWS EC2)

- Ubuntu 24.04 on m7i-flex.large (2 vCPU, 8 GB)
- Docker Compose runs all 10 services; services talk to each other by service name on the Docker network
- Only port 8501 is open to the public; MCP servers, agents and Qdrant stay internal
- Secrets live in .env on the server and are never committed

## 13. Demo

Demo product: QuickBite v2.4 Release (a food-delivery app: one-tap UPI checkout + live order tracking) — Confluence pages, a GitHub repo, Jira tickets, TestRail cases are combined into one technical document.

Example output footer:

### How this document was generated

Generated: 2026-12-15 23:41 IST

Writer: orchestrator-2 (gemini-3.8-flash)

Agent: github (openai/gpt-oss-120b, 4 steps, 17 findings)

Agent: jira (gemini-3.1-flash-lite, 2 steps, 21 findings)

Agent: testrail (gemini-3.5-flash-lite, 8 steps, 7 findings)

Agent: atlassian (qwen/qwen3.8-27b, 6 steps, 46 findings)

Each agent runs on a different model, chosen per agent to spread load across free-tier limits.
Statement carries a citation like `[3]` that links to the Confluence page, Jira ticket,
GitHub file or TestRail case it came from.

<img width="2826" height="1536" alt="Screenshot 2026-12-17 191500" src="https://github.com/user-attachments/assets/810e4e76-5b06-4858-a77c-342b96b7f6c6" />
<img width="2852" height="1536" alt="Screenshot 2026-12-17 191519" src="https://github.com/user-attachments/assets/3dbdacea-ca34-4a1c-af6f-2217f8bce9ee" />
