"""All LLM creation lives here: model per agent, rate limiting, fallbacks, structured output mode.

Model names starting with "gemini" go to Google; every other name goes to Groq.

Rule: every agent gets its OWN model. Groq and Gemini rate limits are per model
(per org / per project), and each agent runs in its own process with its own
limiter, so two agents on one model would split one quota and double the rate.
A startup check enforces this.

The real bottleneck on free tiers is tokens per minute, not requests, so this
file also caps output tokens, keeps gpt-oss reasoning low, and offers
clip_tool_output() to shrink tool results before they go back into the loop.
"""

import os

from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_groq import ChatGroq

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY is missing from .env")


# ---------------------------------------------------------------------------
# Model choice
# ---------------------------------------------------------------------------

# Primary model per agent. All five run in parallel, so all five must differ.
# The agent loop and the extract step of one agent run one after another,
# so they share that agent's model safely.
AGENT_MODELS = {
     "atlassian": os.getenv("ATLASSIAN_MODEL", "qwen/qwen3.8-27b"),
    "github":    os.getenv("GITHUB_MODEL",    "openai/gpt-oss-120b"),
    "testrail":  os.getenv("TESTRAIL_MODEL",  "gemini-3.5-flash-lite"),
    "documents": os.getenv("DOCUMENTS_MODEL", "openai/gpt-oss-20b"),
    "jira":      os.getenv("JIRA_MODEL",      "gemini-3.1-flash-lite"),
}

# The writer runs only after every agent has finished (fan-in), so it may reuse
# an agent's model without competing with it.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")       # writer (primary)
WRITER_MODEL = os.getenv("WRITER_MODEL", "openai/gpt-oss-120b")    # writer fallback: MUST be a Groq model

_values = list(AGENT_MODELS.values())
_shared = sorted({m for m in _values if _values.count(m) > 1})
if _shared:
    raise RuntimeError(
        f"These models are used by more than one agent and would share a rate limit: {_shared}. "
        "Give every agent its own model in .env.")

if WRITER_MODEL.startswith("gemini"):
    raise RuntimeError("WRITER_MODEL is the Groq fallback for the writer; it cannot be a Gemini model")


# ---------------------------------------------------------------------------
# Limits (all overridable from .env)
# ---------------------------------------------------------------------------

# Requests per second per model. GROQ_REQUESTS_PER_SECOND is still read for old .env files.
LLM_RPS = float(os.getenv("LLM_REQUESTS_PER_SECOND", os.getenv("GROQ_REQUESTS_PER_SECOND", "0.1")))
# Some Gemini free-tier models allow only 5 requests/minute, so Gemini goes slower by default.
GEMINI_RPS = float(os.getenv("GEMINI_REQUESTS_PER_SECOND", "0.07"))   # ~4 per minute

# Output caps per role. On gpt-oss the cap includes reasoning tokens.
MAX_TOKENS = {
    "agent":   int(os.getenv("AGENT_MAX_TOKENS",   "2048")),   # one ReAct step: a tool call or a short answer
    "extract": int(os.getenv("EXTRACT_MAX_TOKENS", "3072")),   # structured findings for one agent
    "writer":  int(os.getenv("WRITER_MAX_TOKENS",  "4096")),   # one generated document
}

# gpt-oss reasoning tokens count toward tokens-per-minute; keep them low for tool loops.
AGENT_REASONING = os.getenv("AGENT_REASONING_EFFORT", "low")
WRITER_REASONING = os.getenv("WRITER_REASONING_EFFORT", "medium")

# Gemini 3.x counts thinking tokens in the output budget, so a small cap cuts
# structured JSON off mid-way. Gemini calls get at least this many output tokens.
GEMINI_MIN_OUTPUT_TOKENS = int(os.getenv("GEMINI_MIN_OUTPUT_TOKENS", "8192"))

# Longest tool result (in characters) fed back into an agent loop.
TOOL_OUTPUT_CHARS = int(os.getenv("TOOL_OUTPUT_MAX_CHARS", "3000"))


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

_limiters: dict[str, InMemoryRateLimiter] = {}


def _is_gemini(model: str) -> bool:
    """True if this model name belongs to Google Gemini rather than Groq."""
    return model.startswith("gemini")


def _supports_reasoning_effort(model: str) -> bool:
    """Only the gpt-oss models on Groq accept low/medium/high reasoning_effort."""
    return "gpt-oss" in model


def _limiter(model: str) -> InMemoryRateLimiter:
    """Return the rate limiter for a model, creating it on first use.

    One limiter per model per process. Correct only because each model belongs
    to a single agent process (enforced by the startup check above)."""
    if model not in _limiters:
        rps = GEMINI_RPS if _is_gemini(model) else LLM_RPS
        _limiters[model] = InMemoryRateLimiter(
            requests_per_second=rps, check_every_n_seconds=0.5, max_bucket_size=1)
    return _limiters[model]


def _groq(model: str, **kwargs) -> ChatGroq:
    """Groq chat model: temperature 0, retries, 90s timeout, the model's limiter.
    reasoning_effort is dropped for models that don't support it."""
    if not _supports_reasoning_effort(model):
        kwargs.pop("reasoning_effort", None)
    return ChatGroq(model=model, temperature=0, max_retries=5, timeout=90,
                    rate_limiter=_limiter(model), **kwargs)


def _gemini(model: str, **kwargs):
    """Gemini chat model with the same limiter / retry / timeout settings as Groq."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    kwargs.pop("reasoning_effort", None)
    max_out = kwargs.pop("max_tokens", None) or 0
    kwargs["max_output_tokens"] = max(max_out, GEMINI_MIN_OUTPUT_TOKENS)
    return ChatGoogleGenerativeAI(model=model, temperature=0, max_retries=5, timeout=90,
                                  rate_limiter=_limiter(model), **kwargs)


def _chat(model: str, **kwargs):
    """Create a chat model for any model name: Gemini names go to Google, the rest to Groq."""
    return _gemini(model, **kwargs) if _is_gemini(model) else _groq(model, **kwargs)


def _use_gemini() -> bool:
    """True if a Google API key is configured, i.e. Gemini models can be used."""
    return bool(os.getenv("GOOGLE_API_KEY"))


def _check_model(agent: str, model: str) -> str:
    """Fail early with a clear message if a Gemini model is set without GOOGLE_API_KEY."""
    if _is_gemini(model) and not _use_gemini():
        raise RuntimeError(f"{agent} uses {model} but GOOGLE_API_KEY is missing from .env")
    return model


def _agent_model(agent: str | None) -> str:
    """Return the primary model name for an agent. Raises if the agent name is unknown,
    so a missing agent= argument is caught immediately instead of silently sharing a model."""
    if agent not in AGENT_MODELS:
        raise ValueError(f"role needs agent= one of {list(AGENT_MODELS)}, got {agent!r}")
    return _check_model(agent, AGENT_MODELS[agent])


def _defaults(role: str, kwargs: dict) -> dict:
    """Fill in max_tokens and reasoning_effort for a role unless the caller set them."""
    out = dict(kwargs)
    out.setdefault("max_tokens", MAX_TOKENS[role])
    out.setdefault("reasoning_effort", WRITER_REASONING if role == "writer" else AGENT_REASONING)
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_chat(role: str, agent: str | None = None, **kwargs):
    """Create a plain chat model (no fallback).

    role:  'agent' (tool-calling loop), 'extract' (structured findings), 'writer' (final document).
    agent: required for 'agent' and 'extract'; picks the model from AGENT_MODELS.
    kwargs: extra model settings; they override the role defaults (max_tokens, reasoning_effort)."""
    if role not in MAX_TOKENS:
        raise ValueError(f"unknown role: {role}")
    kwargs = _defaults(role, kwargs)
    if role in ("agent", "extract"):
        return _chat(_agent_model(agent), **kwargs)
    # writer
    if _use_gemini():
        return _gemini(GEMINI_MODEL, **kwargs)
    return _groq(WRITER_MODEL, **kwargs)


def get_structured(role: str, schema, agent: str | None = None, **kwargs):
    """Create a model that returns `schema` objects.

    Groq models use JSON mode; Gemini uses its native structured output.
    For the writer, Gemini is primary and the Groq WRITER_MODEL takes over on errors."""
    def _structured(llm):
        if isinstance(llm, ChatGroq):
            return llm.with_structured_output(schema, method="json_mode")
        return llm.with_structured_output(schema)

    primary = _structured(get_chat(role, agent, **kwargs))
    if role == "writer" and _use_gemini():
        backup = _structured(_groq(WRITER_MODEL, **_defaults("writer", kwargs)))
        return primary.with_fallbacks([backup])     # Gemini 503/429/404 -> Groq takes over
    return primary


def model_for(role: str, agent: str | None = None) -> str:
    """Return the primary model name for a role (used for logs and the 'which model wrote this' line)."""
    if role in ("agent", "extract"):
        return _agent_model(agent)
    return GEMINI_MODEL if _use_gemini() else WRITER_MODEL


def clip_tool_output(text: str, max_chars: int = TOOL_OUTPUT_CHARS) -> str:
    """Shorten a tool result before it goes back into the agent loop.

    Call this in each agent's tool wrapper (Confluence pages, GitHub trees, Jira
    issues, PDFs). Large tool results are the main cause of tokens-per-minute 429s."""
    text = str(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n...[truncated {len(text) - max_chars} characters]"


def is_daily_limit(err: Exception) -> bool:
    """True if an error is a per-day quota (TPD/RPD), which retrying cannot fix.

    Use it in the orchestrator to log which model ran out for the day and skip
    that agent, instead of waiting through retries."""
    msg = str(err).lower()
    return "per day" in msg or "tpd" in msg or "rpd" in msg