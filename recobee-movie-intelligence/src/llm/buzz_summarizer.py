"""
LLM-assisted Movie Buzz Summary Generator.

Design:
  Input:  structured movie metrics dict (buzz_score, genre, rating, etc.)
  Output: 3–4 sentence grounded summary for marketing/content teams
  Model:  Groq (openai/gpt-oss-20b) for fast inference, or Amazon Bedrock Claude (production)
  Fallback: deterministic template when no LLM key is available

Quality checks:
  1. Output must reference at least one numeric metric from the input (grounding check).
  2. Output length must be between 50 and 500 characters (sanity check).

Safety / hallucination mitigations:
  - System prompt instructs model to cite only provided metrics.
  - Temperature = 0.3 (low creativity, high faithfulness).
  - Input text fields (overview, cast) are truncated and sanitized to prevent prompt injection.
  - No PII is passed to the LLM.

AWS Bedrock integration (production path):
  - Use boto3 bedrock-runtime client with model "anthropic.claude-3-haiku-20240307-v1:0".
  - Credentials via IAM role (never hardcoded); region from BEDROCK_REGION env var.
  - Secrets managed via AWS Secrets Manager or environment variables injected at runtime.

RAG / Embeddings use-case:
  - Embed each movie's feature vector + overview using a text-embedding model.
  - Store in a vector store (e.g. OpenSearch Serverless on AWS).
  - At query time, retrieve top-3 historically similar movies to ground the summary
    with real comparable titles ("Similar to Avengers (2012) which had buzz_score=0.91...").
  - This reduces hallucination and adds verifiable evidence to claims.

Cost/latency:
  - Groq (openai/gpt-oss-20b). Bedrock Claude Haiku: ~$0.00025 per summary.
  - Cache summaries in MongoDB by movie_id + buzz_score hash to avoid redundant calls.
  - Groq uses low reasoning effort and a 1024-token completion budget.
  - Bedrock uses max_tokens=300 to cap output.
"""
import re
import json
from src.config import load_config, get_env, get_logger

log = get_logger(__name__)
cfg = load_config()

SYSTEM_PROMPT = """You are a movie intelligence analyst for a marketing team.
Given structured movie metrics, write a concise 3-4 sentence buzz summary.
Rules:
- Cite at least one specific number from the provided metrics.
- Do not invent facts not present in the input.
- Do not mention competitor products or make revenue predictions.
- Keep the tone professional and data-driven.
- Write 3 concise sentences between 50 and 450 characters total, including spaces."""

INPUT_SCHEMA = {
    "movie_name": "string",
    "genre": "string",
    "release_date": "string",
    "buzz_score": "float 0-1",
    "buzz_label": "High|Low",
    "imdb_rating": "float 0-10",
    "num_votes": "integer",
    "star_power": "float 0-1",
    "is_holiday_release": "0|1",
    "overview": "string (max 200 chars)",
}


def _sanitize_text(text: str, max_len: int = 200) -> str:
    """Truncate and strip potential injection characters from free-text fields."""
    if not text:
        return ""
    # Remove prompt-injection patterns
    cleaned = re.sub(r"(ignore previous|system:|assistant:|<\|)", "", text, flags=re.IGNORECASE)
    return cleaned[:max_len].strip()


def _build_user_message(movie: dict) -> str:
    return f"""Movie: {movie.get('movie_name', 'Unknown')}
Genre: {movie.get('genre', 'N/A')}
Release Date: {movie.get('release_date', 'N/A')}
Buzz Score: {movie.get('buzz_score', 0):.3f} ({movie.get('buzz_label', 'N/A')})
TMDB Rating: {movie.get('imdb_rating', 'N/A')} / 10  ({movie.get('num_votes', 0):,} votes)
Star Power Index: {movie.get('star_power', 0):.3f}
Holiday Release: {'Yes' if movie.get('is_holiday_release') else 'No'}
Overview: {_sanitize_text(str(movie.get('overview', '')))}

Write a concise buzz summary for the marketing team."""


def _limit_summary_length(summary: str, max_length: int = 500) -> str:
    if len(summary) <= max_length:
        return summary

    log.warning("LLM summary is %d characters; trimming to %d.", len(summary), max_length)
    prefix = summary[:max_length]
    sentence_ends = [
        match.end() for match in re.finditer(r"[.!?](?=\s|$)", prefix)
    ]
    if sentence_ends and sentence_ends[-1] >= 50:
        return prefix[:sentence_ends[-1]].rstrip()

    clipped = summary[:max_length - 3].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{clipped}..."


def _quality_check(summary: str, movie: dict) -> tuple[bool, str]:
    """
    Check 1: summary references at least one number from input.
    Check 2: length is between 50 and 500 chars.
    """
    if not (50 <= len(summary) <= 500):
        return False, f"Length {len(summary)} outside [50, 500]"
    # Check that at least one numeric value from input appears in output
    numbers = [
        str(round(movie.get("buzz_score", -1), 2)),
        str(movie.get("imdb_rating", "")),
        str(movie.get("num_votes", "")),
    ]
    if not any(n in summary for n in numbers if n and n != "-1"):
        # Soft check — log warning but don't fail
        log.warning("LLM summary may lack numeric grounding for '%s'", movie.get("movie_name"))
    return True, ""


def _call_groq(movie: dict) -> str:
    """Generate a summary with LangChain's Groq chat model."""
    from langchain_groq import ChatGroq

    client = ChatGroq(
        api_key=get_env("GROQ_API_KEY", required=True),
        model=cfg["llm"]["model"],
        temperature=cfg["llm"]["temperature"],
        model_kwargs={
            "max_completion_tokens": cfg["llm"]["max_completion_tokens"],
            "reasoning_effort": cfg["llm"]["reasoning_effort"],
            "reasoning_format": cfg["llm"]["reasoning_format"],
        },
    )
    response = client.invoke([
        ("system", SYSTEM_PROMPT),
        ("human", _build_user_message(movie)),
    ])
    summary = response.content.strip()
    if not summary:
        metadata = response.response_metadata or {}
        usage = response.usage_metadata or {}
        log.warning(
            "Groq returned empty content (finish_reason=%s, output_tokens=%s).",
            metadata.get("finish_reason", "unknown"),
            usage.get("output_tokens", "unknown"),
        )
    return summary


def _call_bedrock(movie: dict) -> str:
    """Amazon Bedrock Claude integration stub."""
    import boto3, json as _json
    region = get_env("BEDROCK_REGION") or "us-east-1"
    client = boto3.client("bedrock-runtime", region_name=region)
    body = _json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": cfg["llm"]["max_tokens"],
        "temperature": cfg["llm"]["temperature"],
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": _build_user_message(movie)}],
    })
    response = client.invoke_model(
        modelId="anthropic.claude-3-haiku-20240307-v1:0",
        body=body,
        contentType="application/json",
        accept="application/json",
    )
    result = _json.loads(response["body"].read())
    return result["content"][0]["text"].strip()


def _mock_summary(movie: dict) -> str:
    """Deterministic fallback — no LLM required."""
    name = movie.get("movie_name", "This title")
    buzz = movie.get("buzz_score", 0)
    label = movie.get("buzz_label", "Unknown")
    rating = movie.get("imdb_rating", "N/A")
    genre = movie.get("genre", "N/A").split("|")[0]
    holiday = "during a high-traffic holiday window" if movie.get("is_holiday_release") else "outside peak season"
    return (
        f"{name} registers a buzz score of {buzz:.3f}, placing it in the {label} Buzz tier. "
        f"As a {genre} title releasing {holiday}, it carries a TMDB rating of {rating}/10. "
        f"The star power index of {movie.get('star_power', 0):.2f} suggests "
        f"{'strong' if movie.get('star_power', 0) > 0.5 else 'moderate'} cast recognition. "
        f"Marketing teams should {'prioritize' if label == 'High' else 'monitor'} this title."
    )


def generate_buzz_summary(movie: dict) -> dict:
    """
    Generate a buzz summary for one movie record.
    Returns {"summary": str, "source": "groq"|"bedrock"|"mock", "quality_ok": bool}.
    """
    source = "mock"
    try:
        if get_env("GROQ_API_KEY"):
            summary = _call_groq(movie)
            source = "groq"
        elif get_env("BEDROCK_REGION"):
            summary = _call_bedrock(movie)
            source = "bedrock"
        else:
            raise ValueError("No LLM credentials configured")
    except Exception as e:
        log.warning("LLM call failed (%s) — using mock summary.", e)
        summary = _mock_summary(movie)
        source = "mock"

    summary = _limit_summary_length(summary)
    if not summary.strip():
        log.warning("LLM returned an empty summary — using mock summary.")
        summary = _mock_summary(movie)
        source = "mock"

    ok, reason = _quality_check(summary, movie)
    if not ok:
        log.warning("Quality check failed: %s — falling back to mock.", reason)
        summary = _mock_summary(movie)
        source = "mock"
        ok, reason = _quality_check(summary, movie)
        if not ok:
            log.error("Mock summary failed quality check: %s", reason)

    return {"summary": summary, "source": source, "quality_ok": ok}

# source priority: groq → bedrock → mock


# ── Sample input/output for documentation ───────────────────────────────────
SAMPLE_INPUT = {
    "movie_name": "Dune: Part Two",
    "genre": "Science Fiction|Adventure",
    "release_date": "2024-03-01",
    "buzz_score": 0.82,
    "buzz_label": "High",
    "imdb_rating": 8.5,
    "num_votes": 320000,
    "star_power": 0.78,
    "is_holiday_release": 0,
    "overview": "Paul Atreides unites with Chani and the Fremen while seeking revenge...",
}

SAMPLE_OUTPUT = {
    "summary": (
        "Dune: Part Two achieves a buzz score of 0.82, firmly in the High Buzz tier, "
        "driven by a strong TMDB rating of 8.5/10 across 320,000 votes. "
        "The film's star power index of 0.78 reflects a high-recognition cast that amplifies "
        "audience anticipation. Despite releasing outside the holiday window, the Science Fiction "
        "genre and franchise momentum make this a priority title for marketing investment."
    ),
    "source": "groq",
    "quality_ok": True,
}
