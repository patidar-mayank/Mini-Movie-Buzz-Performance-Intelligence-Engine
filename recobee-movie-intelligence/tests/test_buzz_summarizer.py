from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm import buzz_summarizer


def test_call_groq_uses_langchain_chat_model(monkeypatch):
    captured = {}

    class FakeChatGroq:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def invoke(self, messages):
            captured["messages"] = messages
            return SimpleNamespace(content="  Grounded summary.  ")

    monkeypatch.setattr("langchain_groq.ChatGroq", FakeChatGroq)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    result = buzz_summarizer._call_groq({"movie_name": "Test Movie"})

    assert result == "Grounded summary."
    assert captured["kwargs"]["api_key"] == "test-key"
    assert captured["kwargs"]["model"] == buzz_summarizer.cfg["llm"]["model"]
    assert captured["kwargs"]["model_kwargs"] == {
        "max_completion_tokens": buzz_summarizer.cfg["llm"]["max_completion_tokens"],
        "reasoning_effort": buzz_summarizer.cfg["llm"]["reasoning_effort"],
        "reasoning_format": buzz_summarizer.cfg["llm"]["reasoning_format"],
    }
    assert captured["messages"][0] == ("system", buzz_summarizer.SYSTEM_PROMPT)
    assert captured["messages"][1][0] == "human"
    assert "Test Movie" in captured["messages"][1][1]


def test_overlong_llm_response_is_trimmed_without_mock_fallback(monkeypatch):
    movie = {
        "movie_name": "Test Movie",
        "buzz_score": 0.82,
        "buzz_label": "High",
        "imdb_rating": 8.5,
        "num_votes": 1000,
    }
    response = "Buzz score is 0.82. " + (
        "Audience interest remains strong across genres. " * 12
    )
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(buzz_summarizer, "_call_groq", lambda _: response)

    result = buzz_summarizer.generate_buzz_summary(movie)

    assert result["source"] == "groq"
    assert result["quality_ok"] is True
    assert len(result["summary"]) <= 500
    assert result["summary"].endswith(".")
    assert "0.82" in result["summary"]


def test_overlong_summary_without_sentence_boundary_is_word_trimmed():
    summary = "Buzz score 0.82 " + "word " * 120

    trimmed = buzz_summarizer._limit_summary_length(summary)

    assert len(trimmed) <= 500
    assert trimmed.endswith("...")


def test_empty_llm_response_uses_valid_mock_fallback(monkeypatch, caplog):
    movie = {
        "movie_name": "Test Movie",
        "buzz_score": 0.82,
        "buzz_label": "High",
        "imdb_rating": 8.5,
        "num_votes": 1000,
    }
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(buzz_summarizer, "_call_groq", lambda _: "")

    result = buzz_summarizer.generate_buzz_summary(movie)

    assert result["source"] == "mock"
    assert result["quality_ok"] is True
    assert 50 <= len(result["summary"]) <= 500
    assert "LLM returned an empty summary" in caplog.text
    assert "Quality check failed" not in caplog.text


def test_too_short_llm_response_uses_valid_mock_fallback(monkeypatch, caplog):
    movie = {
        "movie_name": "Test Movie",
        "buzz_score": 0.82,
        "buzz_label": "High",
        "imdb_rating": 8.5,
        "num_votes": 1000,
    }
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(buzz_summarizer, "_call_groq", lambda _: "Only 23 characters.")

    result = buzz_summarizer.generate_buzz_summary(movie)

    assert result["source"] == "mock"
    assert result["quality_ok"] is True
    assert 50 <= len(result["summary"]) <= 500
    assert "Quality check failed: Length" in caplog.text
