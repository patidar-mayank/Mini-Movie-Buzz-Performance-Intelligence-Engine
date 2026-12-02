"""
Transform raw TMDB enriched records into flat, analysis-ready dicts.
Each function is pure and independently testable.
"""
from datetime import datetime, timezone
from src.config import get_logger

log = get_logger(__name__)


def _safe_str(val) -> str:
    return str(val).strip() if val else ""


def _extract_genres(genres: list) -> str:
    return "|".join(g["name"] for g in (genres or []) if g.get("name"))


def _extract_cast(credits: dict, top_n: int = 5) -> str:
    cast = credits.get("cast", [])
    return "|".join(c["name"] for c in cast[:top_n] if c.get("name"))


def _extract_director(credits: dict) -> str:
    crew = credits.get("crew", [])
    directors = [c["name"] for c in crew if c.get("job") == "Director"]
    return directors[0] if directors else ""


def _extract_trailer_count(videos: dict) -> int:
    """Count official YouTube trailers for this movie."""
    results = videos.get("results", [])
    return sum(1 for v in results if v.get("type") == "Trailer" and v.get("official"))


def _extract_trailer_stats(videos: dict, raw: dict) -> tuple[int, int, int]:
    """
    Returns (trailer_views, trailer_likes, trailer_count).
    Uses real YouTube Data API v3 stats when available.
    Falls back to 0 views/likes but always returns trailer_count.
    """
    trailer_count = _extract_trailer_count(videos)
    yt_views = raw.get("_yt_trailer_views")
    yt_likes = raw.get("_yt_trailer_likes")

    if yt_views is not None:
        return int(yt_views), int(yt_likes or 0), trailer_count
    return 0, 0, trailer_count


def transform_record(raw: dict) -> dict:
    """Flatten one raw TMDB+YouTube enriched record into a clean dict."""
    credits = raw.get("credits", {})
    videos = raw.get("videos", {})
    trailer_views, trailer_likes, trailer_count = _extract_trailer_stats(videos, raw)

    # Determine data source tag
    source = "TMDB+YouTube" if raw.get("_yt_trailer_views") is not None else "TMDB"

    return {
        "movie_id": raw["id"],
        "movie_name": _safe_str(raw.get("title")),
        "release_date": _safe_str(raw.get("release_date")),
        "genre": _extract_genres(raw.get("genres", [])),
        "language": _safe_str(raw.get("original_language")),
        "cast": _extract_cast(credits),
        "director": _extract_director(credits),
        "imdb_rating": raw.get("vote_average"),
        "num_votes": raw.get("vote_count"),
        "popularity": raw.get("popularity"),
        "budget": raw.get("budget"),
        "revenue": raw.get("revenue"),
        "runtime": raw.get("runtime"),
        "trailer_views": trailer_views,
        "trailer_likes": trailer_likes,
        "trailer_count": trailer_count,
        "overview": _safe_str(raw.get("overview")),
        "source": source,
        "ingestion_timestamp": datetime.now(timezone.utc).isoformat(),
    }


def transform_batch(records: list[dict]) -> list[dict]:
    transformed, failed = [], []
    for rec in records:
        try:
            transformed.append(transform_record(rec))
        except Exception as e:
            log.error("Transform failed for id=%s: %s", rec.get("id"), e)
            failed.append(rec)
    log.info("Transformed: %d ok, %d failed", len(transformed), len(failed))
    return transformed
