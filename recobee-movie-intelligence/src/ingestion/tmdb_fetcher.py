"""
Fetch movie data from TMDB public API.
Source: https://www.themoviedb.org/documentation/api
Terms:  https://www.themoviedb.org/documentation/api/terms-of-use
Attribution: "This product uses the TMDB API but is not endorsed or certified by TMDB."
Access date: 2025
"""
import time
import requests
from src.config import load_config, get_env, get_logger
from src.ingestion.youtube_fetcher import enrich_movies_with_youtube

log = get_logger(__name__)
cfg = load_config()

BASE_URL = cfg["tmdb"]["base_url"]
SLEEP = cfg["tmdb"]["rate_limit_sleep"]


def _get(endpoint: str, params: dict) -> dict:
    """Single HTTP GET with error logging; returns {} on failure."""
    api_key = get_env("TMDB_API_KEY", required=True)
    params["api_key"] = api_key
    try:
        r = requests.get(f"{BASE_URL}{endpoint}", params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        log.error("TMDB request failed for %s: %s", endpoint, e)
        return {}


def fetch_movie_list(endpoint: str, pages: int) -> list[dict]:
    """Fetch paginated movie list (popular or top_rated)."""
    movies = []
    for page in range(1, pages + 1):
        data = _get(endpoint, {"page": page, "language": "en-US"})
        movies.extend(data.get("results", []))
        time.sleep(SLEEP)
    log.info("Fetched %d movies from %s", len(movies), endpoint)
    return movies


def fetch_movie_details(movie_id: int) -> dict:
    """Fetch full details + credits + videos for one movie."""
    details = _get(f"/movie/{movie_id}", {"append_to_response": "credits,videos"})
    time.sleep(SLEEP)
    return details


def fetch_all_movies() -> list[dict]:
    """
    Collect popular + top-rated movies, enrich each with credits & videos.
    Returns a list of raw enriched dicts.
    """
    popular_pages = cfg["tmdb"]["popular_pages"]
    top_rated_pages = cfg["tmdb"]["top_rated_pages"]

    popular = fetch_movie_list("/movie/popular", popular_pages)
    top_rated = fetch_movie_list("/movie/top_rated", top_rated_pages)

    # Deduplicate by id before expensive detail calls
    seen: set[int] = set()
    unique: list[dict] = []
    for m in popular + top_rated:
        if m.get("id") and m["id"] not in seen:
            seen.add(m["id"])
            unique.append(m)

    log.info("Unique movies to enrich: %d", len(unique))
    enriched = []
    for m in unique:
        detail = fetch_movie_details(m["id"])
        if detail:
            enriched.append(detail)
        else:
            log.warning("Skipping movie_id=%s — detail fetch failed", m.get("id"))

    log.info("Enriched movies collected: %d", len(enriched))

    # Enrich with real YouTube trailer stats (views + likes)
    enriched = enrich_movies_with_youtube(enriched)
    return enriched
