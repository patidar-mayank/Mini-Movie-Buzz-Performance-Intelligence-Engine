"""
Fetch real trailer view & like counts from YouTube Data API v3.
Source: https://developers.google.com/youtube/v3
Terms:  https://developers.google.com/youtube/terms/api-services-terms-of-service
Attribution: YouTube Data API v3
Access date: 2025

Quota: YouTube Data API free tier = 10,000 units/day.
       videos.list costs 1 unit per call.
       We batch up to 50 video IDs per request to stay well within quota.
"""
import time
import requests
from src.config import load_config, get_env, get_logger

log = get_logger(__name__)
cfg = load_config()

YOUTUBE_API_URL = "https://www.googleapis.com/youtube/v3/videos"
BATCH_SIZE = 50   # YouTube allows up to 50 IDs per request


def extract_youtube_ids(tmdb_videos: dict) -> list[str]:
    """
    Extract YouTube video IDs of official trailers from TMDB videos response.
    Only picks videos hosted on YouTube (site == 'YouTube').
    """
    results = tmdb_videos.get("results", [])
    return [
        v["key"]
        for v in results
        if v.get("site") == "YouTube"
        and v.get("type") == "Trailer"
        and v.get("official")
        and v.get("key")
    ]


def fetch_youtube_stats(video_ids: list[str]) -> dict[str, dict]:
    """
    Fetch viewCount and likeCount for a list of YouTube video IDs.
    Returns dict: {video_id: {"view_count": int, "like_count": int}}
    Batches requests in groups of 50 to minimize quota usage.
    """
    if not video_ids:
        return {}

    api_key = get_env("YOUTUBE_API_KEY", required=True)
    stats: dict[str, dict] = {}

    for i in range(0, len(video_ids), BATCH_SIZE):
        batch = video_ids[i: i + BATCH_SIZE]
        params = {
            "part": "statistics",
            "id": ",".join(batch),
            "key": api_key,
        }
        try:
            r = requests.get(YOUTUBE_API_URL, params=params, timeout=10)
            r.raise_for_status()
            items = r.json().get("items", [])
            for item in items:
                vid_id = item["id"]
                s = item.get("statistics", {})
                stats[vid_id] = {
                    "view_count": int(s.get("viewCount", 0)),
                    "like_count": int(s.get("likeCount", 0)),
                }
            log.info("YouTube stats fetched for %d/%d IDs", len(items), len(batch))
        except requests.RequestException as e:
            log.error("YouTube API request failed for batch starting %d: %s", i, e)
        time.sleep(0.1)   # small sleep to be polite

    return stats


def aggregate_trailer_stats(video_ids: list[str], yt_stats: dict[str, dict]) -> tuple[int, int]:
    """
    Sum view_count and like_count across all trailers for one movie.
    Returns (total_views, total_likes).
    """
    total_views = sum(yt_stats.get(vid, {}).get("view_count", 0) for vid in video_ids)
    total_likes = sum(yt_stats.get(vid, {}).get("like_count", 0) for vid in video_ids)
    return total_views, total_likes


def enrich_movies_with_youtube(enriched_movies: list[dict]) -> list[dict]:
    """
    Given a list of TMDB-enriched movie dicts (with videos field),
    fetch real YouTube stats and attach trailer_views + trailer_likes.

    Strategy:
      1. Collect all unique YouTube video IDs across all movies.
      2. Batch-fetch stats in one pass (minimizes quota usage).
      3. Attach aggregated stats back to each movie.
    """
    # Step 1: collect all unique video IDs and map movie → its video IDs
    movie_video_map: dict[int, list[str]] = {}
    all_video_ids: list[str] = []

    for movie in enriched_movies:
        mid = movie.get("id")
        videos = movie.get("videos", {})
        yt_ids = extract_youtube_ids(videos)
        movie_video_map[mid] = yt_ids
        all_video_ids.extend(yt_ids)

    unique_ids = list(set(all_video_ids))
    log.info("Total unique YouTube trailer IDs to fetch: %d", len(unique_ids))

    # Step 2: batch fetch all stats
    if unique_ids:
        yt_stats = fetch_youtube_stats(unique_ids)
    else:
        log.warning("No YouTube trailer IDs found — trailer_views/likes will be 0")
        yt_stats = {}

    # Step 3: attach stats to each movie
    for movie in enriched_movies:
        mid = movie.get("id")
        vid_ids = movie_video_map.get(mid, [])
        views, likes = aggregate_trailer_stats(vid_ids, yt_stats)
        movie["_yt_trailer_views"] = views
        movie["_yt_trailer_likes"] = likes
        movie["_yt_trailer_ids"] = vid_ids

    log.info("YouTube enrichment complete for %d movies", len(enriched_movies))
    return enriched_movies
