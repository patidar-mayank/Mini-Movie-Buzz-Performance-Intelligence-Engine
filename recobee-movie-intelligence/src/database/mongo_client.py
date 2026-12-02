"""
MongoDB data layer.
Uses MONGO_URI env var (Atlas or local). Falls back gracefully if unavailable.

Schema design:
  movies_raw        — one doc per raw TMDB response, keyed on movie_id
  movies_processed  — one doc per processed+featured record, keyed on movie_id

Indexes (created on first run):
  movies_raw:       movie_id (unique), release_date, language
  movies_processed: movie_id (unique), primary_genre, release_month, buzz_score
"""
import pandas as pd
from datetime import datetime, timezone
from src.config import load_config, get_env, get_logger

log = get_logger(__name__)
cfg = load_config()

try:
    from pymongo import MongoClient, UpdateOne, ASCENDING, DESCENDING
    from pymongo.errors import ConnectionFailure, BulkWriteError
    MONGO_AVAILABLE = True
except ImportError:
    MONGO_AVAILABLE = False


def _get_client():
    uri = get_env("MONGO_URI") or "mongodb://localhost:27017"
    client = MongoClient(uri, serverSelectionTimeoutMS=3000)
    client.admin.command("ping")   # fast connectivity check
    return client


def _get_collections():
    client = _get_client()
    db = client[cfg["mongodb"]["db_name"]]
    return db[cfg["mongodb"]["raw_collection"]], db[cfg["mongodb"]["processed_collection"]]


def ensure_indexes():
    """Create indexes for common query patterns. Safe to call repeatedly."""
    if not MONGO_AVAILABLE:
        return
    try:
        raw_col, proc_col = _get_collections()
        raw_col.create_index([("movie_id", ASCENDING)], unique=True, background=True)
        raw_col.create_index([("release_date", ASCENDING)], background=True)
        raw_col.create_index([("language", ASCENDING)], background=True)

        proc_col.create_index([("movie_id", ASCENDING)], unique=True, background=True)
        proc_col.create_index([("primary_genre", ASCENDING)], background=True)
        proc_col.create_index([("release_month", ASCENDING)], background=True)
        proc_col.create_index([("buzz_score", DESCENDING)], background=True)
        log.info("MongoDB indexes ensured.")
    except Exception as e:
        log.warning("Could not create indexes: %s", e)


def upsert_raw(records: list[dict]) -> int:
    """Upsert raw records by movie_id. Returns count of upserted docs."""
    if not MONGO_AVAILABLE:
        log.warning("pymongo not available — skipping raw upsert")
        return 0
    try:
        raw_col, _ = _get_collections()
        ops = [
            UpdateOne(
                {"movie_id": r["id"]},
                {"$set": {**r, "movie_id": r["id"], "_upserted_at": datetime.now(timezone.utc)}},
                upsert=True,
            )
            for r in records
        ]
        result = raw_col.bulk_write(ops, ordered=False)
        count = result.upserted_count + result.modified_count
        log.info("Raw upsert: %d affected", count)
        return count
    except Exception as e:
        log.error("Raw upsert failed: %s", e)
        return 0


def upsert_processed(df: pd.DataFrame) -> int:
    """Upsert processed feature records by movie_id."""
    if not MONGO_AVAILABLE:
        log.warning("pymongo not available — skipping processed upsert")
        return 0
    try:
        _, proc_col = _get_collections()
        records = df.to_dict(orient="records")
        ops = [
            UpdateOne(
                {"movie_id": r["movie_id"]},
                {"$set": {**r, "_upserted_at": datetime.now(timezone.utc)}},
                upsert=True,
            )
            for r in records
        ]
        result = proc_col.bulk_write(ops, ordered=False)
        count = result.upserted_count + result.modified_count
        log.info("Processed upsert: %d affected", count)
        return count
    except Exception as e:
        log.error("Processed upsert failed: %s", e)
        return 0


# ── Queries ──────────────────────────────────────────────────────────────────

def query_top_buzz(n: int = 10) -> list[dict]:
    """Q1: Top-N movies by buzz_score."""
    try:
        _, proc_col = _get_collections()
        return list(proc_col.find({}, {"_id": 0}).sort("buzz_score", DESCENDING).limit(n))
    except Exception as e:
        log.error("query_top_buzz failed: %s", e)
        return []


def query_by_genre(genre: str) -> list[dict]:
    """Q2: All movies where primary_genre matches (case-insensitive)."""
    try:
        _, proc_col = _get_collections()
        return list(proc_col.find(
            {"primary_genre": {"$regex": genre, "$options": "i"}},
            {"_id": 0}
        ))
    except Exception as e:
        log.error("query_by_genre failed: %s", e)
        return []


def query_by_language(language: str) -> list[dict]:
    """Q3: Movies filtered by original language code (e.g. 'en', 'hi')."""
    try:
        _, proc_col = _get_collections()
        return list(proc_col.find({"language": language}, {"_id": 0}))
    except Exception as e:
        log.error("query_by_language failed: %s", e)
        return []


def aggregation_genre_avg_buzz() -> list[dict]:
    """
    Aggregation pipeline: average buzz_score and count per primary_genre,
    sorted by avg_buzz descending.
    """
    try:
        _, proc_col = _get_collections()
        pipeline = [
            {"$group": {
                "_id": "$primary_genre",
                "avg_buzz": {"$avg": "$buzz_score"},
                "avg_rating": {"$avg": "$imdb_rating"},
                "count": {"$sum": 1},
            }},
            {"$sort": {"avg_buzz": -1}},
            {"$project": {"genre": "$_id", "avg_buzz": 1, "avg_rating": 1, "count": 1, "_id": 0}},
        ]
        return list(proc_col.aggregate(pipeline))
    except Exception as e:
        log.error("aggregation_genre_avg_buzz failed: %s", e)
        return []


def load_processed_from_mongo() -> pd.DataFrame:
    """Load all processed records from MongoDB into a DataFrame."""
    try:
        _, proc_col = _get_collections()
        records = list(proc_col.find({}, {"_id": 0}))
        return pd.DataFrame(records)
    except Exception as e:
        log.error("load_processed_from_mongo failed: %s", e)
        return pd.DataFrame()
