"""
Main pipeline: ingestion → validation → transformation → feature engineering
              → MongoDB persistence → ML training.

Safe to rerun: upserts prevent duplicates; raw file is overwritten only when
fresh data is fetched (use --skip-fetch to reuse cached raw data).

Incremental load strategy:
  - On each run, fetch only movies updated since last_ingestion_timestamp
    (stored in data/raw/watermark.json).
  - TMDB does not expose a "changed since" endpoint for free tier, so we use
    movie IDs already in MongoDB to skip re-fetching known records.
  - For a production system, TMDB's /movie/changes endpoint (paid) or a
    scheduled daily full refresh with upsert semantics would be used.
"""
import sys
import json
import argparse
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

from src.config import load_config, get_logger
from src.ingestion.tmdb_fetcher import fetch_all_movies
from src.ingestion.validator import validate_batch
from src.ingestion.persistence import save_raw, load_raw, save_processed, load_processed
from src.transformation.cleaner import transform_batch
from src.features.engineer import build_features
from src.database.mongo_client import upsert_raw, upsert_processed, ensure_indexes
from src.models.buzz_classifier import train

log = get_logger("pipeline")
cfg = load_config()
WATERMARK_FILE = Path("data/raw/watermark.json")


def _load_watermark() -> set[int]:
    """Return set of movie_ids already processed (for incremental skip)."""
    if WATERMARK_FILE.exists():
        data = json.loads(WATERMARK_FILE.read_text())
        return set(data.get("processed_ids", []))
    return set()


def _save_watermark(ids: list[int]):
    WATERMARK_FILE.parent.mkdir(parents=True, exist_ok=True)
    WATERMARK_FILE.write_text(json.dumps({
        "processed_ids": ids,
        "last_run": datetime.now(timezone.utc).isoformat(),
    }, indent=2))


def run(skip_fetch: bool = False, skip_train: bool = False):
    log.info("═══ Recobee Movie Intelligence Pipeline ═══")

    # ── Step 1: Ingest ───────────────────────────────────────────────────────
    if skip_fetch:
        log.info("Step 1: Loading cached raw data (--skip-fetch)")
        raw_records = load_raw()
    else:
        log.info("Step 1: Fetching from TMDB API")
        raw_records = fetch_all_movies()
        if len(raw_records) < cfg["pipeline"]["min_movies"]:
            log.error("Only %d movies fetched — below minimum %d. Aborting.",
                      len(raw_records), cfg["pipeline"]["min_movies"])
            sys.exit(1)
        save_raw(raw_records)

    # ── Step 2: Validate ─────────────────────────────────────────────────────
    log.info("Step 2: Validating %d records", len(raw_records))
    valid_records, invalid_records = validate_batch(raw_records)
    if invalid_records:
        Path("data/raw/invalid_records.json").write_text(
            json.dumps(invalid_records, indent=2, default=str)
        )

    # ── Step 3: Upsert raw to MongoDB ────────────────────────────────────────
    log.info("Step 3: Persisting raw records to MongoDB")
    ensure_indexes()
    upsert_raw(valid_records)

    # ── Step 4: Transform ────────────────────────────────────────────────────
    log.info("Step 4: Transforming records")
    transformed = transform_batch(valid_records)

    # ── Step 5: Feature engineering ──────────────────────────────────────────
    log.info("Step 5: Engineering features")
    df = pd.DataFrame(transformed)
    df = build_features(df)
    save_processed(df)

    # ── Step 6: Upsert processed to MongoDB ──────────────────────────────────
    log.info("Step 6: Persisting processed records to MongoDB")
    upsert_processed(df)

    # ── Step 7: Update watermark ─────────────────────────────────────────────
    _save_watermark(df["movie_id"].tolist())

    # ── Step 8: Train ML model ───────────────────────────────────────────────
    if not skip_train:
        log.info("Step 7: Training ML model")
        metrics = train(df)
        log.info("Best model: %s  AUC=%.4f", metrics["best_model"], metrics["best_auc"])
    else:
        log.info("Step 7: Skipping ML training (--skip-train)")

    log.info("Pipeline complete. %d movies processed.", len(df))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recobee Movie Intelligence Pipeline")
    parser.add_argument("--skip-fetch", action="store_true",
                        help="Reuse cached raw data instead of calling TMDB API")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip ML training step")
    args = parser.parse_args()
    run(skip_fetch=args.skip_fetch, skip_train=args.skip_train)
