"""
AWS Lambda Function — Recobee Movie Intelligence Pipeline
Trigger: S3 PutObject on raw/movies_raw.json
Flow:    S3 raw/ → validate → transform → feature engineering → S3 processed/ + MongoDB Atlas

CloudWatch logs are automatically captured for every print/exception.
"""
import io
import json
import logging
import os
from datetime import datetime, timezone

import boto3
import numpy as np
import pandas as pd

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")

REQUIRED_FIELDS = ["id", "title", "release_date"]
HOLIDAY_MONTHS = [11, 12, 6, 7]
BUZZ_THRESHOLD = 0.5


# ── Validation ───────────────────────────────────────────────────────────────

def validate_batch(records):
    valid, invalid = [], []
    seen = set()
    for rec in records:
        mid = rec.get("id")
        missing = [f for f in REQUIRED_FIELDS if not rec.get(f)]
        if missing:
            logger.warning("INVALID record id=%s missing=%s", mid, missing)
            invalid.append({**rec, "_error": f"missing {missing}"})
            continue
        if not isinstance(mid, int):
            logger.warning("INVALID record id=%s not integer", mid)
            invalid.append({**rec, "_error": "id not integer"})
            continue
        if mid in seen:
            logger.warning("DUPLICATE movie_id=%s skipped", mid)
            invalid.append({**rec, "_error": "duplicate"})
            continue
        seen.add(mid)
        valid.append(rec)
    logger.info("Validation: %d valid, %d invalid", len(valid), len(invalid))
    return valid, invalid


# ── Transformation ───────────────────────────────────────────────────────────

def transform_record(raw):
    credits = raw.get("credits", {})
    videos = raw.get("videos", {})
    cast = "|".join(c["name"] for c in credits.get("cast", [])[:5] if c.get("name"))
    director = next((c["name"] for c in credits.get("crew", []) if c.get("job") == "Director"), "")
    genres = "|".join(g["name"] for g in raw.get("genres", []) if g.get("name"))
    trailer_count = sum(1 for v in videos.get("results", []) if v.get("type") == "Trailer" and v.get("official"))
    yt_views = raw.get("_yt_trailer_views", 0) or 0
    yt_likes = raw.get("_yt_trailer_likes", 0) or 0
    return {
        "movie_id": raw["id"],
        "movie_name": str(raw.get("title", "")).strip(),
        "release_date": str(raw.get("release_date", "")).strip(),
        "genre": genres,
        "language": str(raw.get("original_language", "")).strip(),
        "cast": cast,
        "director": director,
        "imdb_rating": raw.get("vote_average"),
        "num_votes": raw.get("vote_count"),
        "popularity": raw.get("popularity"),
        "budget": raw.get("budget"),
        "revenue": raw.get("revenue"),
        "runtime": raw.get("runtime"),
        "trailer_views": yt_views,
        "trailer_likes": yt_likes,
        "trailer_count": trailer_count,
        "overview": str(raw.get("overview", "")).strip(),
        "source": "TMDB+YouTube" if raw.get("_yt_trailer_views") is not None else "TMDB",
        "ingestion_timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ── Feature Engineering ──────────────────────────────────────────────────────

def _norm(series):
    mn, mx = series.min(), series.max()
    return (series - mn) / (mx - mn) if mx > mn else pd.Series(0.0, index=series.index)


def build_features(df):
    df = df.copy()
    # Release features
    dates = pd.to_datetime(df["release_date"], errors="coerce")
    df["release_month"] = dates.dt.month
    df["release_year"] = dates.dt.year
    df["is_holiday_release"] = dates.dt.month.isin(HOLIDAY_MONTHS).astype(int)

    # Engagement rate
    views = pd.to_numeric(df.get("trailer_views", 0), errors="coerce").fillna(0)
    likes = pd.to_numeric(df.get("trailer_likes", 0), errors="coerce").fillna(0)
    df["engagement_rate"] = np.where(views > 0, likes / views, 0.0)

    # Star power
    all_actors = []
    for s in df["cast"].fillna(""):
        all_actors.extend([a.strip() for a in s.split("|") if a.strip()])
    freq = {}
    for a in all_actors:
        freq[a] = freq.get(a, 0) + 1
    df["star_power"] = df["cast"].apply(
        lambda s: float(np.mean([freq.get(a.strip(), 1) for a in s.split("|") if a.strip()])) if s else 0.0
    )
    sp_max = df["star_power"].max()
    df["star_power"] = df["star_power"] / sp_max if sp_max > 0 else 0.0

    # Genre features
    df["primary_genre"] = df["genre"].fillna("").apply(lambda g: g.split("|")[0] if g else "Unknown")
    df["genre_count"] = df["genre"].fillna("").apply(lambda g: len([x for x in g.split("|") if x]))

    # Budget tier
    budget = pd.to_numeric(df.get("budget", 0), errors="coerce").fillna(0)
    df["budget_tier"] = pd.cut(budget, bins=[-1, 0, 20_000_000, 100_000_000, float("inf")],
                                labels=["Unknown", "Low", "Mid", "High"])

    # Buzz score
    pop = pd.to_numeric(df["popularity"] if "popularity" in df.columns else 0, errors="coerce").fillna(0)
    votes = pd.to_numeric(df["num_votes"] if "num_votes" in df.columns else 0, errors="coerce").fillna(0)
    rating = pd.to_numeric(df["imdb_rating"] if "imdb_rating" in df.columns else 0, errors="coerce").fillna(0)
    yt_v = pd.to_numeric(df["trailer_views"] if "trailer_views" in df.columns else 0, errors="coerce").fillna(0)
    tc = pd.to_numeric(df["trailer_count"] if "trailer_count" in df.columns else 0, errors="coerce").fillna(0)
    df["buzz_score"] = (
        0.30 * _norm(pop) + 0.25 * _norm(np.log1p(votes)) +
        0.20 * _norm(rating) + 0.15 * _norm(np.log1p(yt_v)) + 0.10 * _norm(tc)
    )
    df["buzz_label"] = (df["buzz_score"] >= BUZZ_THRESHOLD).map({True: "High", False: "Low"})

    logger.info("Feature engineering complete. Shape: %s", str(df.shape))
    return df


# ── MongoDB Atlas persistence (optional) ─────────────────────────────────────

def persist_to_mongo(df):
    mongo_uri = os.environ.get("MONGO_URI", "")
    if not mongo_uri:
        logger.info("MONGO_URI not set — skipping MongoDB persistence")
        return
    try:
        from pymongo import MongoClient, UpdateOne
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
        col = client["recobee"]["movies_processed"]
        ops = [
            UpdateOne({"movie_id": row["movie_id"]}, {"$set": row}, upsert=True)
            for row in df.to_dict("records")
        ]
        result = col.bulk_write(ops)
        logger.info("MongoDB upsert: %d affected", result.modified_count + result.upserted_count)
    except Exception as e:
        logger.warning("MongoDB persistence failed (non-fatal): %s", e)


# ── Lambda Handler ───────────────────────────────────────────────────────────

def lambda_handler(event, context):
    logger.info("=== Recobee Lambda Pipeline START ===")
    logger.info("Event: %s", json.dumps(event))

    # Parse S3 trigger event
    record = event["Records"][0]
    bucket = record["s3"]["bucket"]["name"]
    key = record["s3"]["object"]["key"]
    logger.info("Triggered by s3://%s/%s", bucket, key)

    # Step 1: Read raw JSON from S3
    response = s3.get_object(Bucket=bucket, Key=key)
    payload = json.loads(response["Body"].read())
    raw_records = payload.get("records", payload) if isinstance(payload, dict) else payload
    logger.info("Step 1: Loaded %d raw records from S3", len(raw_records))

    # Step 2: Validate
    valid_records, invalid_records = validate_batch(raw_records)
    if invalid_records:
        invalid_key = key.replace("movies_raw.json", "invalid_records.json")
        s3.put_object(Bucket=bucket, Key=invalid_key,
                      Body=json.dumps(invalid_records, default=str).encode())
        logger.info("Step 2: Saved %d invalid records to s3://%s/%s", len(invalid_records), bucket, invalid_key)

    # Step 3: Transform
    transformed = [transform_record(r) for r in valid_records]
    logger.info("Step 3: Transformed %d records", len(transformed))

    # Step 4: Feature engineering
    df = pd.DataFrame(transformed)
    df = build_features(df)
    logger.info("Step 4: Features engineered. Shape: %s", str(df.shape))

    # Step 5: Write processed CSV back to S3
    processed_key = "processed/movies_processed.csv"
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    s3.put_object(Bucket=bucket, Key=processed_key,
                  Body=csv_buffer.getvalue().encode(),
                  ContentType="text/csv")
    logger.info("Step 5: Processed CSV saved to s3://%s/%s", bucket, processed_key)

    # Step 6: Write summary JSON to S3
    summary = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "source_file": f"s3://{bucket}/{key}",
        "total_raw": len(raw_records),
        "valid": len(valid_records),
        "invalid": len(invalid_records),
        "processed_rows": len(df),
        "high_buzz_count": int((df["buzz_label"] == "High").sum()),
        "avg_buzz_score": round(float(df["buzz_score"].mean()), 4),
        "output_file": f"s3://{bucket}/{processed_key}",
    }
    s3.put_object(Bucket=bucket, Key="processed/pipeline_summary.json",
                  Body=json.dumps(summary, indent=2).encode(),
                  ContentType="application/json")
    logger.info("Step 6: Summary saved. High buzz: %d, Avg buzz: %.4f",
                summary["high_buzz_count"], summary["avg_buzz_score"])

    # Step 7: MongoDB Atlas (optional)
    persist_to_mongo(df)

    logger.info("=== Recobee Lambda Pipeline COMPLETE ===")
    return {"statusCode": 200, "body": json.dumps(summary)}
