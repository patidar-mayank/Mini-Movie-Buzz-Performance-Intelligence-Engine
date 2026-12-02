"""
Unit tests for validation and feature engineering rules.
Run: pytest tests/ -v
"""
import sys
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.validator import validate_record, validate_batch
from src.features.engineer import (
    add_engagement_rate,
    add_buzz_score,
    add_release_features,
    add_star_power,
    add_buzz_label,
)


# ── Validator tests ──────────────────────────────────────────────────────────

class TestValidator:
    def test_valid_record_passes(self):
        rec = {"id": 1, "title": "Test Movie", "release_date": "2024-01-01"}
        ok, reason = validate_record(rec)
        assert ok is True
        assert reason == ""

    def test_missing_title_fails(self):
        rec = {"id": 1, "title": "", "release_date": "2024-01-01"}
        ok, reason = validate_record(rec)
        assert ok is False
        assert "title" in reason

    def test_missing_id_fails(self):
        rec = {"id": None, "title": "Test", "release_date": "2024-01-01"}
        ok, reason = validate_record(rec)
        assert ok is False

    def test_non_integer_id_fails(self):
        rec = {"id": "abc", "title": "Test", "release_date": "2024-01-01"}
        ok, reason = validate_record(rec)
        assert ok is False
        assert "integer" in reason

    def test_missing_release_date_fails(self):
        rec = {"id": 1, "title": "Test", "release_date": ""}
        ok, reason = validate_record(rec)
        assert ok is False

    def test_duplicate_ids_removed(self):
        records = [
            {"id": 1, "title": "Movie A", "release_date": "2024-01-01"},
            {"id": 1, "title": "Movie A duplicate", "release_date": "2024-01-01"},
            {"id": 2, "title": "Movie B", "release_date": "2024-02-01"},
        ]
        valid, invalid = validate_batch(records)
        assert len(valid) == 2
        assert len(invalid) == 1
        assert invalid[0]["_validation_error"] == "duplicate"

    def test_batch_separates_valid_invalid(self):
        records = [
            {"id": 10, "title": "Good", "release_date": "2024-01-01"},
            {"id": None, "title": "Bad", "release_date": "2024-01-01"},
        ]
        valid, invalid = validate_batch(records)
        assert len(valid) == 1
        assert len(invalid) == 1


# ── Feature engineering tests ────────────────────────────────────────────────

def _sample_df(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame({
        "movie_id": range(n),
        "movie_name": [f"Movie {i}" for i in range(n)],
        "release_date": ["2024-12-01", "2024-06-15", "2024-03-10", "2023-11-20", "2024-08-05"],
        "genre": ["Action|Drama", "Comedy", "Horror", "Action", "Drama"],
        "language": ["en", "en", "fr", "en", "hi"],
        "cast": ["Actor A|Actor B", "Actor C", "Actor A|Actor D", "Actor B", "Actor E"],
        "director": ["Dir X", "Dir Y", "Dir X", "Dir Z", "Dir Y"],
        "imdb_rating": [7.5, 6.0, 5.5, 8.0, 7.0],
        "num_votes": [100000, 5000, 2000, 200000, 15000],
        "popularity": [80.0, 20.0, 10.0, 150.0, 35.0],
        "trailer_count": [3, 1, 0, 5, 2],
        "trailer_views": [500000, 100000, 0, 2000000, 300000],
        "trailer_likes": [10000, 2000, 0, 50000, 6000],
        "budget": [100_000_000, 5_000_000, 0, 200_000_000, 10_000_000],
        "runtime": [120, 95, 88, 150, 110],
    })


class TestEngagementRate:
    def test_zero_views_gives_zero_rate(self):
        df = _sample_df()
        df["trailer_views"] = 0
        result = add_engagement_rate(df)
        assert (result["engagement_rate"] == 0.0).all()

    def test_rate_computed_correctly(self):
        df = _sample_df()
        df["trailer_views"] = [4, 2, 0, 5, 1]
        df["trailer_likes"] = [2, 1, 0, 5, 0]
        result = add_engagement_rate(df)
        assert result.loc[0, "engagement_rate"] == pytest.approx(0.5)
        assert result.loc[2, "engagement_rate"] == 0.0

    def test_missing_views_handled(self):
        df = _sample_df()
        df["trailer_views"] = [np.nan, 2, None, 5, 1]
        df["trailer_likes"] = [1, 1, 1, 5, 0]
        result = add_engagement_rate(df)
        assert result.loc[0, "engagement_rate"] == 0.0
        assert result.loc[2, "engagement_rate"] == 0.0


class TestBuzzScore:
    def test_buzz_score_between_0_and_1(self):
        df = _sample_df()
        result = add_buzz_score(df)
        assert result["buzz_score"].between(0, 1).all()

    def test_higher_popularity_gives_higher_buzz(self):
        df = _sample_df()
        result = add_buzz_score(df)
        # Movie 3 has highest popularity (150) → should have highest buzz
        assert result.loc[3, "buzz_score"] == result["buzz_score"].max()

    def test_buzz_score_not_null(self):
        df = _sample_df()
        result = add_buzz_score(df)
        assert result["buzz_score"].notna().all()


class TestReleaseFeatures:
    def test_holiday_months_flagged(self):
        df = _sample_df()
        result = add_release_features(df)
        # Dec (month 12) and Jun (month 6) should be holiday
        assert result.loc[0, "is_holiday_release"] == 1   # Dec
        assert result.loc[1, "is_holiday_release"] == 1   # Jun
        assert result.loc[2, "is_holiday_release"] == 0   # Mar

    def test_release_month_extracted(self):
        df = _sample_df()
        result = add_release_features(df)
        assert result.loc[0, "release_month"] == 12
        assert result.loc[1, "release_month"] == 6

    def test_invalid_date_handled(self):
        df = _sample_df()
        df.loc[0, "release_date"] = "not-a-date"
        result = add_release_features(df)
        assert pd.isna(result.loc[0, "release_month"])


class TestStarPower:
    def test_star_power_normalized_0_to_1(self):
        df = _sample_df()
        result = add_star_power(df)
        assert result["star_power"].between(0, 1).all()

    def test_frequent_actor_boosts_star_power(self):
        df = _sample_df()
        result = add_star_power(df)
        # Actor A appears in movies 0 and 2 → those should have higher star_power
        # than Movie 4 which has only Actor E (appears once)
        assert result.loc[0, "star_power"] >= result.loc[4, "star_power"]


class TestBuzzLabel:
    def test_label_values_are_high_or_low(self):
        df = _sample_df()
        df = add_buzz_score(df)
        result = add_buzz_label(df)
        assert set(result["buzz_label"].unique()).issubset({"High", "Low"})

    def test_high_buzz_score_gets_high_label(self):
        df = _sample_df()
        df = add_buzz_score(df)
        result = add_buzz_label(df)
        high_rows = result[result["buzz_score"] >= 0.5]
        assert (high_rows["buzz_label"] == "High").all()
