"""
Feature engineering for the Movie Buzz Intelligence Engine.

All features are derived only from information available BEFORE or AT release
to prevent target leakage in the ML model.

Leakage note:
  - imdb_rating and num_votes accumulate POST-release → used only as targets/labels,
    NOT as input features for the buzz prediction model.
  - popularity (TMDB) is a rolling score that includes post-release activity;
    we use it only for buzz_score construction (the label), not as a model feature.
"""
import pandas as pd
import numpy as np
from src.config import load_config, get_logger

log = get_logger(__name__)
cfg = load_config()

HOLIDAY_MONTHS: list[int] = cfg.get("holiday_months", [11, 12, 6, 7])


# ── Individual feature functions ────────────────────────────────────────────

def add_release_features(df: pd.DataFrame) -> pd.DataFrame:
    """release_month, release_year, is_holiday_release."""
    df = df.copy()
    dates = pd.to_datetime(df["release_date"], errors="coerce")
    df["release_month"] = dates.dt.month
    df["release_year"] = dates.dt.year
    df["is_holiday_release"] = dates.dt.month.isin(HOLIDAY_MONTHS).astype(int)
    # Holiday calendar: Nov/Dec = US holiday season; Jun/Jul = summer blockbuster window
    return df


def add_engagement_rate(df: pd.DataFrame) -> pd.DataFrame:
    """
    engagement_rate = trailer_likes / trailer_views.
    Uses real YouTube Data API v3 stats (view_count, like_count) when available.
    Falls back to 0 when denominator is 0 or missing.
    """
    df = df.copy()
    views = pd.to_numeric(df["trailer_views"] if "trailer_views" in df.columns else pd.Series(0, index=df.index), errors="coerce").fillna(0)
    likes = pd.to_numeric(df["trailer_likes"] if "trailer_likes" in df.columns else pd.Series(0, index=df.index), errors="coerce").fillna(0)
    df["engagement_rate"] = np.where(views > 0, likes / views, 0.0)
    return df


def add_star_power(df: pd.DataFrame) -> pd.DataFrame:
    """
    star_power = frequency-based cast popularity proxy.
    Logic: count how many times each actor appears across the dataset;
    a movie's star_power = mean appearance-frequency of its top-5 cast members.
    Limitation: this is a within-dataset frequency proxy, not a true global fame score.
    A production system would use TMDB person popularity scores instead.
    """
    df = df.copy()
    # Build actor → frequency map
    all_actors: list[str] = []
    for cast_str in df["cast"].fillna(""):
        all_actors.extend([a.strip() for a in cast_str.split("|") if a.strip()])
    freq: dict[str, int] = {}
    for a in all_actors:
        freq[a] = freq.get(a, 0) + 1

    def _score(cast_str: str) -> float:
        actors = [a.strip() for a in str(cast_str).split("|") if a.strip()]
        if not actors:
            return 0.0
        return float(np.mean([freq.get(a, 1) for a in actors]))

    df["star_power"] = df["cast"].apply(_score)
    # Normalize 0–1
    sp_max = df["star_power"].max()
    df["star_power"] = df["star_power"] / sp_max if sp_max > 0 else 0.0
    return df


def add_genre_features(df: pd.DataFrame) -> pd.DataFrame:
    """primary_genre (first listed) and genre_count."""
    df = df.copy()
    df["primary_genre"] = df["genre"].fillna("").apply(
        lambda g: g.split("|")[0] if g else "Unknown"
    )
    df["genre_count"] = df["genre"].fillna("").apply(
        lambda g: len([x for x in g.split("|") if x]) if g else 0
    )
    return df


def add_budget_tier(df: pd.DataFrame) -> pd.DataFrame:
    """budget_tier: Low / Mid / High based on reported budget (0 = unknown)."""
    df = df.copy()
    budget = pd.to_numeric(df.get("budget", 0), errors="coerce").fillna(0)
    df["budget_tier"] = pd.cut(
        budget,
        bins=[-1, 0, 20_000_000, 100_000_000, float("inf")],
        labels=["Unknown", "Low", "Mid", "High"],
    )
    return df


def add_buzz_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    buzz_score: normalized composite score (0–1) used as the ML target.

    Components (all normalized to 0–1 before combining):
      - popularity_norm  (40%) — TMDB rolling popularity
      - vote_norm        (30%) — log-scaled vote count
      - rating_norm      (20%) — TMDB vote average
      - trailer_norm     (10%) — official trailer count

    Weights are documented assumptions; a production system would tune these
    against a ground-truth engagement outcome.
    """
    df = df.copy()

    def _norm(series: pd.Series) -> pd.Series:
        mn, mx = series.min(), series.max()
        return (series - mn) / (mx - mn) if mx > mn else pd.Series(0.0, index=series.index)

    pop = pd.to_numeric(df["popularity"] if "popularity" in df.columns else pd.Series(0, index=df.index), errors="coerce").fillna(0)
    votes = pd.to_numeric(df["num_votes"] if "num_votes" in df.columns else pd.Series(0, index=df.index), errors="coerce").fillna(0)
    rating = pd.to_numeric(df["imdb_rating"] if "imdb_rating" in df.columns else pd.Series(0, index=df.index), errors="coerce").fillna(0)
    yt_views = pd.to_numeric(df["trailer_views"] if "trailer_views" in df.columns else pd.Series(0, index=df.index), errors="coerce").fillna(0)
    trailer_count = pd.to_numeric(df["trailer_count"] if "trailer_count" in df.columns else pd.Series(0, index=df.index), errors="coerce").fillna(0)

    df["buzz_score"] = (
        0.30 * _norm(pop)
        + 0.25 * _norm(np.log1p(votes))
        + 0.20 * _norm(rating)
        + 0.15 * _norm(np.log1p(yt_views))
        + 0.10 * _norm(trailer_count)
    )
    return df


def add_buzz_label(df: pd.DataFrame) -> pd.DataFrame:
    """buzz_label: 'High' if buzz_score >= threshold, else 'Low'."""
    threshold = cfg["ml"]["buzz_high_threshold"]
    df = df.copy()
    df["buzz_label"] = (df["buzz_score"] >= threshold).map({True: "High", False: "Low"})
    return df


# ── Master pipeline ──────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps in order."""
    df = add_release_features(df)
    df = add_engagement_rate(df)
    df = add_star_power(df)
    df = add_genre_features(df)
    df = add_budget_tier(df)
    df = add_buzz_score(df)
    df = add_buzz_label(df)
    log.info("Feature engineering complete. Shape: %s", df.shape)
    return df
