"""Validate raw TMDB records. Logs failures; never silently drops data."""
from src.config import get_logger

log = get_logger(__name__)

REQUIRED_FIELDS = ["id", "title", "release_date"]


def validate_record(record: dict) -> tuple[bool, str]:
    """Return (is_valid, reason). Reason is empty string when valid."""
    for field in REQUIRED_FIELDS:
        if not record.get(field):
            return False, f"Missing required field: {field}"
    if not isinstance(record.get("id"), int):
        return False, "movie_id is not an integer"
    return True, ""


def validate_batch(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    Split records into (valid, invalid).
    Logs each invalid record with its reason.
    """
    valid, invalid = [], []
    seen_ids: set[int] = set()

    for rec in records:
        ok, reason = validate_record(rec)
        if not ok:
            log.warning("Invalid record id=%s — %s", rec.get("id"), reason)
            invalid.append({**rec, "_validation_error": reason})
            continue

        mid = rec["id"]
        if mid in seen_ids:
            log.warning("Duplicate movie_id=%s — skipping", mid)
            invalid.append({**rec, "_validation_error": "duplicate"})
            continue

        seen_ids.add(mid)
        valid.append(rec)

    log.info("Validation: %d valid, %d invalid/duplicate", len(valid), len(invalid))
    return valid, invalid
