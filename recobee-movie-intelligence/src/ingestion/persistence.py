"""Save and load raw/processed data files."""
import json
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from src.config import load_config, get_logger

log = get_logger(__name__)
cfg = load_config()

RAW_DIR = Path(cfg["pipeline"]["raw_dir"])
PROCESSED_DIR = Path(cfg["pipeline"]["processed_dir"])
RAW_FILE = RAW_DIR / cfg["pipeline"]["raw_file"]
PROCESSED_FILE = PROCESSED_DIR / cfg["pipeline"]["processed_file"]


def save_raw(records: list[dict]) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "ingestion_timestamp": datetime.now(timezone.utc).isoformat(),
        "count": len(records),
        "records": records,
    }
    RAW_FILE.write_text(json.dumps(payload, indent=2, default=str))
    log.info("Raw data saved → %s (%d records)", RAW_FILE, len(records))
    return RAW_FILE


def load_raw() -> list[dict]:
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Raw file not found: {RAW_FILE}")
    payload = json.loads(RAW_FILE.read_text())
    return payload["records"]


def save_processed(df: pd.DataFrame) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_FILE, index=False)
    log.info("Processed data saved → %s (%d rows)", PROCESSED_FILE, len(df))
    return PROCESSED_FILE


def load_processed() -> pd.DataFrame:
    if not PROCESSED_FILE.exists():
        raise FileNotFoundError(f"Processed file not found: {PROCESSED_FILE}")
    return pd.read_csv(PROCESSED_FILE)
