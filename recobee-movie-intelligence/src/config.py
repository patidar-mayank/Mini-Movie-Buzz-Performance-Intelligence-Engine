"""Shared config and logging setup used across all modules."""
import os
import logging
import yaml
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )
    return logging.getLogger(name)


def get_env(key: str, required: bool = False) -> str:
    val = os.getenv(key, "")
    if required and not val:
        raise EnvironmentError(f"Required environment variable '{key}' is not set.")
    return val
