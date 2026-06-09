"""Shared project utilities."""

from pathlib import Path

RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "final_processed_telco.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def ensure_project_directories() -> None:
    """Create generated-artifact directories when they do not exist."""
    for directory in (DATA_DIR / "raw", DATA_DIR / "processed", MODELS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
