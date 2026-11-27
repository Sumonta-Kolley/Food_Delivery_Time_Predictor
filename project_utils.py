"""Shared paths and feature definitions for the delivery-time project."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "delivery_data.csv"
MODEL_PATH = PROJECT_DIR / "delivery_model.pkl"

FEATURE_COLUMNS = [
    "distance_km",
    "preparation_time_min",
    "traffic_level",
    "weather_severity",
    "rider_experience_years",
]
TARGET_COLUMN = "delivery_time_min"

TRAFFIC_LEVELS = (1, 2, 3, 4)
WEATHER_LEVELS = (0, 1, 2, 3)
