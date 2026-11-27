"""Generate the reproducible synthetic food-delivery dataset."""

import numpy as np
import pandas as pd

from project_utils import DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMN

RANDOM_SEED = 42
NUMBER_OF_DELIVERIES = 1500


def create_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    distance_km = rng.uniform(1, 15, NUMBER_OF_DELIVERIES)
    preparation_time_min = rng.integers(5, 31, NUMBER_OF_DELIVERIES)
    traffic_level = rng.integers(1, 5, NUMBER_OF_DELIVERIES)
    weather_severity = rng.integers(0, 4, NUMBER_OF_DELIVERIES)
    rider_experience_years = rng.integers(0, 11, NUMBER_OF_DELIVERIES)
    random_delay = rng.normal(0, 3, NUMBER_OF_DELIVERIES)

    delivery_time_min = (
        5
        + distance_km * 3
        + preparation_time_min
        + traffic_level * 4
        + weather_severity * 2
        - rider_experience_years * 0.4
        + random_delay
    )
    delivery_time_min = np.maximum(delivery_time_min, 1)

    return pd.DataFrame(
        {
            FEATURE_COLUMNS[0]: distance_km,
            FEATURE_COLUMNS[1]: preparation_time_min,
            FEATURE_COLUMNS[2]: traffic_level,
            FEATURE_COLUMNS[3]: weather_severity,
            FEATURE_COLUMNS[4]: rider_experience_years,
            TARGET_COLUMN: delivery_time_min,
        }
    )


if __name__ == "__main__":
    dataset = create_dataset()
    dataset.to_csv(DATA_PATH, index=False)
    print(f"Dataset created: {DATA_PATH.name}")
    print(f"Records: {len(dataset):,}")
    print(dataset.head().to_string(index=False))
