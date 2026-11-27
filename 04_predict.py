"""Make one delivery-time prediction from the command line."""

import pickle

import pandas as pd

from project_utils import FEATURE_COLUMNS, MODEL_PATH


def read_float(prompt: str, minimum: float, maximum: float) -> float:
    while True:
        try:
            value = float(input(prompt))
            if not minimum <= value <= maximum:
                raise ValueError
            return value
        except ValueError:
            print(f"Please enter a number from {minimum:g} to {maximum:g}.")


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH.name} was not found. Run `python 03_train_model.py` first."
        )

    with MODEL_PATH.open("rb") as model_file:
        package = pickle.load(model_file)  # Only load a trusted local model file.

    model = package["model"]
    features = package["features"]
    if features != FEATURE_COLUMNS:
        raise ValueError("The saved model feature order does not match this project.")

    print("Enter delivery details:")
    values = {
        "distance_km": read_float("Distance (km) [0.1-50]: ", 0.1, 50),
        "preparation_time_min": read_float("Preparation time (min) [1-120]: ", 1, 120),
        "traffic_level": int(read_float("Traffic level [1-4]: ", 1, 4)),
        "weather_severity": int(read_float("Weather severity [0-3]: ", 0, 3)),
        "rider_experience_years": read_float("Rider experience (years) [0-50]: ", 0, 50),
    }
    input_frame = pd.DataFrame([[values[name] for name in features]], columns=features)
    prediction = max(0.0, float(model.predict(input_frame)[0]))

    print("\\nDELIVERY PREDICTION")
    print("-------------------")
    print(f"Estimated delivery time: {prediction:.1f} minutes")


if __name__ == "__main__":
    main()
