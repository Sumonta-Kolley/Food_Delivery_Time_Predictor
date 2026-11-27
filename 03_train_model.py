"""Train, evaluate and save the Linear Regression model."""

import pickle

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from project_utils import DATA_PATH, FEATURE_COLUMNS, MODEL_PATH, TARGET_COLUMN


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH.name} was not found. Run `python 01_create_data.py` first."
        )

    data = pd.read_csv(DATA_PATH)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    if data[required_columns].isna().any().any():
        raise ValueError("Dataset contains missing values in required columns.")

    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print("\\nMODEL EVALUATION")
    print("----------------")
    print(f"MAE:      {mean_absolute_error(y_test, predictions):.2f} minutes")
    print(f"MSE:      {mse:.2f}")
    print(f"RMSE:     {mse ** 0.5:.2f} minutes")
    print(f"R² score: {r2_score(y_test, predictions):.4f}")
    print("\\nLEARNED COEFFICIENTS")
    for feature, coefficient in zip(FEATURE_COLUMNS, model.coef_):
        print(f"{feature}: {coefficient:.3f}")
    print(f"Intercept: {model.intercept_:.3f}")

    # Store the model and exact feature order expected by the app and CLI.
    model_package = {"model": model, "features": FEATURE_COLUMNS}
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model_package, model_file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\\nModel saved to: {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
