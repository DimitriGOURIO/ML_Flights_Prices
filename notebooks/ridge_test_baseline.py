"""Ridge baseline on the final test set, with the same data and preprocessing as notebook 04."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "flight_prices_clean.zip"

numeric = [
    "isBasicEconomy", "isNonStop", "seatsRemaining", "elapsedDays",
    "days_before_departure", "flight_month", "flight_weekday", "search_month",
    "departure_hour", "num_stops", "flight_duration_min", "airborne_minutes",
    "layover_minutes", "distance_miles", "distance_missing",
]
categorical = ["route", "main_airline", "aircraft_type"]
features = numeric + categorical

df = pd.read_csv(DATA_FILE)
# Restore missing distances so that the imputer only learns from training rows.
df.loc[df["distance_missing"] == 1, "distance_miles"] = np.nan
train = df[df["split"].isin(["train", "validation"])].sample(n=120_000, random_state=42)
test = df[df["split"] == "test"]

model = Pipeline([
    ("preprocessing", ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])),
    ("model", Ridge(alpha=10.0)),
])
model.fit(train[features], train["totalFare"])
pred = model.predict(test[features])
print(f"Ridge test MAE: {mean_absolute_error(test['totalFare'], pred):.2f} USD")
print(f"Ridge test R2:  {r2_score(test['totalFare'], pred):.3f}")
