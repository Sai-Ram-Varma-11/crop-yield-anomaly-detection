
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent

COLUMN_ALIASES = {
    "State": ["state", "state_name", "state_ut"],
    "District": ["district", "district_name"],
    "Crop": ["crop", "crop_name"],
    "Season": ["season"],
    "Year": ["year", "crop_year"],
    "Area": ["area", "area_ha", "area_hectare", "area_in_hectares"],
    "Production": [
        "production",
        "production_tonnes",
        "production_in_tonnes",
    ],
}

FEATURES = ["Area_Z", "Production_Z", "Yield_Z"]
MIN_YEARS = 5

REQUIRED_COLUMNS = list(COLUMN_ALIASES.keys())
GROUP_COLUMNS = ["State", "District", "Crop", "Season"]


def load_raw():
    files = sorted((BASE / "data" / "raw").glob("*.csv"))

    for path in files:
        df = pd.read_csv(path, encoding_errors="replace")
        df.columns = [
            c.strip().lower().replace(" ", "_") for c in df.columns
        ]

        rename = {}

        for name, options in COLUMN_ALIASES.items():
            found = next((c for c in options if c in df.columns), None)
            if found:
                rename[found] = name

        if len(rename) == len(COLUMN_ALIASES):
            print(f"Using dataset file: {path.name}")
            return df.rename(columns=rename)

        print(f"Skipping {path.name}: required columns not found.")

    raise FileNotFoundError(
        "No usable CSV found in data/raw/. "
        "The dataset must contain State, District, Crop, "
        "Season, Year, Area and Production columns."
    )


def prepare(df):
    df = df.copy()

    # Keep only the columns needed by this project.
    df = df[REQUIRED_COLUMNS].copy()

    # Remove rows missing essential information.
    df = df.dropna(subset=REQUIRED_COLUMNS)

    # Clean text columns.
    for col in ["State", "District", "Crop", "Season"]:
        df[col] = df[col].astype(str).str.strip().str.title()

    # Convert numerical columns.
    df["Year"] = pd.to_numeric(
        df["Year"].astype(str).str.extract(r"(\d{4})")[0],
        errors="coerce",
    )
    df["Area"] = pd.to_numeric(df["Area"], errors="coerce")
    df["Production"] = pd.to_numeric(
        df["Production"], errors="coerce"
    )

    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df.drop_duplicates()

    # Keep valid area and non-negative production.
    df = df[(df["Area"] > 0) & (df["Production"] >= 0)].copy()

    df["Year"] = df["Year"].astype(int)

    # Calculate crop yield.
    df["Yield"] = df["Production"] / df["Area"]

    # Report zero-production records instead of silently removing them.
    zero_count = int((df["Production"] == 0).sum())
    print(f"Zero-production records retained: {zero_count}")

    # Require at least five distinct years of historical observations.
    year_counts = df.groupby(GROUP_COLUMNS)["Year"].transform("nunique")
    df = df[year_counts >= MIN_YEARS].copy()

    # Calculate historical Z-scores using log1p.
    # log1p safely handles zero-production records.
    for name in ["Area", "Production", "Yield"]:
        log_values = np.log1p(df[name])

        grouped = log_values.groupby(
            [df[col] for col in GROUP_COLUMNS]
        )

        means = grouped.transform("mean")
        spreads = grouped.transform("std")

        z_scores = (log_values - means) / spreads.replace(0, np.nan)

        df[f"{name}_Z"] = z_scores.replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0)

    df = df.reset_index(drop=True)

    print(f"Records after preprocessing: {len(df)}")
    print(f"Available crops: {df['Crop'].nunique()}")
    print(f"Available states: {df['State'].nunique()}")

    return df
