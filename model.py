
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from preprocess import BASE, FEATURES, load_raw, prepare

RESULTS_PATH = BASE / "data" / "processed" / "results.csv"

CONTAMINATION = 0.02
N_ESTIMATORS = 200
N_NEIGHBORS = 20


def run_pipeline():
    print("Loading and preprocessing dataset...")

    df = prepare(load_raw())

    if df.empty:
        raise ValueError("No records available for model training.")

    X = df[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    print(f"Training dataset: {len(X):,} records")

    # Model 1: Isolation Forest
    print("Training Isolation Forest...")

    forest = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION,
        random_state=42,
        n_jobs=-1,
    )

    df["IF_Anomaly"] = forest.fit_predict(X) == -1
    df["IF_Score"] = -forest.score_samples(X)

    # Model 2: Local Outlier Factor
    print("Training Local Outlier Factor...")

    neighbors = min(N_NEIGHBORS, len(X) - 1)

    if neighbors < 1:
        raise ValueError("At least two records are required.")

    lof = LocalOutlierFactor(
        n_neighbors=neighbors,
        contamination=CONTAMINATION,
        n_jobs=-1,
    )

    df["LOF_Anomaly"] = lof.fit_predict(X) == -1
    df["LOF_Score"] = -lof.negative_outlier_factor_

    # Combine model predictions
    df["Detected_By"] = np.select(
        [
            df["IF_Anomaly"] & df["LOF_Anomaly"],
            df["IF_Anomaly"],
            df["LOF_Anomaly"],
        ],
        [
            "Both",
            "Isolation Forest",
            "LOF",
        ],
        default="Normal",
    )

    # Save results
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_PATH, index=False)

    return df


if __name__ == "__main__":
    df = run_pipeline()

    anomalies = df[df["Detected_By"] != "Normal"]

    print("\n========== MODEL RESULTS ==========")
    print(f"Records analysed:       {len(df):,}")
    print(f"Isolation Forest flags: {df['IF_Anomaly'].sum():,}")
    print(f"LOF flags:              {df['LOF_Anomaly'].sum():,}")
    print(f"Flagged by both:        {(df['Detected_By'] == 'Both').sum():,}")
    print(f"Total combined flags:   {len(anomalies):,}")
    print(f"Saved to:               {RESULTS_PATH}")
