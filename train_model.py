"""
train_model.py - Crop Yield Anomaly Detection (INT396)

Run:  python train_model.py [--contamination 0.01]

Pipeline
  1. Clean the raw CSV (features.clean_data)
  2. Set aside zero-production rows (rule-based flag, not scored by the models)
  3. Build crop-relative features (features.add_features)
  4. Fit Isolation Forest and Local Outlier Factor, build a consensus flag
  5. Validate with a synthetic-anomaly test
  6. Save data/processed_data.parquet, data/run_summary.json, models/*.pkl
"""
import argparse
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLS, MIN_GROUP_SIZE, add_features, clean_data, describe_flagged

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE_DIR, "data", "crop_yield_dataset.csv")
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed_data.parquet")
SUMMARY_PATH = os.path.join(BASE_DIR, "data", "run_summary.json")
MODEL_DIR = os.path.join(BASE_DIR, "models")

RAW_COLS = ["State_Name", "District_Name", "Crop_Year", "Season", "Crop",
            "Area", "Production", "Yield", "Row_ID"]


def get_args():
    p = argparse.ArgumentParser(description="Train crop yield anomaly models")
    p.add_argument("--contamination", type=float, default=0.01,
                   help="expected share of anomalies per model (default 0.01 = 1 percent)")
    p.add_argument("--lof-neighbors", type=int, default=100, help="LOF n_neighbors (default 100)")
    p.add_argument("--n-estimators", type=int, default=200, help="Isolation Forest trees")
    p.add_argument("--inject-frac", type=float, default=0.01,
                   help="share of rows corrupted in the synthetic test (default 0.01)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def fit_detectors(df, args):
    """Scale the features, fit both models on ALL given rows, add scores and flags.

    Higher score = more anomalous for both models.
    LOF is run on every row (about 240k rows takes only seconds), so no sampling is used.
    """
    scaler = StandardScaler().fit(df[FEATURE_COLS])
    X = scaler.transform(df[FEATURE_COLS])

    iso = IsolationForest(n_estimators=args.n_estimators, contamination=args.contamination,
                          random_state=args.seed, n_jobs=-1).fit(X)
    df["IF_Score"] = -iso.score_samples(X)
    df["IF_Flag"] = iso.predict(X) == -1

    lof = LocalOutlierFactor(n_neighbors=args.lof_neighbors, contamination=args.contamination,
                             n_jobs=-1)
    df["LOF_Flag"] = lof.fit_predict(X) == -1
    df["LOF_Score"] = -lof.negative_outlier_factor_      # about 1 = normal, larger = more isolated

    df["Consensus_Flag"] = df["IF_Flag"] & df["LOF_Flag"]
    # Ranking score that does not need a threshold: mean percentile rank of the two scores.
    df["Combined_Score"] = (df["IF_Score"].rank(pct=True) + df["LOF_Score"].rank(pct=True)) / 2
    return df, iso, scaler


def synthetic_test(model_rows, args):
    """Inject known anomalies into a copy of the data and measure how many are recovered."""
    rng = np.random.default_rng(args.seed)
    d = model_rows[RAW_COLS].copy().reset_index(drop=True)

    n_inject = int(round(args.inject_frac * len(d)))
    pos = rng.choice(len(d), size=n_inject, replace=False)
    factor = rng.uniform(5, 10, size=n_inject)
    multiply = rng.random(n_inject) < 0.5                 # half multiplied, half divided
    change = np.where(multiply, factor, 1 / factor)

    production = d["Production"].to_numpy().copy()
    production[pos] = production[pos] * change
    d["Production"] = production
    d["Yield"] = d["Production"] / d["Area"]              # yield changes, area does not

    truth = np.zeros(len(d), dtype=bool)
    truth[pos] = True
    was_multiplied = np.zeros(len(d), dtype=bool)
    was_multiplied[pos] = multiply

    d = add_features(d)                                   # features are rebuilt from the corrupted data
    d, _, _ = fit_detectors(d, args)

    result = {"rows": int(len(d)), "injected": int(n_inject), "factor_range": [5, 10],
              "models": {}}
    flags = {"Isolation Forest": d["IF_Flag"], "LOF": d["LOF_Flag"],
             "Consensus": d["Consensus_Flag"]}
    for name, flag in flags.items():
        flag = flag.to_numpy()
        p, r, f, _ = precision_recall_fscore_support(truth, flag, average="binary",
                                                     zero_division=0)
        result["models"][name] = {
            "flagged": int(flag.sum()), "precision": float(p), "recall": float(r), "f1": float(f),
            "recall_multiplied": float(flag[truth & was_multiplied].mean()),
            "recall_divided": float(flag[truth & ~was_multiplied].mean()),
        }
    # Threshold-free ranking quality of the raw scores.
    for name, col in [("Isolation Forest", "IF_Score"), ("LOF", "LOF_Score"),
                      ("Consensus", "Combined_Score")]:
        result["models"][name]["roc_auc"] = float(roc_auc_score(truth, d[col]))
        result["models"][name]["avg_precision"] = float(average_precision_score(truth, d[col]))
    return result


def main():
    args = get_args()
    start = time.time()
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 66)
    print("CROP YIELD ANOMALY DETECTION - TRAINING")
    print("=" * 66)

    # 1. Cleaning
    raw = pd.read_csv(RAW_PATH)
    df, steps = clean_data(raw)
    print("\nCLEANING STEPS (rows remaining after each step)")
    for s in steps:
        print(f"  {s['Step']:<45} {s['Rows']:>9,}   removed {s['Removed']:>6,}")

    # 2. Zero production is handled by a rule, not by the models.
    zero_mask = df["Yield"] == 0
    zero_rows = df[zero_mask].copy()
    model_rows = df[~zero_mask].copy()
    steps.append({"Step": "Set aside zero-production rows", "Rows": int(len(model_rows)),
                  "Removed": int(len(zero_rows)),
                  "Note": "flagged by rule as Zero production; not scored by the models"})
    print(f"  {'Set aside zero-production rows':<45} {len(model_rows):>9,}   "
          f"removed {len(zero_rows):>6,}")
    print(f"\nCleaned rows kept in output: {len(df):,} "
          f"({len(model_rows):,} scored by the models, {len(zero_rows):,} zero production)")

    key = ["State_Name", "District_Name", "Crop_Year", "Season", "Crop"]
    n_same_key = int(df.duplicated(key, keep=False).sum())
    print(f"Rows sharing State/District/Year/Season/Crop with another row (kept): {n_same_key:,}")

    # 3. Features and 4. models
    model_rows = add_features(model_rows)
    print(f"\nFeatures used by the models: {FEATURE_COLS}")
    print(f"Crop+state groups with fewer than {MIN_GROUP_SIZE} rows use the crop median.")

    print("\nFitting Isolation Forest and LOF "
          f"(contamination={args.contamination}, LOF n_neighbors={args.lof_neighbors})...")
    model_rows, iso, scaler = fit_detectors(model_rows, args)
    joblib.dump(iso, os.path.join(MODEL_DIR, "isolation_forest.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

    # Join the zero-production rows back in (no scores, flagged by the rule).
    zero_rows["Zero_Production"] = True
    model_rows["Zero_Production"] = False
    out = pd.concat([model_rows, zero_rows]).sort_values("Row_ID").reset_index(drop=True)
    for col in ["IF_Flag", "LOF_Flag", "Consensus_Flag"]:
        out[col] = out[col].fillna(False).astype(bool)
    out["Anomaly_Type"], out["Explanation"] = describe_flagged(out)

    # Model comparison
    n_model = len(model_rows)
    n_if = int(model_rows["IF_Flag"].sum())
    n_lof = int(model_rows["LOF_Flag"].sum())
    n_both = int(model_rows["Consensus_Flag"].sum())
    n_either = n_if + n_lof - n_both
    expected_by_chance = n_if * n_lof / n_model
    print("\nFLAGGED ROWS")
    print(f"  Isolation Forest : {n_if:>6,} ({n_if / n_model:.2%})")
    print(f"  LOF              : {n_lof:>6,} ({n_lof / n_model:.2%})")
    print(f"  Both (consensus) : {n_both:>6,}   Jaccard overlap = {n_both / n_either:.3f}")
    print(f"  Overlap expected if the models were independent: {expected_by_chance:.1f}")
    print(f"  Zero production (rule): {len(zero_rows):,}")

    types = out.loc[out["Anomaly_Type"] != "", "Anomaly_Type"].value_counts().to_dict()
    print("\nANOMALY TYPES (all flagged rows)")
    for k, v in types.items():
        print(f"  {k:<28} {v:>6,}")

    # Checks that the original problems are fixed
    corr = {}
    for name, col in [("Isolation Forest", "IF_Flag"), ("LOF", "LOF_Flag"),
                      ("Consensus", "Consensus_Flag")]:
        flag = model_rows[col].astype(int)
        corr[name] = {"area": float(np.corrcoef(flag, model_rows["Area"])[0, 1]),
                      "log_area": float(np.corrcoef(flag, model_rows["Log_Area"])[0, 1])}
    within = {}
    for name, col in [("Isolation Forest", "IF_Flag"), ("LOF", "LOF_Flag"),
                      ("Consensus", "Consensus_Flag")]:
        ratio = model_rows.loc[model_rows[col], "Rel_Crop"].apply(np.exp)
        within[name] = float(((ratio >= 0.5) & (ratio <= 2)).mean())
    print("\nBIAS CHECKS")
    for name in corr:
        print(f"  {name:<17} corr(flag, Area) = {corr[name]['area']:+.3f}   "
              f"corr(flag, log Area) = {corr[name]['log_area']:+.3f}")
    for name in within:
        print(f"  {name:<17} flagged rows within 0.5x-2x of own crop median: {within[name]:.1%}")
    crop_rate = (model_rows.groupby("Crop")["IF_Flag"].agg(["mean", "size"])
                 .query("size >= 100").sort_values("mean", ascending=False))
    print("  Highest Isolation Forest flag rates (crops with >= 100 rows):")
    for crop, r in crop_rate.head(5).iterrows():
        print(f"    {crop:<28} {r['mean']:.2%} of {int(r['size']):,} rows")
    coconut = model_rows.loc[model_rows["Crop"] == "Coconut"]
    coconut_share = {"Isolation Forest": float(coconut["IF_Flag"].mean()),
                     "LOF": float(coconut["LOF_Flag"].mean())}
    print(f"  Coconut rows flagged: IF {coconut_share['Isolation Forest']:.2%}, "
          f"LOF {coconut_share['LOF']:.2%}")

    # Flag rate by Area decile (should not rise steeply with area)
    deciles = pd.qcut(model_rows["Area"], 10, duplicates="drop")
    decile_table = (model_rows.groupby(deciles, observed=True)
                    .agg(Area_Min=("Area", "min"), Area_Max=("Area", "max"), Rows=("Area", "size"),
                         IF_Rate=("IF_Flag", "mean"), LOF_Rate=("LOF_Flag", "mean"),
                         Consensus_Rate=("Consensus_Flag", "mean"))
                    .reset_index(drop=True))
    decile_table.insert(0, "Decile", range(1, len(decile_table) + 1))
    print("\nFLAG RATE BY AREA DECILE (percent of rows)")
    print((decile_table.assign(IF=lambda t: (t.IF_Rate * 100).round(2),
                               LOF=lambda t: (t.LOF_Rate * 100).round(2))
           [["Decile", "Area_Min", "Area_Max", "IF", "LOF"]]).to_string(index=False))

    # 5. Synthetic test
    print("\nSYNTHETIC ANOMALY TEST (sanity check, not real ground truth)...")
    synth = synthetic_test(model_rows, args)
    print(f"  Injected {synth['injected']:,} anomalies into {synth['rows']:,} rows "
          f"(yield x or / by 5-10, seed {args.seed})")
    print(f"  {'Model':<17}{'Flagged':>8}{'Precision':>11}{'Recall':>8}{'F1':>7}"
          f"{'ROC-AUC':>9}{'AvgPrec':>9}")
    for name, m in synth["models"].items():
        print(f"  {name:<17}{m['flagged']:>8,}{m['precision']:>11.3f}{m['recall']:>8.3f}"
              f"{m['f1']:>7.3f}{m['roc_auc']:>9.3f}{m['avg_precision']:>9.3f}")

    # 6. Save
    keep = ["Row_ID", "State_Name", "District_Name", "Crop_Year", "Season", "Crop", "Area",
            "Production", "Yield", "Crop_Median_Yield", "Ref_Median_Yield", "Yield_Ratio",
            "Rel_Crop", "Z_Crop", "Z_CropState", "IF_Score", "IF_Flag", "LOF_Score", "LOF_Flag", "Consensus_Flag",
            "Combined_Score", "Zero_Production", "Anomaly_Type", "Explanation"]
    out = out[keep].copy()
    for col in ["State_Name", "District_Name", "Season", "Crop", "Anomaly_Type"]:
        out[col] = out[col].astype("category")
    out["Crop_Year"] = out["Crop_Year"].astype("int16")
    out.to_parquet(PROCESSED_PATH, index=False)

    summary = {
        "parameters": {"contamination": args.contamination, "lof_neighbors": args.lof_neighbors,
                       "n_estimators": args.n_estimators, "seed": args.seed,
                       "min_group_size": MIN_GROUP_SIZE, "features": FEATURE_COLS,
                       "inject_frac": args.inject_frac},
        "cleaning_steps": steps,
        "dataset": {"rows_total": int(len(out)), "rows_modelled": int(n_model),
                    "rows_zero_production": int(len(zero_rows)),
                    "states": int(out["State_Name"].nunique()),
                    "districts": int(out["District_Name"].nunique()),
                    "crops": int(out["Crop"].nunique()),
                    "seasons": int(out["Season"].nunique()),
                    "year_min": int(out["Crop_Year"].min()), "year_max": int(out["Crop_Year"].max())},
        "models": {"if_flagged": n_if, "lof_flagged": n_lof, "consensus": n_both,
                   "either": int(n_either), "jaccard": n_both / n_either,
                   "expected_overlap_if_independent": expected_by_chance},
        "type_counts": {k: int(v) for k, v in types.items()},
        "bias_checks": {"corr_with_area": corr, "flagged_within_2x_of_crop_median": within,
                        "coconut_flag_share": coconut_share},
        "area_decile": decile_table.to_dict(orient="records"),
        "synthetic_test": synth,
    }
    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved: {PROCESSED_PATH}")
    print(f"Saved: {SUMMARY_PATH}")
    print("Saved: models/isolation_forest.pkl, models/scaler.pkl")
    print(f"Done in {time.time() - start:.0f} seconds. Next: streamlit run app.py")


if __name__ == "__main__":
    main()
