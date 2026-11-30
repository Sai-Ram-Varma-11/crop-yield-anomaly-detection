"""
features.py - shared helpers for train_model.py

1. clean_data()      : cleaning steps, with a row count after each step
2. add_features()    : yield measured relative to its own crop / crop+state
3. describe_flagged(): plain-English explanation and likely type for flagged rows
"""
import numpy as np
import pandas as pd

TEXT_COLS = ["State_Name", "District_Name", "Season", "Crop"]

# Rows that are sums of other crops (they would double count and mix scales).
AGGREGATE_CROPS = ["Total foodgrain", "Oilseeds total", "Pulses total", "Jute & mesta"]

# Paddy is the same crop as Rice (paddy = unhusked rice); merge the labels.
CROP_MERGE = {"Paddy": "Rice"}

# A crop+state group needs at least this many rows for its own median;
# smaller groups fall back to the all-India median of the crop.
MIN_GROUP_SIZE = 10

# The only inputs the models see. No encoded categories, no raw Production/Yield.
#   Z_Crop       : how unusual the yield is for its crop (all India)
#   Z_CropState  : how unusual the yield is for its crop inside its state
FEATURE_COLS = ["Z_Crop", "Z_CropState", "Log_Area", "Crop_Year"]

# Lower limit for a group's spread, so a group with almost identical yields
# cannot turn a small difference into a huge score.
MIN_SPREAD = 0.1

# Rule-based labels for flagged rows (heuristics, not ground truth).
EXTREME_RATIO = 20.0     # yield >= 20x or <= 1/20 of the local median
TINY_AREA_HA = 5.0       # "tiny" area in hectares
TINY_AREA_RATIO = 5.0    # tiny area combined with yield >= 5x the median

TYPE_ZERO = "Zero production"
TYPE_ERROR = "Probable data-entry error"
TYPE_EXTREME = "Extreme but possible"


def clean_data(raw):
    """Return (cleaned dataframe, list of cleaning steps)."""
    steps = []

    def log(step, frame, note=""):
        previous = steps[-1]["Rows"] if steps else len(frame)
        steps.append({"Step": step, "Rows": int(len(frame)),
                      "Removed": int(previous - len(frame)), "Note": note})

    df = raw.copy()
    df.columns = df.columns.str.strip()
    log("Raw file", df, "crop_yield_dataset.csv as supplied")

    # Trim whitespace (Season has trailing spaces in the raw file) and merge Paddy into Rice.
    for col in TEXT_COLS:
        df[col] = df[col].str.strip()
    n_merged = int(df["Crop"].isin(list(CROP_MERGE)).sum())
    df["Crop"] = df["Crop"].replace(CROP_MERGE)
    log("Trim text columns, merge Paddy into Rice", df,
        f"{n_merged:,} Paddy rows relabelled as Rice; no rows removed")

    df = df.dropna(subset=["Production"])
    log("Drop rows with missing Production", df)

    df = df.drop_duplicates()
    log("Drop exact duplicate rows", df, "checked after the Paddy/Rice merge")

    df = df[df["Area"] > 0]
    log("Drop rows with Area <= 0", df, "Yield cannot be computed without area")

    df = df[df["Production"] >= 0]
    log("Drop rows with negative Production", df)

    df = df[~df["Crop"].isin(AGGREGATE_CROPS)]
    log("Drop aggregate rows", df, "Total foodgrain, Oilseeds total, Pulses total, Jute & mesta")

    df = df.reset_index(drop=True)
    df["Row_ID"] = df.index
    df["Yield"] = df["Production"] / df["Area"]
    return df, steps


def _median_and_spread(log_yield, groups):
    """Median of log-yield per group and its robust spread (1.4826 x MAD)."""
    centre = log_yield.groupby(groups).transform("median")
    mad = (log_yield - centre).abs().groupby(groups).transform("median")
    return centre, (1.4826 * mad).clip(lower=MIN_SPREAD)


def add_features(df):
    """Add the model features. df must only contain rows with Yield > 0."""
    df = df.copy()
    log_yield = np.log(df["Yield"])

    # Median yield of the crop over all of India, and of the crop inside each state.
    df["Crop_Median_Yield"] = df.groupby("Crop")["Yield"].transform("median")
    by_state = df.groupby(["Crop", "State_Name"])["Yield"]
    state_median = by_state.transform("median")
    enough_rows = by_state.transform("size") >= MIN_GROUP_SIZE

    # Reference median: crop+state when the group is big enough, otherwise the crop median.
    df["Ref_Median_Yield"] = np.where(enough_rows, state_median, df["Crop_Median_Yield"])
    df["Ref_Scope"] = np.where(enough_rows, "state", "crop")

    # Log ratio to the median: 0 = typical, +1 = 2.7x the median, -1 = 0.37x the median.
    df["Rel_Crop"] = np.log(df["Yield"] / df["Crop_Median_Yield"])
    df["Rel_CropState"] = np.log(df["Yield"] / df["Ref_Median_Yield"])
    df["Yield_Ratio"] = df["Yield"] / df["Ref_Median_Yield"]

    # Robust z-score: the log ratio divided by the usual spread of that crop (or crop+state).
    # Crops differ a lot in how much their yield varies (Coconut varies far more than
    # Wheat), so without this step the noisy crops would be flagged all the time.
    _, spread_crop = _median_and_spread(log_yield, df["Crop"])
    _, spread_state = _median_and_spread(log_yield, [df["Crop"], df["State_Name"]])
    spread_ref = np.where(enough_rows, spread_state, spread_crop)
    df["Z_Crop"] = df["Rel_Crop"] / spread_crop
    df["Z_CropState"] = df["Rel_CropState"] / spread_ref

    df["Log_Area"] = np.log1p(df["Area"])
    return df


def _vs_median(ratio, reference="median"):
    """'8.2x the median' above the median, 'only 1/8.3 of the median' below it."""
    if ratio >= 1:
        return f"{ratio:,.1f}x the {reference}"
    inverse = 1 / ratio
    number = f"{inverse:,.1f}" if inverse < 10 else f"{inverse:,.0f}"
    return f"only 1/{number} of the {reference}"


def describe_flagged(df):
    """Return (Anomaly_Type, Explanation) arrays for rows flagged by any model or the zero rule."""
    types = np.full(len(df), "", dtype=object)
    texts = np.full(len(df), "", dtype=object)

    flagged = (df["IF_Flag"] | df["LOF_Flag"] | df["Zero_Production"]).to_numpy()
    cols = ["Crop", "State_Name", "Area", "Yield_Ratio", "Rel_Crop", "Ref_Scope", "Zero_Production"]
    sub = df.loc[flagged, cols]

    out_types, out_texts = [], []
    for crop, state, area, ratio, rel_crop, scope, zero in sub.itertuples(index=False):
        if zero:
            out_types.append(TYPE_ZERO)
            out_texts.append(f"Production is zero for non-zero Area ({area:,.0f} ha).")
            continue

        ratio_crop = float(np.exp(rel_crop))        # yield vs the all-India median of the crop
        if scope == "state":
            text = (f"Yield is {_vs_median(ratio)} for {crop} in {state} "
                    f"({_vs_median(ratio_crop, 'all-India median')})")
        else:
            text = f"Yield is {_vs_median(ratio)} for {crop} (all India)"
        if area <= TINY_AREA_HA:
            text += f"; area is only {area:,.1f} ha"

        # Use the more extreme of the two ratios to judge how serious the row looks.
        worst = ratio if abs(np.log(ratio)) >= abs(np.log(ratio_crop)) else ratio_crop
        if 0.5 <= worst <= 2:
            text += "; flagged for an unusual combination of yield, area and year"
        out_texts.append(text + ".")

        extreme = worst >= EXTREME_RATIO or worst <= 1 / EXTREME_RATIO
        tiny_and_huge = area <= TINY_AREA_HA and worst >= TINY_AREA_RATIO
        out_types.append(TYPE_ERROR if (extreme or tiny_and_huge) else TYPE_EXTREME)

    types[flagged] = out_types
    texts[flagged] = out_texts
    return types, texts
