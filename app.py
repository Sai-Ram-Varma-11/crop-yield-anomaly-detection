"""
app.py - Crop Yield Anomaly Detection dashboard (INT396)

Reads only the small files written by train_model.py:
    data/processed_data.parquet   one row per cleaned record, with scores and flags
    data/run_summary.json         cleaning steps, model comparison, synthetic test results
The large raw CSV is never loaded here.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed_data.parquet")
SUMMARY_PATH = os.path.join(BASE_DIR, "data", "run_summary.json")

# Colour palette used throughout the dashboard and charts
FOREST, GREEN, SAGE, TERRACOTTA, GOLD, TEXT = (
    "#285A3A", "#4F8A56", "#A9B7AD", "#B5483A", "#B77A16", "#1D2B22"
)

# Model name -> (flag column, score column used for ranking)
MODELS = {
    "Consensus (both models)": ("Consensus_Flag", "Combined_Score"),
    "Isolation Forest": ("IF_Flag", "IF_Score"),
    "Local Outlier Factor": ("LOF_Flag", "LOF_Score"),
    "Zero production (rule)": ("Zero_Production", None),
}
CHART_MODELS = ["Isolation Forest", "Local Outlier Factor", "Consensus (both models)"]
MAX_TABLE_ROWS = 1000

st.set_page_config(page_title="Crop Yield Anomaly Detection", layout="wide")

st.markdown(f"""
<style>
    .block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px; }}
    h1 {{ color: {FOREST}; font-size: 1.8rem; font-weight: 650; }}
    h2, h3 {{ color: {FOREST}; font-weight: 600; }}
    [data-testid="stSidebar"] {{ background: #EDF4EC; border-right: 1px solid #D7E5D6; }}
    [data-testid="stMetric"] {{ background: #EAF3E8; border: 1px solid #D4E5D2;
                               border-top: 3px solid {GREEN}; border-radius: 8px; padding: 12px 16px; }}
    [data-testid="stMetricValue"] {{ color: {FOREST}; font-size: 1.6rem; }}
    [data-testid="stMetricLabel"] {{ color: #526456; }}
    [data-testid="stCaptionContainer"] {{ color: #526456; }}
    [data-testid="stTabs"] button[aria-selected="true"] {{
        color: {FOREST}; border-bottom-color: {GREEN};
    }}
    [data-testid="stButton"] > button, [data-testid="stDownloadButton"] > button {{
        background: {FOREST}; color: #FFFFFF; border: 1px solid {FOREST};
        border-radius: 6px;
    }}
    [data-testid="stButton"] > button:hover, [data-testid="stDownloadButton"] > button:hover {{
        background: #1F472E; color: #FFFFFF; border-color: #1F472E;
    }}
    #MainMenu, footer {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#A9B7AD", "axes.grid": True, "grid.color": "#E4ECE2",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "figure.dpi": 110,
    "legend.frameon": False,
})


# ---------------------------------------------------------------- data loading
@st.cache_data(show_spinner="Loading data...")
def load_data():
    df = pd.read_parquet(DATA_PATH)
    df["Flagged_By"] = np.select(
        [df["Consensus_Flag"], df["IF_Flag"], df["LOF_Flag"], df["Zero_Production"]],
        ["Both models", "Isolation Forest only", "LOF only", "Zero production rule"],
        default="")
    return df


@st.cache_data
def load_summary():
    with open(SUMMARY_PATH) as f:
        return json.load(f)


# Cached aggregations. They take only small arguments, so Streamlit does not
# have to hash the big dataframe on every rerun.
@st.cache_data
def scored_rows(columns):
    df = load_data()
    return df.loc[~df["Zero_Production"], list(columns)].copy()


@st.cache_data
def rate_by_ratio_bin(model):
    flag = MODELS[model][0]
    s = scored_rows(("Rel_Crop", flag))
    edges = [0, 0.1, 0.25, 0.5, 2, 4, 10, np.inf]
    labels = ["< 0.1x", "0.1-0.25x", "0.25-0.5x", "0.5-2x\n(typical)", "2-4x", "4-10x", "> 10x"]
    bins = pd.cut(np.exp(s["Rel_Crop"]), edges, labels=labels)
    g = s.groupby(bins, observed=False)[flag].agg(["sum", "size"])
    g["share"] = g["sum"] / g["size"].where(g["size"] > 0) * 100
    return g.reset_index(drop=True).assign(label=labels)


@st.cache_data
def by_state(model):
    flag = MODELS[model][0]
    s = scored_rows(("State_Name", flag))
    g = s.groupby("State_Name", observed=True)[flag].agg(flagged="sum", rows="size")
    g["share"] = g["flagged"] / g["rows"] * 100
    return g.sort_values("flagged", ascending=False).head(12).reset_index()


@st.cache_data
def by_year(model):
    flag = MODELS[model][0]
    s = scored_rows(("Crop_Year", flag))
    g = s.groupby("Crop_Year")[flag].agg(flagged="sum", rows="size")
    g["share"] = g["flagged"] / g["rows"] * 100
    return g.reset_index(), float(s[flag].mean() * 100)


@st.cache_data
def scatter_sample(model):
    flag = MODELS[model][0]
    s = scored_rows(("Crop_Median_Yield", "Yield", flag))
    normal = s[~s[flag]].sample(n=min(15000, int((~s[flag]).sum())), random_state=0)
    return normal, s[s[flag]]


@st.cache_data
def score_histograms():
    s = scored_rows(("IF_Score", "IF_Flag", "LOF_Score", "LOF_Flag"))
    out = {}
    for name, score, flag in [("Isolation Forest", "IF_Score", "IF_Flag"),
                              ("Local Outlier Factor", "LOF_Score", "LOF_Flag")]:
        values = s[score].to_numpy()
        top = np.quantile(values, 0.999)               # clip the extreme tail for display
        counts, edges = np.histogram(np.clip(values, None, top), bins=60)
        out[name] = (counts, edges, float(s.loc[s[flag], score].min()))
    return out


@st.cache_data
def crop_state_table():
    s = scored_rows(("Crop", "State_Name"))
    g = s.groupby(["Crop", "State_Name"], observed=True).size().rename("rows").reset_index()
    g["Crop"], g["State_Name"] = g["Crop"].astype(str), g["State_Name"].astype(str)
    return g


@st.cache_data
def crop_medians():
    s = scored_rows(("Crop", "Yield"))
    g = s.groupby("Crop", observed=True)["Yield"].agg(rows="size", median="median")
    return g.sort_values("rows", ascending=False).head(15).reset_index()


# ---------------------------------------------------------------- small helpers
def style_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=FOREST)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def show(fig):
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def table_columns():
    return {
        "Rank": st.column_config.NumberColumn("Rank", width="small"),
        "Year": st.column_config.NumberColumn("Year", format="%d", width="small"),
        "Area (ha)": st.column_config.NumberColumn("Area (ha)", format="%.1f"),
        "Production": st.column_config.NumberColumn("Production", format="%.1f"),
        "Yield": st.column_config.NumberColumn("Yield", format="%.3f"),
        "Score": st.column_config.NumberColumn("Score", format="%.3f", width="small"),
        "Explanation": st.column_config.TextColumn("Explanation", width="large"),
    }


def result_table(flagged, score_col):
    """Rank the flagged rows and return the display version of the table."""
    if score_col is None:                      # zero-production rows: largest area first
        ranked = flagged.sort_values("Area", ascending=False)
        ranked["Score"] = np.nan
    else:
        ranked = flagged.sort_values(score_col, ascending=False)
        ranked["Score"] = ranked[score_col]
    ranked = ranked.assign(Rank=np.arange(1, len(ranked) + 1))
    ranked = ranked.rename(columns={
        "State_Name": "State", "District_Name": "District", "Crop_Year": "Year",
        "Area": "Area (ha)", "Anomaly_Type": "Type", "Flagged_By": "Flagged by"})
    cols = ["Rank", "State", "District", "Crop", "Year", "Season", "Area (ha)", "Production",
            "Yield", "Score", "Type", "Flagged by", "Explanation"]
    return ranked[cols]


# ---------------------------------------------------------------- pages
def page_home(df, summary):
    d, m = summary["dataset"], summary["models"]
    st.title("Crop Yield Anomaly Detection")
    st.markdown(
        f"Unsupervised detection of unusual district-level crop yields in India, "
        f"{d['year_min']}-{d['year_max']} (INT396 Unsupervised Machine Learning)."
    )

    cols = st.columns(5)
    n = d["rows_modelled"]
    cols[0].metric("Records scored", f"{n:,}")
    cols[1].metric("Isolation Forest", f"{m['if_flagged']:,}")
    cols[2].metric("Local Outlier Factor", f"{m['lof_flagged']:,}")
    cols[3].metric("Flagged by both", f"{m['consensus']:,}")
    cols[4].metric("Zero production", f"{d['rows_zero_production']:,}")
    st.caption(
        f"Each model flags {summary['parameters']['contamination']:.1%} of the scored records "
        f"(a setting, not a finding). Zero-production rows are flagged by a rule and are not scored."
    )

    st.subheader("Method in brief")
    st.markdown(
        "- A yield is judged against **its own crop** and **its own crop in its state**, "
        "never against all crops together.\n"
        "- The models see four numbers per record: how far the yield is from the crop median, "
        "how far from the crop-in-state median (both on a log scale and relative to the usual "
        "spread of that crop), the log of the area, and the year.\n"
        "- **Isolation Forest** and **Local Outlier Factor** score every record. "
        "A record flagged by both is a consensus anomaly.\n"
        "- Every flagged record gets a plain-English explanation and a likely type. "
        "These are statistical flags, not confirmed errors."
    )

    st.subheader("Strongest consensus anomalies")
    top = df[df["Consensus_Flag"]].sort_values("Combined_Score", ascending=False).head(10)
    st.dataframe(result_table(top, "Combined_Score").drop(columns=["Rank", "Flagged by"]),
                 hide_index=True, use_container_width=True, column_config=table_columns())


def page_explorer(df):
    st.title("Anomaly Explorer")
    st.caption("Choose a model and filters. Flagged rows are ranked by anomaly score, "
               "highest first. Leave a filter empty to include everything.")

    r1 = st.columns(3)
    model = r1[0].selectbox("Model", list(MODELS))
    states = r1[1].multiselect("State", df["State_Name"].cat.categories.tolist())
    crops = r1[2].multiselect("Crop", df["Crop"].cat.categories.tolist())
    r2 = st.columns(3)
    seasons = r2[0].multiselect("Season", df["Season"].cat.categories.tolist())
    y_min, y_max = int(df["Crop_Year"].min()), int(df["Crop_Year"].max())
    years = r2[1].slider("Crop year", y_min, y_max, (y_min, y_max))
    types = r2[2].multiselect("Anomaly type", ["Probable data-entry error",
                                               "Extreme but possible", "Zero production"])

    flag_col, score_col = MODELS[model]
    scope = df["Crop_Year"].between(*years)
    if states:
        scope &= df["State_Name"].isin(states)
    if crops:
        scope &= df["Crop"].isin(crops)
    if seasons:
        scope &= df["Season"].isin(seasons)
    if flag_col != "Zero_Production":
        scope &= ~df["Zero_Production"]            # rows in this selection that the models scored
    flagged = df[scope & df[flag_col]]
    if types:
        flagged = flagged[flagged["Anomaly_Type"].isin(types)]

    if flagged.empty:
        st.info("No flagged rows match these filters. Widen the filters or choose another model.")
        return

    table = result_table(flagged, score_col)
    share = len(flagged) / int(scope.sum())
    counts = flagged["Anomaly_Type"].value_counts()
    counts = counts[counts > 0]
    st.markdown(
        f"**{len(flagged):,} flagged rows** ({share:.2%} of the {int(scope.sum()):,} rows in this "
        f"selection). " + ", ".join(f"{k}: {v:,}" for k, v in counts.items())
    )
    if score_col is None:
        st.caption("Zero-production rows have no anomaly score; they are ordered by area, largest first.")
    if len(table) > MAX_TABLE_ROWS:
        st.caption(f"Showing the top {MAX_TABLE_ROWS:,} rows. The download contains all {len(table):,}.")

    st.dataframe(table.head(MAX_TABLE_ROWS), hide_index=True, use_container_width=True,
                 height=520, column_config=table_columns())
    st.download_button("Download filtered results (CSV)",
                       data=table.to_csv(index=False).encode("utf-8"),
                       file_name="flagged_rows.csv", mime="text/csv")


def overview_charts(model):
    left, right = st.columns(2)

    with left:
        g = rate_by_ratio_bin(model)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        colours = [GREEN if "typical" in lab else TERRACOTTA for lab in g["label"]]
        ax.bar(range(len(g)), g["share"].fillna(0), color=colours)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(g["label"], fontsize=8)
        for i, (n_flag, n_rows) in enumerate(zip(g["sum"], g["size"])):
            ax.text(i, (g["share"].fillna(0).iloc[i]) + 1, f"{int(n_flag):,}\nof {int(n_rows):,}",
                    ha="center", va="bottom", fontsize=7, color=TEXT)
        ax.set_ylim(0, max(10, g["share"].max() * 1.3))
        style_axes(ax, "Share flagged by yield relative to crop median",
                   "Yield / median yield of the same crop (all India)", "Rows flagged (%)")
        show(fig)

    with right:
        normal, flagged = scatter_sample(model)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.scatter(normal["Crop_Median_Yield"], normal["Yield"], s=4, color=SAGE, alpha=0.55,
                   label="Not flagged (15,000 sampled)")
        ax.scatter(flagged["Crop_Median_Yield"], flagged["Yield"], s=7, color=TERRACOTTA, alpha=0.7,
                   label="Flagged (all)")
        lims = [normal["Crop_Median_Yield"].min() * 0.5, normal["Crop_Median_Yield"].max() * 2]
        ax.plot(lims, lims, color=FOREST, lw=1, ls="--", label="Yield = crop median")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.legend(fontsize=7.5, loc="upper left")
        style_axes(ax, "Observed yield vs crop median yield",
                   "Median yield of the crop (log scale)", "Observed yield, Production / Area (log scale)")
        show(fig)

    left, right = st.columns(2)

    with left:
        g = by_state(model).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.barh(g["State_Name"].astype(str), g["flagged"], color=GREEN)
        for y, (n_flag, share) in enumerate(zip(g["flagged"], g["share"])):
            ax.text(n_flag, y, f"  {int(n_flag):,} ({share:.1f}%)", va="center", fontsize=7.5)
        ax.set_xlim(0, g["flagged"].max() * 1.25)
        ax.grid(axis="y", visible=False)
        style_axes(ax, "Flagged rows by state (top 12)", "Flagged rows (percentage = share of the state's rows)", "")
        show(fig)

    with right:
        g, overall = by_year(model)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(g["Crop_Year"], g["share"], color=FOREST, marker="o", ms=4, lw=1.6)
        ax.axhline(overall, color=TERRACOTTA, ls="--", lw=1, label=f"Overall: {overall:.2f}%")
        ax.set_ylim(0, max(g["share"].max(), overall) * 1.25)
        ax.legend(fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        style_axes(ax, "Share of rows flagged by crop year", "Crop year", "Rows flagged (%)")
        show(fig)

    hists = score_histograms()
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    for ax, (name, (counts, edges, threshold)) in zip(axes, hists.items()):
        ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=GREEN)
        ax.axvline(threshold, color=TERRACOTTA, ls="--", lw=1.2, label="Flag threshold")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
        style_axes(ax, f"{name}: anomaly score distribution",
                   "Anomaly score (higher = more unusual; top 0.1% clipped)", "Rows (log scale)")
    show(fig)
    st.caption("The score distribution shows where the flag threshold falls. Records just above it "
               "are borderline; ranking by score is more informative than the flag alone.")


def crop_deep_dive(df, model):
    flag_col = MODELS[model][0]
    table = crop_state_table()
    crops = sorted(table["Crop"].unique())
    c1, c2, c3 = st.columns([2, 2, 1])
    crop = c1.selectbox("Crop", crops, index=crops.index("Rice") if "Rice" in crops else 0)
    options = table[table["Crop"] == crop].sort_values("rows", ascending=False)
    rows_by_state = dict(zip(options["State_Name"], options["rows"]))
    state = c2.selectbox("State", list(rows_by_state),
                         format_func=lambda s: f"{s} ({rows_by_state[s]:,} rows)")
    log_scale = c3.checkbox("Log scale", value=True)

    sub = df[(df["Crop"] == crop) & (df["State_Name"] == state) & ~df["Zero_Production"]]
    flagged = sub[sub[flag_col]]
    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.scatter(sub["Crop_Year"] + rng.uniform(-0.2, 0.2, len(sub)), sub["Yield"], s=9,
               color=SAGE, alpha=0.8, label="Other rows")
    ax.scatter(flagged["Crop_Year"] + rng.uniform(-0.2, 0.2, len(flagged)), flagged["Yield"],
               s=36, color=TERRACOTTA, edgecolor="white", linewidth=0.6, label="Flagged", zorder=3)
    yearly = sub.groupby("Crop_Year")["Yield"].median()
    ax.plot(yearly.index, yearly.values, color=FOREST, lw=1.6, label="Median of the year")
    ax.axhline(sub["Ref_Median_Yield"].iloc[0], color=GOLD, ls="--", lw=1, label="Reference median")
    if log_scale:
        ax.set_yscale("log")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    style_axes(ax, f"{crop} in {state}: yield by year ({model})", "Crop year",
               "Yield, Production / Area" + (" (log scale)" if log_scale else ""))
    show(fig)

    n_zero = int(((df["Crop"] == crop) & (df["State_Name"] == state) & df["Zero_Production"]).sum())
    st.caption(f"{len(sub):,} scored rows, {len(flagged):,} flagged. "
               f"{n_zero:,} zero-production rows for this crop and state are not drawn.")
    if not flagged.empty:
        st.dataframe(result_table(flagged, MODELS[model][1]).drop(columns=["State", "Crop"]),
                     hide_index=True, use_container_width=True, column_config=table_columns())


def page_visuals(df):
    st.title("Visualizations")
    model = st.selectbox("Model used in the charts", CHART_MODELS)
    tab_overview, tab_crop = st.tabs(["Overview", "Crop deep dive"])
    with tab_overview:
        overview_charts(model)
    with tab_crop:
        crop_deep_dive(df, model)


def page_dataset(summary):
    d = summary["dataset"]
    st.title("Dataset Overview")
    st.caption("District-wise crop production for India. Yield = Production / Area.")

    facts = pd.DataFrame({
        "Item": ["Rows after cleaning", "Rows scored by the models", "Zero-production rows (rule)",
                 "States and union territories", "Districts", "Crops", "Seasons", "Crop years"],
        "Value": [f"{d['rows_total']:,}", f"{d['rows_modelled']:,}", f"{d['rows_zero_production']:,}",
                  str(d["states"]), str(d["districts"]), str(d["crops"]), str(d["seasons"]),
                  f"{d['year_min']}-{d['year_max']}"],
    })
    st.dataframe(facts, hide_index=True, use_container_width=True)

    st.subheader("Cleaning steps")
    steps = pd.DataFrame(summary["cleaning_steps"]).rename(
        columns={"Rows": "Rows remaining", "Removed": "Rows removed"})
    st.dataframe(steps, hide_index=True, use_container_width=True,
                 column_config={"Rows remaining": st.column_config.NumberColumn(format="%d"),
                                "Rows removed": st.column_config.NumberColumn(format="%d")})
    st.markdown(
        "**Why zero production is set aside.** A log ratio to the median is undefined at zero, and a "
        "zero can mean a failed crop, an unreported value or an entry error; the data cannot say which. "
        "These rows are therefore flagged by a rule (Zero production) and listed separately, not scored.\n\n"
        "**Why aggregates are removed.** Rows such as Total foodgrain are sums of other crops, so they "
        "would be counted twice and compared against single crops.\n\n"
        "**Paddy and Rice.** Paddy is unhusked rice and appears only in states that also report Rice, so "
        "the label was merged into Rice."
    )

    st.subheader("Why yield is compared within a crop")
    g = crop_medians().iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(g["Crop"].astype(str), g["median"], color=GREEN)
    ax.set_xscale("log")
    ax.grid(axis="y", visible=False)
    style_axes(ax, "Median yield of the 15 most reported crops",
               "Median yield, Production / Area (log scale)", "")
    show(fig)
    st.caption("Median yields differ by orders of magnitude between crops, so a raw yield cannot be "
               "compared across crops. Each yield is therefore measured against its own crop.")


def page_evaluation(summary):
    p, m = summary["parameters"], summary["models"]
    s, b = summary["synthetic_test"], summary["bias_checks"]
    n = summary["dataset"]["rows_modelled"]
    st.title("Model Evaluation")

    st.subheader("Setup")
    st.markdown(
        f"Isolation Forest with {p['n_estimators']} trees and Local Outlier Factor with "
        f"{p['lof_neighbors']} neighbours, both on {n:,} scored rows. Contamination is "
        f"{p['contamination']:.1%} for both (set in `train_model.py` with `--contamination`). "
        f"Random seed {p['seed']}. LOF is run on all rows, not a sample. Inputs: "
        f"`{'`, `'.join(p['features'])}`, standardised."
    )

    st.subheader("Model comparison and overlap")
    comp = pd.DataFrame({
        "Model": ["Isolation Forest", "Local Outlier Factor", "Consensus (both)"],
        "Rows flagged": [m["if_flagged"], m["lof_flagged"], m["consensus"]],
        "Share of scored rows": [f"{m['if_flagged'] / n:.2%}", f"{m['lof_flagged'] / n:.2%}",
                                 f"{m['consensus'] / n:.2%}"],
        "Flagged rows within 0.5x-2x of crop median": [
            f"{b['flagged_within_2x_of_crop_median'][k]:.1%}"
            for k in ["Isolation Forest", "LOF", "Consensus"]],
    })
    st.dataframe(comp, hide_index=True, use_container_width=True)
    st.markdown(
        f"The models agree on **{m['consensus']:,}** rows (Jaccard overlap {m['jaccard']:.3f}; "
        f"{m['expected_overlap_if_independent']:.0f} would be expected if they flagged rows "
        f"independently). Isolation Forest isolates globally extreme rows; LOF looks for rows whose "
        f"neighbourhood is sparser than their neighbours' neighbourhoods. The two are different "
        f"definitions of unusual, so a low overlap is expected."
    )

    st.subheader("Bias check: flag rate by farm area")
    dec = pd.DataFrame(summary["area_decile"])
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(dec["Decile"], dec["IF_Rate"] * 100, marker="o", color=FOREST, label="Isolation Forest")
    ax.plot(dec["Decile"], dec["LOF_Rate"] * 100, marker="s", color=TERRACOTTA, label="LOF")
    ax.axhline(p["contamination"] * 100, color=SAGE, ls="--", lw=1, label="Contamination setting")
    ax.set_xticks(dec["Decile"])
    ax.set_ylim(0, None)
    ax.legend(fontsize=8)
    style_axes(ax, "Rows flagged by area decile (1 = smallest areas)", "Area decile",
               "Rows flagged (%)")
    show(fig)
    st.caption("A fair detector should not flag large areas just because they are large. The rate is "
               "U-shaped: highest in the smallest and largest deciles (where yields are noisier or "
               "rarer) and below the contamination setting in the middle deciles, so there is no steady "
               "rise with area.")

    st.subheader("Synthetic anomaly test")
    st.info(
        f"This is a synthetic sanity check, not real ground truth. {s['injected']:,} rows "
        f"({p['inject_frac']:.0%}) of a copy of the data had their yield multiplied or divided by a "
        f"random factor between 5 and 10 (seed {p['seed']}); the pipeline was then re-run and scored "
        f"on how many of these known changes it recovered. Real anomalies in the data that are not "
        f"injected count as false positives, so precision is understated."
    )
    rows = []
    for name, v in s["models"].items():
        rows.append({"Model": name, "Rows flagged": v["flagged"], "Precision": v["precision"],
                     "Recall": v["recall"], "F1": v["f1"], "ROC-AUC (score)": v["roc_auc"],
                     "Recall, yield multiplied": v["recall_multiplied"],
                     "Recall, yield divided": v["recall_divided"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ["Precision", "Recall", "F1", "ROC-AUC (score)",
                                          "Recall, yield multiplied", "Recall, yield divided"]})
    iso, lof = s["models"]["Isolation Forest"], s["models"]["LOF"]
    st.markdown(
        f"Isolation Forest recovered {iso['recall']:.1%} of the injected anomalies with its "
        f"{p['contamination']:.0%} flag budget and ranks them well overall (ROC-AUC {iso['roc_auc']:.3f}). "
        f"LOF recovered {lof['recall']:.1%} (ROC-AUC {lof['roc_auc']:.3f}): a 5-10x change in yield "
        f"moves a row to an extreme but often not a locally sparse place, which is what LOF measures. "
        f"The consensus flag is strict, so it has low recall by construction."
    )

    st.subheader("Anomaly types")
    types = pd.DataFrame({"Type": list(summary["type_counts"]),
                          "Rows": list(summary["type_counts"].values())})
    st.dataframe(types, hide_index=True, use_container_width=True)
    st.caption("Types are rule-based labels: a yield at least 20x above or below the median, or a tiny "
               "area (5 ha or less) with yield at least 5x the median, is a probable data-entry error; "
               "other flagged rows are extreme but possible; zero production with positive area is its "
               "own type. They are heuristics, not confirmed errors.")

    st.subheader("Limitations")
    st.markdown(
        "- There is no labelled ground truth. A flag means statistically unusual, not wrong.\n"
        "- The medians used as references are computed from the data itself, including its anomalies "
        "(medians are robust to a small share of outliers, but not immune).\n"
        "- Crop+state groups with fewer than 10 rows use the all-India crop median instead.\n"
        "- The contamination rate is chosen by the analyst; it fixes how many rows are flagged. "
        "Use the scores to rank rows rather than relying on the cut-off alone.\n"
        "- Some crops (for example Guar seed) have wide natural variation and are flagged more often than others.\n"
        "- Years with few rows (2015 has far fewer than the others) show higher flag rates, partly because "
        "the year input makes a sparsely reported year look more isolated.\n"
        "- The synthetic test only checks one kind of anomaly (a scaled yield) and favours detectors "
        "that find global extremes.\n"
        "- Zero production is not scored, so it cannot be told apart from missing or failed crops."
    )


# ---------------------------------------------------------------- main
def main():
    if not (os.path.exists(DATA_PATH) and os.path.exists(SUMMARY_PATH)):
        st.error("Processed data not found. Run `python train_model.py` first, then reload this page.")
        st.stop()

    df, summary = load_data(), load_summary()

    st.sidebar.markdown("### Crop Yield Anomaly Detection")
    page = st.sidebar.radio("Navigation", ["Home", "Anomaly Explorer", "Visualizations",
                                           "Dataset Overview", "Model Evaluation"],
                            label_visibility="collapsed")
    if page == "Home":
        page_home(df, summary)
    elif page == "Anomaly Explorer":
        page_explorer(df)
    elif page == "Visualizations":
        page_visuals(df)
    elif page == "Dataset Overview":
        page_dataset(summary)
    else:
        page_evaluation(summary)


main()
