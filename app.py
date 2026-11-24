import pandas as pd
import plotly.express as px
import streamlit as st

from model import RESULTS_PATH, run_pipeline

st.set_page_config(page_title="Crop Yield Anomaly Detection", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    h1 {color: #14532d;}
    h2 {color: #166534; margin-top: 1.5rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_results():
    if RESULTS_PATH.exists():
        return pd.read_csv(RESULTS_PATH)
    return run_pipeline()


def pick(label, options, preferred):
    index = options.index(preferred) if preferred in options else 0
    return st.selectbox(label, options, index=index)


st.title("Crop Yield Anomaly Detection")
st.caption(
    "Unsupervised detection of unusual crop yield patterns in district-wise, season-wise "
    "agricultural data using Isolation Forest and Local Outlier Factor."
)

try:
    with st.spinner("Preparing data and running the models (first run only)..."):
        df = load_results()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

st.info(
    "An anomaly is an unusual observation compared with the history of the same district, crop "
    "and season. It is a signal that needs further investigation, not proof of crop failure."
)

df["Status"] = df["Detected_By"].map(lambda x: "Normal" if x == "Normal" else "Anomaly")
anomalies = df[df["Status"] == "Anomaly"]

st.header("Overview")
c1, c2, c3 = st.columns(3)
with c1.container(border=True):
    st.metric("Total records analysed", f"{len(df):,}")
with c2.container(border=True):
    st.metric("Normal observations", f"{len(df) - len(anomalies):,}")
with c3.container(border=True):
    st.metric("Detected anomalies", f"{len(anomalies):,}")
st.caption("An observation counts as an anomaly when at least one of the two algorithms flags it.")

st.header("Crop Analysis")
top = anomalies.sort_values("IF_Score", ascending=False).iloc[0] if len(anomalies) else df.iloc[0]
col1, col2, col3, col4 = st.columns(4)
with col1:
    state = pick("State", sorted(df["State"].unique()), top["State"])
subset = df[df["State"] == state]
with col2:
    district = pick("District", sorted(subset["District"].unique()), top["District"])
subset = subset[subset["District"] == district]
with col3:
    crop = pick("Crop", sorted(subset["Crop"].unique()), top["Crop"])
subset = subset[subset["Crop"] == crop]
with col4:
    season = pick("Season", sorted(subset["Season"].unique()), top["Season"])
subset = subset[subset["Season"] == season].sort_values("Year")

fig = px.bar(
    subset,
    x="Year",
    y="Production",
    color="Status",
    color_discrete_map={"Normal": "#16a34a", "Anomaly": "#dc2626"},
    hover_data={"Area": ":.1f", "Yield": ":.2f", "Detected_By": True, "Status": False},
    title=f"Production over the years: {crop} in {district}, {state} ({season})",
)
fig.update_xaxes(dtick=1)
fig.update_yaxes(title="Production")
fig.update_layout(plot_bgcolor="white", legend_title_text="")
st.plotly_chart(fig, width="stretch")
st.caption("Red bars are years flagged as unusual compared with the other years of this district, crop and season.")

st.header("Anomaly Detection")
choice = st.selectbox("Show anomalies detected by", ["All", "Isolation Forest", "LOF", "Both"])
shown = anomalies
if choice == "Isolation Forest":
    shown = anomalies[anomalies["IF_Anomaly"]]
elif choice == "LOF":
    shown = anomalies[anomalies["LOF_Anomaly"]]
elif choice == "Both":
    shown = anomalies[anomalies["Detected_By"] == "Both"]
st.write(f"{len(shown):,} anomalous observations, most unusual first.")
table = shown.sort_values("IF_Score", ascending=False)[
    ["State", "District", "Crop", "Season", "Year", "Area", "Production", "Yield", "Detected_By"]
].rename(columns={"Detected_By": "Detected By"})
st.dataframe(table.round({"Area": 1, "Production": 1, "Yield": 3}), width="stretch", hide_index=True)

st.header("Model Comparison")
only_if = int((anomalies["Detected_By"] == "Isolation Forest").sum())
only_lof = int((anomalies["Detected_By"] == "LOF").sum())
both = int((anomalies["Detected_By"] == "Both").sum())
agreement = both / len(anomalies) * 100 if len(anomalies) else 0
m1, m2, m3, m4 = st.columns(4)
m1.metric("Isolation Forest", f"{only_if + both:,}")
m2.metric("Local Outlier Factor", f"{only_lof + both:,}")
m3.metric("Flagged by both", f"{both:,}")
m4.metric("Agreement", f"{agreement:.1f}%")
comparison = pd.DataFrame(
    {
        "Algorithm": ["Isolation Forest", "Local Outlier Factor", "Detected by both"],
        "Anomalies": [only_if + both, only_lof + both, both],
    }
)
fig2 = px.bar(
    comparison,
    x="Algorithm",
    y="Anomalies",
    color="Algorithm",
    text="Anomalies",
    color_discrete_sequence=["#166534", "#2563eb", "#9333ea"],
)
fig2.update_layout(plot_bgcolor="white", showlegend=False)
st.plotly_chart(fig2, width="stretch")
st.caption(
    "The data has no true anomaly labels, so the two algorithms are compared by how many "
    "observations each flags and how much they agree. Agreement is the share of flagged "
    "observations that both algorithms flagged."
)
