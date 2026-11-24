
import pandas as pd

df = pd.read_csv("data/raw/crop_production.csv")
df = df.dropna(subset=["Production"]).copy()

df["Yield"] = df["Production"] / df["Area"]

print("\n========== PUNJAB SUGARCANE BY YEAR ==========")

punjab = df[
    (df["State_Name"] == "Punjab") &
    (df["Crop"] == "Sugarcane")
]

print(
    punjab.groupby("Crop_Year")["Yield"]
    .agg(["count", "median", "mean", "max"])
    .tail(15)
)

print("\n========== 2011 SUGARCANE BY STATE ==========")

sugar_2011 = df[
    (df["Crop"] == "Sugarcane") &
    (df["Crop_Year"] == 2011)
]

print(
    sugar_2011.groupby("State_Name")["Yield"]
    .agg(["count", "median", "mean", "max"])
    .sort_values("median", ascending=False)
    .head(15)
)

print("\n========== AREA DISTRIBUTION ==========")
print(df["Area"].describe())

print("\n========== PRODUCTION DISTRIBUTION ==========")
print(df["Production"].describe())
