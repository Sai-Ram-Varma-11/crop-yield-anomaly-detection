
import pandas as pd

df = pd.read_csv("data/raw/crop_production.csv")

df = df.dropna(subset=["Production"]).copy()

df["Yield"] = df["Production"] / df["Area"]

print("\n========== YIELD STATISTICS ==========")
print(df["Yield"].describe())

print("\n========== HIGHEST YIELD RECORDS ==========")
print(
    df.nlargest(10, "Yield")[
        ["State_Name", "District_Name", "Crop_Year",
         "Season", "Crop", "Area", "Production", "Yield"]
    ].to_string(index=False)
)

print("\n========== ZERO PRODUCTION BY CROP ==========")
print(
    df[df["Production"] == 0]["Crop"]
    .value_counts()
    .head(10)
)

print("\n========== TOP 10 CROPS BY TOTAL PRODUCTION ==========")
print(
    df.groupby("Crop")["Production"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)
