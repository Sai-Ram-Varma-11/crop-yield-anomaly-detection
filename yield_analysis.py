
import pandas as pd

df = pd.read_csv("data/raw/crop_production.csv")
df = df.dropna(subset=["Production"]).copy()

df["Yield"] = df["Production"] / df["Area"]

print("\n========== YIELD PERCENTILES ==========")
print(
    df["Yield"].quantile(
        [0, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999, 1]
    )
)

print("\n========== EXTREME YIELD COUNTS ==========")
for limit in [100, 500, 1000, 5000, 10000]:
    print(f"Yield above {limit}: {(df['Yield'] > limit).sum()}")

print("\n========== EXTREME RECORDS WITH AREA ==========")
print(
    df.nlargest(15, "Yield")[
        ["State_Name", "District_Name", "Crop_Year",
         "Crop", "Area", "Production", "Yield"]
    ].to_string(index=False)
)

print("\n========== SUGAR CANE YIELD BY YEAR ==========")
sugarcane = df[df["Crop"] == "Sugarcane"]

print(
    sugarcane.groupby("Crop_Year")["Yield"]
    .median()
    .tail(15)
)
