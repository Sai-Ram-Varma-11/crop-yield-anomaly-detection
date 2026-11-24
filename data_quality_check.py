
import pandas as pd

df = pd.read_csv("data/raw/crop_production.csv")
df = df.dropna(subset=["Production"]).copy()

df["Yield"] = df["Production"] / df["Area"]

print("\n========== PUNJAB SUGARCANE: 2011 ==========")

records = df[
    (df["State_Name"] == "Punjab") &
    (df["Crop"] == "Sugarcane") &
    (df["Crop_Year"] == 2011)
]

print(records[
    ["District_Name", "Area", "Production", "Yield"]
].to_string(index=False))

print("\n========== PUNJAB SUGARCANE: 2009 ==========")

print(
    df[
        (df["State_Name"] == "Punjab") &
        (df["Crop"] == "Sugarcane") &
        (df["Crop_Year"] == 2009)
    ][["District_Name", "Area", "Production", "Yield"]]
    .to_string(index=False)
)

print("\n========== PUNJAB SUGARCANE: 2012 ==========")

print(
    df[
        (df["State_Name"] == "Punjab") &
        (df["Crop"] == "Sugarcane") &
        (df["Crop_Year"] == 2012)
    ][["District_Name", "Area", "Production", "Yield"]]
    .to_string(index=False)
)
