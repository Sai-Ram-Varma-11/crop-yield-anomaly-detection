
import pandas as pd

df = pd.read_csv("data/raw/crop_production.csv")

print("\n========== DATASET OVERVIEW ==========")
print("Total records:", len(df))
print("Total columns:", len(df.columns))

print("\n========== UNIQUE VALUES ==========")
print("States:", df["State_Name"].nunique())
print("Districts:", df["District_Name"].nunique())
print("Crops:", df["Crop"].nunique())
print("Seasons:", df["Season"].unique())
print("Years:", sorted(df["Crop_Year"].unique()))

print("\n========== PRODUCTION STATISTICS ==========")
print(df[["Area", "Production"]].describe())

print("\n========== ZERO OR NEGATIVE VALUES ==========")
print("Zero area:", (df["Area"] == 0).sum())
print("Negative area:", (df["Area"] < 0).sum())
print("Zero production:", (df["Production"] == 0).sum())
print("Negative production:", (df["Production"] < 0).sum())

print("\n========== TOP 10 CROPS BY RECORD COUNT ==========")
print(df["Crop"].value_counts().head(10))

print("\n========== SEASON DISTRIBUTION ==========")
print(df["Season"].value_counts())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())
