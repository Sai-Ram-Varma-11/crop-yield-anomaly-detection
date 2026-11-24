# Crop Yield Anomaly Detection System

An unsupervised machine learning project (INT396 Unsupervised Learning) that finds unusual crop yield patterns in district-wise, season-wise agricultural data from India.

## Project Objective

Identify unusual crop yield observations across states, districts, crops and seasons using Isolation Forest, compare the result with Local Outlier Factor, and present everything in a simple Streamlit dashboard.

## Problem Statement

Crop production changes every year because of weather, pests, prices and farming practices. Checking thousands of district-crop-season records by hand is not practical. This project automatically highlights the records that look unusual so that an analyst knows where to look first.

An anomaly is an unusual observation that needs further investigation. It is not proof of crop failure. A flagged record can also be a data entry error, a change in reporting, or a genuine bumper crop.

## Dataset Source

Government of India Open Government Data Platform, "District-wise, Season-wise Crop Production Statistics":

https://www.data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0

The program detects the column names automatically. It needs State, District, Crop, Season, Year, Area and Production (common spellings such as State_Name, District_Name and Crop_Year are recognised).

## Dataset Download Instructions

1. Open the link above in a browser.
2. Open the dataset resource and use the download option to get the CSV format. The portal may ask you to sign in or register for a free account.
3. Save the CSV file on your computer. Any file name works.

## Where to Place the CSV File

Copy the downloaded CSV into:

```
crop-yield-anomaly-detection/data/raw/
```

Keep only the district-wise dataset CSV in this folder. If several CSV files are present, the program uses the first one that has all the required columns and prints its name.

## Algorithms Used

- Isolation Forest (main model): isolates observations with random splits. Unusual observations are isolated in fewer splits.
- Local Outlier Factor (comparison model): compares the local density around an observation with the density around its neighbours. Observations in sparser areas than their neighbours are flagged.

Both are set to flag about 2% of the records so that the comparison is fair.

## Project Workflow

1. Load the CSV from `data/raw/` and standardise the column names.
2. Clean the data: trim text, remove duplicates, missing values, zero or negative area and zero or non-positive production. Coconut is removed because the portal reports it in nuts instead of tonnes. If the file has unit columns, only Hectare and Tonnes records are kept.
3. Calculate yield as production divided by area.
4. Build features. Area, production and yield are converted to log values and then standardised (z-scores) within each state, district, crop and season group. Each record is therefore compared with the history of the same district, crop and season, so different crops and districts are never compared on raw numbers. Groups with fewer than 5 years of data are removed.
5. Explore the data in the dashboard (state, district, crop and season selection with a production chart).
6. Run Isolation Forest and Local Outlier Factor on the three standardised features.
7. Label each record as Normal or Anomaly and note which algorithm flagged it.
8. Compare the two algorithms by the number of anomalies each found and how much they agree. The dataset has no true anomaly labels, so accuracy cannot be calculated.
9. Show the results in Streamlit.

## Project Files

- `preprocess.py`: loading, cleaning, yield calculation and feature building.
- `model.py`: Isolation Forest, LOF and the full pipeline. Saves `data/processed/results.csv`.
- `app.py`: the Streamlit dashboard.
- `requirements.txt`: Python libraries.

## How to Install Dependencies

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How to Run the Application

```powershell
streamlit run app.py
```

The first launch runs the full pipeline and saves `data/processed/results.csv`, which can take a minute on the full dataset. Later launches load the saved file instantly. To process the data without opening the dashboard, run `python model.py`.

If you replace the CSV in `data/raw/`, delete `data/processed/results.csv` so the results are rebuilt.

## Expected Outputs

- Overview: total records analysed, normal observations and detected anomalies.
- Crop Analysis: pick a state, district, crop and season to see production by year, with anomalous years in red.
- Anomaly Detection: a table of anomalous observations (state, district, crop, season, year, area, production, yield) showing which algorithm detected each one.
- Model Comparison: the number of anomalies found by Isolation Forest and by LOF, how many both found, and their agreement.
