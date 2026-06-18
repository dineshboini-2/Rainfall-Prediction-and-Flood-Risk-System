import pandas as pd
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from datetime import datetime

base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base_dir, "data")
rain_dir = os.path.join(data_dir, "IMD_AP_Historical Rain Fall")
processed_dir = os.path.join(base_dir, "processed")

if not os.path.exists(processed_dir):
    os.makedirs(processed_dir)

processed_file = os.path.join(processed_dir, "aggregated_rainfall.parquet")
model_file = os.path.join(processed_dir, "rf_model.joblib")
metadata_file = os.path.join(processed_dir, "metadata.joblib")

print("1. Starting Aggregation Pipeline...")

aggregated_dfs = []
for file in os.listdir(rain_dir):
    if file.endswith(".csv"):
        print(f"Processing {file}...")
        file_path = os.path.join(rain_dir, file)
        chunk_iter = pd.read_csv(file_path, chunksize=1000000, parse_dates=['date'])
        
        file_agg = []
        for i, chunk in enumerate(chunk_iter):
            print(f"  - chunk {i}...")
            chunk = chunk[['district', 'mandal', 'village', 'date', 'rainfall_mm']]
            agg_chunk = chunk.groupby(['district', 'mandal', 'village', 'date'], as_index=False)['rainfall_mm'].mean()
            file_agg.append(agg_chunk)
            
        file_df = pd.concat(file_agg, ignore_index=True)
        file_df = file_df.groupby(['district', 'mandal', 'village', 'date'], as_index=False)['rainfall_mm'].mean()
        aggregated_dfs.append(file_df)

print("2. Stitching years together...")
full_df = pd.concat(aggregated_dfs, ignore_index=True)
full_df = full_df.groupby(['district', 'mandal', 'village', 'date'], as_index=False)['rainfall_mm'].mean()

full_df = full_df.sort_values(by='date')
full_df.to_parquet(processed_file, index=False)
print(f"Saved aggregated data to {processed_file}. Shape: {full_df.shape}")

print("3. Feature Engineering for ML...")
full_df['day_of_year'] = full_df['date'].dt.dayofyear
full_df['month'] = full_df['date'].dt.month
full_df['year'] = full_df['date'].dt.year

dist_map = {name: i for i, name in enumerate(full_df['district'].unique())}
mandal_map = {name: i for i, name in enumerate(full_df['mandal'].unique())}
vill_map = {name: i for i, name in enumerate(full_df['village'].unique())}

full_df['dist_code'] = full_df['district'].map(dist_map)
full_df['mandal_code'] = full_df['mandal'].map(mandal_map)
full_df['vill_code'] = full_df['village'].map(vill_map)

rain_only = full_df[full_df['rainfall_mm'] > 0]['rainfall_mm']
if len(rain_only) > 0:
    low_thresh = rain_only.quantile(0.33)
    med_thresh = rain_only.quantile(0.66)
else:
    low_thresh = 5.0
    med_thresh = 15.0

print(f"Stat Cutoffs -> Low: < {low_thresh:.2f}mm, Med: < {med_thresh:.2f}mm, High: >= {med_thresh:.2f}mm")

print("4. Training Model (80/20)...")
max_samples = 1000000 
if len(full_df) > max_samples:
    print(f"Sampling down to {max_samples} for training...")
    train_df = full_df.sample(max_samples, random_state=42)
else:
    train_df = full_df

train_df = train_df.dropna(subset=['rainfall_mm', 'dist_code', 'mandal_code', 'vill_code', 'day_of_year', 'month'])

X = train_df[['dist_code', 'mandal_code', 'vill_code', 'day_of_year', 'month']]
y = train_df['rainfall_mm']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestRegressor(n_estimators=20, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

score = rf.score(X_test, y_test)
print(f"Test R^2 Score: {score:.3f}")

print("5. Saving metadata and model...")
joblib.dump(rf, model_file)

import geopandas as gpd
canals_shp = os.path.join(data_dir, "Canals", "Canals.shp")
embanks_shp = os.path.join(data_dir, "Embankments", "Embankments.shp")

canals = gpd.read_file(canals_shp, rows=200).drop(columns=['geometry'])
embankments = gpd.read_file(embanks_shp, rows=200).drop(columns=['geometry'])

canal_names = canals['canal_name'].dropna().unique().tolist()
embankment_names = embankments['name'].dropna().unique().tolist()

metadata = {
    'dist_map': dist_map,
    'mandal_map': mandal_map,
    'vill_map': vill_map,
    'low_thresh': low_thresh,
    'med_thresh': med_thresh,
    'canal_list': canal_names,
    'embankment_list': embankment_names,
    'train_columns': list(X.columns)
}

joblib.dump(metadata, metadata_file)
print("Pipeline Successfully Completed!")
