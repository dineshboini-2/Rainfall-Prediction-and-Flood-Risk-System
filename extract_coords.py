import pandas as pd
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base_dir, "data")
rain_dir = os.path.join(data_dir, "IMD_AP_Historical Rain Fall")
processed_dir = os.path.join(base_dir, "processed")

if not os.path.exists(processed_dir):
    os.makedirs(processed_dir)

files = [f for f in os.listdir(rain_dir) if f.endswith(".csv")]

coords_list = []
for file in files:
    print(f"Extracting coords from {file}...")
    file_path = os.path.join(rain_dir, file)
    df = pd.read_csv(file_path, usecols=['district', 'mandal', 'village', 'centroid_lat', 'centroid_lon'])
    unique_coords = df.drop_duplicates(subset=['district', 'mandal', 'village'])
    coords_list.append(unique_coords)

print("Concatenating and saving...")
final_coords = pd.concat(coords_list).drop_duplicates(subset=['district', 'mandal', 'village'])
output_path = os.path.join(processed_dir, "village_coords.parquet")
final_coords.to_parquet(output_path, index=False)
print(f"Saved {final_coords.shape[0]} unique location coordinates to {output_path}")
