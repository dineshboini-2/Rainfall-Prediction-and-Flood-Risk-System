import os
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import glob

def main():
    print("Loading one historical data file to extract unique villages...")
    # Load just one file to extract unique districts, mandals, villages (they are same across files)
    all_files = glob.glob('c:/Users/dines/OneDrive/Documents/gisfy/data/IMD_AP_Historical Rain Fall/*.csv')
    df = pd.read_csv(all_files[0])
    
    unique_villages = df[['district', 'mandal', 'village', 'centroid_lat', 'centroid_lon']].drop_duplicates().reset_index(drop=True)
    print(f"Extracted {len(unique_villages)} unique villages coordinates.")
    
    # Create GeoDataFrame for Villages
    geometry = [Point(xy) for xy in zip(unique_villages['centroid_lon'], unique_villages['centroid_lat'])]
    villages_gdf = gpd.GeoDataFrame(unique_villages, geometry=geometry, crs="EPSG:4326")
    
    # Reproject to a metric CRS suitable for AP (UTM Zone 44N - EPSG: 32644)
    villages_gdf = villages_gdf.to_crs(epsg=32644)
    
    print("Loading Shapefiles...")
    canals_gdf = gpd.read_file('c:/Users/dines/OneDrive/Documents/gisfy/data/Canals/Canals.shp')
    embankments_gdf = gpd.read_file('c:/Users/dines/OneDrive/Documents/gisfy/data/Embankments/Embankments.shp')
    
    # Reproject shapefiles
    if canals_gdf.crs is None or canals_gdf.crs.to_string() != "EPSG:32644":
        if canals_gdf.crs is None: canals_gdf.set_crs(epsg=4326, inplace=True)
        canals_gdf = canals_gdf.to_crs(epsg=32644)
    
    if embankments_gdf.crs is None or embankments_gdf.crs.to_string() != "EPSG:32644":
        if embankments_gdf.crs is None: embankments_gdf.set_crs(epsg=4326, inplace=True)
        embankments_gdf = embankments_gdf.to_crs(epsg=32644)
        
    print("Performing Spatial Joins (Max distance: 5 km or 5000 meters)...")
    # Join closest Canal within 5 km
    villages_with_canals = gpd.sjoin_nearest(
        villages_gdf, 
        canals_gdf[['canal_name', 'canal_type', 'geometry']], 
        how='left', 
        max_distance=5000, 
        distance_col='dist_to_canal'
    )
    
    # Drop duplicates if multiple nearest components are at exact same distance
    villages_with_canals = villages_with_canals.drop_duplicates(subset=['district', 'mandal', 'village']).reset_index(drop=True)
    villages_with_canals.drop(columns=['index_right'], inplace=True, errors='ignore')
    
    # Join closest Embankment within 5 km
    final_meta = gpd.sjoin_nearest(
        villages_with_canals, 
        embankments_gdf[['name', 'geometry']], 
        how='left', 
        max_distance=5000, 
        distance_col='dist_to_embankment'
    )
    
    final_meta = final_meta.drop_duplicates(subset=['district', 'mandal', 'village']).reset_index(drop=True)
    
    # Rename for clarity
    final_meta.rename(columns={'name': 'embankment_name'}, inplace=True)
    
    # Drop geometry and save as CSV
    final_csv = pd.DataFrame(final_meta.drop(columns=['geometry']))
    
    # Missing names fill with "None"
    final_csv['canal_name'].fillna('None', inplace=True)
    final_csv['canal_type'].fillna('None', inplace=True)
    final_csv['embankment_name'].fillna('None', inplace=True)
    
    out_dir = 'c:/Users/dines/OneDrive/Documents/gisfy/models'
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
        
    out_path = os.path.join(out_dir, 'village_spatial_meta.csv')
    final_csv.to_csv(out_path, index=False)
    print(f"Successfully saved metadata to {out_path}!")

if __name__ == '__main__':
    main()