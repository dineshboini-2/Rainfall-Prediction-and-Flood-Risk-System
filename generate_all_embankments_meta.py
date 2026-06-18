import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import os

def main():
    print("Loading datasets...")
    # Load embankments and canals
    emb = gpd.read_file('c:/Users/dines/OneDrive/Documents/gisfy/data/Embankments/Embankments.shp')
    can = gpd.read_file('c:/Users/dines/OneDrive/Documents/gisfy/data/Canals/Canals.shp')
    
    # Reproject
    emb = emb.to_crs(epsg=32644)
    if can.crs is None: can.set_crs(epsg=4326, inplace=True)
    can = can.to_crs(epsg=32644)
    
    # Load villages to get mandals
    df = pd.read_csv('c:/Users/dines/OneDrive/Documents/gisfy/data/IMD_AP_Historical Rain Fall/AP_Village_Daily_Rainfall_21_r.csv', usecols=['district', 'mandal', 'centroid_lat', 'centroid_lon']).drop_duplicates()
    
    # Create mandal geometry
    geometry = [Point(xy) for xy in zip(df['centroid_lon'], df['centroid_lat'])]
    mandals_gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    mandals_gdf = mandals_gdf.to_crs(epsg=32644)
    
    print("Joining nearest mandal to each embankment...")
    emb_mandal = gpd.sjoin_nearest(emb[['name', 'district', 'geometry']], mandals_gdf[['mandal', 'geometry']], how='left')
    emb_mandal = emb_mandal.drop_duplicates(subset=['name']).reset_index(drop=True)
    
    print("Joining nearest canal to each embankment...")
    emb_final = gpd.sjoin_nearest(emb_mandal.drop(columns=['index_right']), can[['canal_name', 'geometry']], how='left')
    emb_final = emb_final.drop_duplicates(subset=['name']).reset_index(drop=True)
    
    # Select final mapping columns
    final_meta = emb_final[['district', 'mandal', 'canal_name', 'name']].copy()
    final_meta.rename(columns={'name': 'embankment_name'}, inplace=True)
    
    # Handle missing canal names
    final_meta['canal_name'].fillna('None', inplace=True)
    
    # Save to CSV
    out_dir = 'c:/Users/dines/OneDrive/Documents/gisfy/models'
    final_meta.to_csv(os.path.join(out_dir, 'all_embankments_meta.csv'), index=False)
    print("Saved all_embankments_meta.csv successfully!")

if __name__ == '__main__':
    main()
