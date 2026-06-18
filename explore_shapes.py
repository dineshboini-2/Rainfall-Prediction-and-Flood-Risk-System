import geopandas as gpd

canals_gdf = gpd.read_file('c:/Users/dines/OneDrive/Documents/gisfy/data/Canals/Canals.shp')
print("Canals Columns:", canals_gdf.columns)
print(canals_gdf.head())

embankments_gdf = gpd.read_file('c:/Users/dines/OneDrive/Documents/gisfy/data/Embankments/Embankments.shp')
print("Embankments Columns:", embankments_gdf.columns)
print(embankments_gdf.head())
