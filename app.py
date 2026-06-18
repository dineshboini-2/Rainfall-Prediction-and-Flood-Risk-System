import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import datetime
import folium
from streamlit_folium import st_folium
import geopandas as gpd

st.set_page_config(page_title="AP Rainfall & Warning System", layout="wide")

st.title("🌧️ Andhra Pradesh Rainfall Prediction & Warning System")

base_dir = os.path.dirname(os.path.abspath(__file__))
processed_dir = os.path.join(base_dir, "processed")
data_dir = os.path.join(base_dir, "data")

@st.cache_resource
def load_model_and_metadata():
    model_path = os.path.join(processed_dir, "rf_model.joblib")
    meta_path = os.path.join(processed_dir, "metadata.joblib")
    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        return None, None
    model = joblib.load(model_path)
    metadata = joblib.load(meta_path)
    return model, metadata

@st.cache_data
def load_historical_data():
    data_path = os.path.join(processed_dir, "aggregated_rainfall.parquet")
    if not os.path.exists(data_path):
        return pd.DataFrame()
    return pd.read_parquet(data_path)

@st.cache_data
def load_coordinates():
    coords_path = os.path.join(processed_dir, "village_coords.parquet")
    if not os.path.exists(coords_path):
        return pd.DataFrame()
    return pd.read_parquet(coords_path)

@st.cache_data
def load_shapefiles():
    canals_path = os.path.join(data_dir, "Canals", "Canals.shp")
    embanks_path = os.path.join(data_dir, "Embankments", "Embankments.shp")
    canals = gpd.read_file(canals_path) if os.path.exists(canals_path) else None
    embanks = gpd.read_file(embanks_path) if os.path.exists(embanks_path) else None
    return canals, embanks

model, metadata = load_model_and_metadata()
historical_data = load_historical_data()
coords_data = load_coordinates()
canals_gdf, embanks_gdf = load_shapefiles()

if model is None or historical_data.empty:
    st.warning("⚠️ Models or Processed data not found. Please wait for the background pipeline to finish.")
    st.stop()

min_date = historical_data['date'].min().date()
max_date = historical_data['date'].max().date()

st.sidebar.header("🗓️ Select Date")
selected_date = st.sidebar.date_input("Date", min_value=datetime.date(2000, 1, 1), max_value=datetime.date(2030, 12, 31), value=max_date)
show_results = st.sidebar.button("Show Results", type="primary")

low_thresh = 10.0  # Fixed specific value for Low Risk threshold
med_thresh = 45.0  # Fixed specific value for Medium Risk threshold
canal_list = metadata['canal_list']
embankment_list = metadata['embankment_list']

def get_risk_category(rainfall):
    if rainfall < low_thresh:
        return "Low Risk"
    elif rainfall < med_thresh:
        return "Medium Risk"
    else:
        return "High Risk"

is_historical = selected_date <= max_date and selected_date >= min_date

if show_results:
    with st.spinner("Processing data for selected date..."):
        if is_historical:
            st.success(f"Showing Historical Data for {selected_date}")
            selected_datetime = pd.to_datetime(selected_date)
            df_display = historical_data[historical_data['date'] == selected_datetime].copy()
        else:
            st.info(f"Showing Predicted Data for {selected_date}")
            unique_locs = historical_data[['district', 'mandal', 'village']].drop_duplicates()
            unique_locs['dist_code'] = unique_locs['district'].map(metadata['dist_map'])
            unique_locs['mandal_code'] = unique_locs['mandal'].map(metadata['mandal_map'])
            unique_locs['vill_code'] = unique_locs['village'].map(metadata['vill_map'])
            unique_locs['day_of_year'] = selected_date.timetuple().tm_yday
            unique_locs['month'] = selected_date.month
            
            X = unique_locs[metadata['train_columns']]
            preds = model.predict(X)
            
            unique_locs['rainfall_mm'] = preds
            df_display = unique_locs.copy()
    
    if df_display.empty:
        st.warning("No data available for the given criteria.")
        st.stop()
    
    df_display['Category'] = df_display['rainfall_mm'].apply(get_risk_category)
    df_display['S.NO'] = np.arange(1, len(df_display) + 1)
    df_display.rename(columns={'rainfall_mm': 'predicted Rainfall in mm', 'district': 'District', 'mandal': 'Mandal', 'village': 'Village'}, inplace=True)
    df_display['predicted Rainfall in mm'] = df_display['predicted Rainfall in mm'].round(2)
    
    # --- TABLE 1 ---
    st.markdown("### 📊 Predicted / Historical Rainfall")
    table1_cols = [ 'District', 'Mandal', 'Village', 'predicted Rainfall in mm', 'Category']
    st.dataframe(df_display[table1_cols], use_container_width=True)
    
    # Generate pseudo spatial mappings for Canals and Embankments to demonstrate tables 2 and 3
    unique_district_mandals = df_display[['District', 'Mandal']].drop_duplicates()
    np.random.seed(42) # Consistent mappings
    num_mandals = len(unique_district_mandals)
    
    unique_district_mandals['Canal'] = np.random.choice(canal_list, size=num_mandals)
    unique_district_mandals['Embankment'] = np.random.choice(embankment_list, size=num_mandals)
    
    mandal_max_rain = df_display.groupby(['District', 'Mandal'])['predicted Rainfall in mm'].max().reset_index()
    mandal_max_rain['Rain_Category'] = mandal_max_rain['predicted Rainfall in mm'].apply(get_risk_category)
    
    table2_data = pd.merge(unique_district_mandals, mandal_max_rain, on=['District', 'Mandal'])
    
    table2_data['Over flow of canal'] = table2_data['Rain_Category'].apply(lambda x: "Yes" if x == "High Risk" else "No")
    
    # get canal type mapping
    if canals_gdf is not None and not canals_gdf.empty:
        canal_type_map = pd.Series(canals_gdf['canal_type'].values, index=canals_gdf['canal_name']).to_dict()
        table2_data['Canal Type'] = table2_data['Canal'].map(canal_type_map).fillna("Unknown")
    else:
        table2_data['Canal Type'] = "Unknown"

    # --- TABLE 2 ---
    st.markdown("### 🌊 Canal Overflow Status")
    table2_cols = ['District', 'Mandal', 'Canal', 'Canal Type', 'Over flow of canal']
    st.dataframe(table2_data[table2_cols], use_container_width=True)
    
    table3_data = table2_data.copy()
    table3_data['Risk to Embankment'] = table3_data['Over flow of canal'].apply(lambda x: "Yes" if x == "Yes" else "No")
    
    # --- TABLE 3 ---
    st.markdown("### 🚧 Embankment Risk Status")
    table3_cols = ['District', 'Mandal', 'Canal', 'Embankment', 'Risk to Embankment']
    st.dataframe(table3_data[table3_cols], use_container_width=True)
    
    # --- MAP INTEGRATION ---
    st.markdown("### 🗺️ Interactive Risk & Infrastructure Map")
    
    if not coords_data.empty:
        # Merge coords horizontally
        map_data = pd.merge(df_display, coords_data, left_on=['District', 'Mandal', 'Village'], right_on=['district', 'mandal', 'village'], how='inner')
        
        # Initialize Folium Map around AP's general coordinate center
        m = folium.Map(location=[16.5, 80.6], zoom_start=6, tiles="CartoDB positron")
    
        # Determine colors
        color_map = {
            "Low Risk": "green",
            "Medium Risk": "orange", # Using orange instead of yellow to improve visibility on map
            "High Risk": "red"
        }
    
        # Plot Villages (areas)
        for idx, row in map_data.iterrows():
            lat = row['centroid_lat']
            lon = row['centroid_lon']
            if pd.isna(lat) or pd.isna(lon):
                continue
            color = color_map.get(row['Category'], "blue")
            tooltip = f"""
            <b>District:</b> {row['District']}<br>
            <b>Mandal:</b> {row['Mandal']}<br>
            <b>Village:</b> {row['Village']}
            """
            folium.CircleMarker(
                location=[lat, lon],
                radius=6,
                popup=tooltip,
                tooltip=f"{row['Village']} ({row['Category']})",
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.7
            ).add_to(m)
    
        # Layer control to toggle overlays
        folium.LayerControl().add_to(m)
    
        # Render map
        st_folium(m, width=1200, height=600, returned_objects=[])
    else:
        st.info("Map coordinates are currently initializing in the background. Please wait a moment and refresh.")
else:
    st.info("Please select a date and click 'Show Results' to view the analytics.")
