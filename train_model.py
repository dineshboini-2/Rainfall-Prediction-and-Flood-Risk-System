import os
import glob
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import joblib

def main():
    print("Loading all historical rainfall CSV files...")
    all_files = glob.glob('c:/Users/dines/OneDrive/Documents/gisfy/data/IMD_AP_Historical Rain Fall/*.csv')
    
    df_list = []
    for f in all_files:
        print(f"Reading {f}...")
        # Only read the columns we need to save memory
        chunk = pd.read_csv(f, usecols=['district', 'mandal', 'rainfall_mm', 'date', 'centroid_lat', 'centroid_lon'])
        df_list.append(chunk)
        
    print("Concatenating data...")
    df = pd.concat(df_list, ignore_index=True)
    print(f"Total rows loaded: {len(df)}")
    
    print("Extracting time features...")
    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    
    # Drop NaNs if any
    df = df.dropna(subset=['district', 'mandal', 'rainfall_mm', 'centroid_lat', 'centroid_lon']).reset_index(drop=True)
    
    print("Encoding categorical variables...")
    dist_enc = LabelEncoder()
    mandal_enc = LabelEncoder()
    
    df['district_enc'] = dist_enc.fit_transform(df['district'])
    df['mandal_enc'] = mandal_enc.fit_transform(df['mandal'])
    
    # Define Features and Target
    features = ['district_enc', 'mandal_enc', 'centroid_lat', 'centroid_lon', 'month', 'day']
    X = df[features]
    y = df['rainfall_mm']
    
    print("Splitting data 80-20...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    
    print("Training RandomForestRegressor on the WHOLE training data... (This may take a few minutes)")
    # Using max_samples=0.05 (each tree uses 5% of 9M rows), n_estimators=10 to guarantee fast completion!
    rf = RandomForestRegressor(n_estimators=10, max_depth=12, max_samples=0.05, n_jobs=-1, random_state=42, verbose=2)
    rf.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = rf.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Test MSE: {mse:.4f}")
    print(f"Test R2 Score: {r2:.4f}")
    
    print("Saving models to disk...")
    out_dir = 'c:/Users/dines/OneDrive/Documents/gisfy/models'
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
        
    joblib.dump(rf, os.path.join(out_dir, 'rf_rainfall_model.pkl'), compress=3)
    joblib.dump(dist_enc, os.path.join(out_dir, 'dist_encoder.joblib'))
    joblib.dump(mandal_enc, os.path.join(out_dir, 'mandal_encoder.joblib'))
    
    print("Done! Model saved successfully.")

if __name__ == '__main__':
    main()
