import sqlite3
import pandas as pd
from sklearn.datasets import fetch_covtype
import os

def main():
    db_path = 'classification.db'
    print("Fetching Forest Cover Type dataset from sklearn...")
    # fetch_covtype returns a Bunch object
    data = fetch_covtype()
    
    # Create DataFrame
    # Columns: 10 quantitative, 4 wilderness area, 40 soil type
    cols = [
        'Elevation', 'Aspect', 'Slope', 
        'Horizontal_Distance_To_Hydrology', 'Vertical_Distance_To_Hydrology',
        'Horizontal_Distance_To_Roadways', 
        'Hillshade_9am', 'Hillshade_Noon', 'Hillshade_3pm',
        'Horizontal_Distance_To_Fire_Points'
    ]
    # Wilderness areas (4)
    cols += [f'Wilderness_Area_{i}' for i in range(4)]
    # Soil types (40)
    cols += [f'Soil_Type_{i}' for i in range(40)]
    
    df = pd.DataFrame(data.data, columns=cols)
    df['target'] = data.target
    
    print(f"Dataset loaded. Shape: {df.shape}")
    
    # Save to SQLite
    print(f"Saving to {db_path}...")
    conn = sqlite3.connect(db_path)
    # Using the table name expected by train_model.py
    df.to_sql('forest_cov_type', conn, if_exists='replace', index=False)
    conn.close()
    print("Database initialized successfully.")

if __name__ == '__main__':
    main()
