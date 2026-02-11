import os
import json
import sqlite3
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(__file__)
DB_PATH = os.path.join(BASE_DIR, 'classification.db')
INSIGHTS_PATH = os.path.join(BASE_DIR, 'insights.db')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'model.pkl')
METADATA_PATH = os.path.join(BASE_DIR, 'models', 'metadata.json')

# Re-define FeatureEngineer for joblib loading
class FeatureEngineer:
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        if 'Horizontal_Distance_To_Hydrology' in X.columns and 'Vertical_Distance_To_Hydrology' in X.columns:
            X['Hydrology_Distance'] = (X['Horizontal_Distance_To_Hydrology']**2 + X['Vertical_Distance_To_Hydrology']**2) ** 0.5
        if 'Horizontal_Distance_To_Roadways' in X.columns and 'Horizontal_Distance_To_Fire_Points' in X.columns:
            X['Road_Fire_Distance_Ratio'] = X['Horizontal_Distance_To_Roadways'] / (X['Horizontal_Distance_To_Fire_Points'] + 1e-3)
        if 'Elevation' in X.columns and 'Slope' in X.columns:
            X['Elevation_Slope_Interaction'] = X['Elevation'] * X['Slope']
        if 'Aspect' in X.columns:
            rad = np.deg2rad(X['Aspect'] % 360)
            X['Aspect_sin'] = np.sin(rad)
            X['Aspect_cos'] = np.cos(rad)
            X = X.drop(columns=['Aspect'])
        return X

# Load model globally
model = joblib.load(MODEL_PATH)

def discover_table_name(db_path: str):
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [r[0] for r in cur.fetchall()]
        for t in tables:
            try:
                cols = [r[1] for r in cur.execute(f'PRAGMA table_info({t})').fetchall()]
                if 'target' in cols and any(c.startswith('Soil_Type_') for c in cols):
                    conn.close()
                    return t
            except Exception:
                pass
        conn.close()
    except Exception:
        pass
    return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/metadata', methods=['GET'])
def get_metadata():
    print("Fetching metadata...")
    metadata = {}
    # Load from insights.db
    if os.path.exists(INSIGHTS_PATH):
        try:
            conn = sqlite3.connect(INSIGHTS_PATH)
            cur = conn.cursor()
            cur.execute("CREATE TABLE IF NOT EXISTS model_metrics (accuracy REAL, macro_f1 REAL, model_name TEXT, sample_n INTEGER, trained_at TEXT)")
            cur.execute("SELECT accuracy, macro_f1, model_name, sample_n, trained_at FROM model_metrics ORDER BY trained_at DESC LIMIT 1")
            row = cur.fetchone()
            conn.close()
            if row:
                metadata = {'accuracy': row[0], 'macro_f1': row[1], 'model_name': row[2], 'sample_n': row[3], 'trained_at': row[4]}
        except Exception as e:
            print(f"Error loading insights.db: {e}")
    
    if not metadata and os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, 'r') as f:
                metadata = json.load(f)
        except Exception as e:
            print(f"Error loading metadata.json: {e}")
            
    # Add EDA stats
    stats = {'n_samples': 0, 'class_distribution': [], 'feature_defaults': {}}
    try:
        if os.path.exists(DB_PATH):
            conn = sqlite3.connect(DB_PATH)
            table = discover_table_name(DB_PATH)
            
            if table:
                print(f"Discovered table: {table}")
                # Total rows
                cur = conn.cursor()
                cur.execute(f'SELECT COUNT(*) FROM {table}')
                stats['n_samples'] = cur.fetchone()[0]
                
                # Class counts
                df_counts = pd.read_sql_query(f'SELECT target, COUNT(*) AS cnt FROM {table} GROUP BY target ORDER BY target', conn)
                stats['class_distribution'] = df_counts.to_dict(orient='records')
                
                # Feature means for defaults
                cols = ['Elevation','Aspect','Slope','Horizontal_Distance_To_Hydrology','Vertical_Distance_To_Hydrology','Horizontal_Distance_To_Roadways','Hillshade_9am','Hillshade_Noon','Hillshade_3pm','Horizontal_Distance_To_Fire_Points']
                q = 'SELECT ' + ','.join([f'AVG({c}) AS {c}' for c in cols]) + f' FROM {table}'
                df_means = pd.read_sql_query(q, conn)
                if not df_means.empty:
                    row = df_means.iloc[0].to_dict()
                    stats['feature_defaults'] = {k: float(v) if v is not None else 0.0 for k, v in row.items()}
            else:
                print("No suitable table found in classification.db")
                stats['error'] = "No data table found in database. Please run the training script or upload data."
            
            conn.close()
        else:
            print(f"Database not found at {DB_PATH}")
            stats['error'] = "Database file missing."
    except Exception as e:
        print(f"Error fetching stats: {e}")
        stats['error'] = str(e)

    return jsonify({
        'metadata': metadata,
        'stats': stats
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        # The frontend will send the 10 continuous features + wilderness_idx + soil_idx
        input_data = {
            'Elevation': float(data['Elevation']),
            'Aspect': float(data['Aspect']),
            'Slope': float(data['Slope']),
            'Horizontal_Distance_To_Hydrology': float(data['Horizontal_Distance_To_Hydrology']),
            'Vertical_Distance_To_Hydrology': float(data['Vertical_Distance_To_Hydrology']),
            'Horizontal_Distance_To_Roadways': float(data['Horizontal_Distance_To_Roadways']),
            'Hillshade_9am': float(data['Hillshade_9am']),
            'Hillshade_Noon': float(data['Hillshade_Noon']),
            'Hillshade_3pm': float(data['Hillshade_3pm']),
            'Horizontal_Distance_To_Fire_Points': float(data['Horizontal_Distance_To_Fire_Points'])
        }
        
        wilderness_idx = int(data.get('wilderness_idx', 0))
        soil_idx = int(data.get('soil_idx', 0))
        
        for i in range(4):
            input_data[f'Wilderness_Area_{i}'] = 1 if i == wilderness_idx else 0
        for i in range(40):
            input_data[f'Soil_Type_{i}'] = 1 if i == soil_idx else 0
            
        X_input = pd.DataFrame([input_data])
        prediction = model.predict(X_input)[0]
        
        return jsonify({'prediction': int(prediction)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
