import sqlite3
import json
import joblib
import numpy as np
import pandas as pd
import datetime
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier

class FeatureEngineer(BaseEstimator, TransformerMixin):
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

def load_data(db_path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query('SELECT * FROM forest_cov_type', conn)
    conn.close()
    return df

def get_base_columns():
    cont = ['Elevation','Aspect','Slope','Horizontal_Distance_To_Hydrology','Vertical_Distance_To_Hydrology','Horizontal_Distance_To_Roadways','Hillshade_9am','Hillshade_Noon','Hillshade_3pm','Horizontal_Distance_To_Fire_Points']
    wilderness = [f'Wilderness_Area_{i}' for i in range(4)]
    soil = [f'Soil_Type_{i}' for i in range(40)]
    return cont + wilderness + soil

def main():
    df = load_data('classification.db')
    sample_n = min(50000, len(df))
    df = df.sample(sample_n, random_state=42)
    y = df['target'].astype(int)
    X = df.drop(columns=['target'])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe = Pipeline(steps=[
        ('features', FeatureEngineer()),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    models_dir = 'models'
    import os
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(pipe, os.path.join(models_dir, 'model.pkl'))
    meta = {
        'accuracy': acc,
        'macro_f1': f1,
        'base_columns': get_base_columns(),
        'class_labels': sorted(df['target'].unique().tolist())
    }
    with open(os.path.join(models_dir, 'metadata.json'), 'w') as f:
        json.dump(meta, f)
    try:
        conn_i = sqlite3.connect('insights.db')
        cur = conn_i.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS model_metrics(
                accuracy REAL,
                macro_f1 REAL,
                model_name TEXT,
                sample_n INTEGER,
                trained_at TEXT
            )
        """)
        cur.execute(
            "INSERT INTO model_metrics(accuracy, macro_f1, model_name, sample_n, trained_at) VALUES(?,?,?,?,?)",
            (acc, f1, 'RandomForest', int(sample_n), datetime.datetime.utcnow().isoformat())
        )
        conn_i.commit()
        conn_i.close()
    except Exception:
        pass
    print({'accuracy': acc, 'macro_f1': f1})

if __name__ == '__main__':
    main()
