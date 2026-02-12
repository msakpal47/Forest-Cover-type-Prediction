import json
import os

import joblib
import numpy as np
import pandas as pd
import __main__
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from sklearn.base import BaseEstimator, TransformerMixin


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_float(value):
    if value is None:
        return None
    if isinstance(value, (int, float, np.number)):
        return float(value)
    s = str(value).strip()
    if s == "":
        return None
    return float(s)


def _ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in columns:
        if c not in out.columns:
            out[c] = 0
    out = out[columns]
    return out


def _make_placeholder_model(class_labels: list[int]):
    class _Placeholder:
        def __init__(self, labels):
            self._labels = labels or [1]

        def predict(self, X):
            return np.array([self._labels[0]] * len(X))

    return _Placeholder(class_labels)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "Horizontal_Distance_To_Hydrology" in X.columns and "Vertical_Distance_To_Hydrology" in X.columns:
            X["Hydrology_Distance"] = (
                (X["Horizontal_Distance_To_Hydrology"] ** 2 + X["Vertical_Distance_To_Hydrology"] ** 2) ** 0.5
            )
        if "Horizontal_Distance_To_Roadways" in X.columns and "Horizontal_Distance_To_Fire_Points" in X.columns:
            X["Road_Fire_Distance_Ratio"] = X["Horizontal_Distance_To_Roadways"] / (
                X["Horizontal_Distance_To_Fire_Points"] + 1e-3
            )
        if "Elevation" in X.columns and "Slope" in X.columns:
            X["Elevation_Slope_Interaction"] = X["Elevation"] * X["Slope"]
        if "Aspect" in X.columns:
            rad = np.deg2rad(X["Aspect"] % 360)
            X["Aspect_sin"] = np.sin(rad)
            X["Aspect_cos"] = np.cos(rad)
            X = X.drop(columns=["Aspect"])
        return X


def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app)

    models_dir = os.path.join(app.root_path, "models")
    metadata_path = os.path.join(models_dir, "metadata.json")
    model_path = os.path.join(models_dir, "model.pkl")

    metadata = None
    model = None

    def get_metadata():
        nonlocal metadata
        if metadata is None:
            if os.path.exists(metadata_path):
                metadata = _load_json(metadata_path)
            else:
                metadata = {"base_columns": [], "class_labels": [1]}
        return metadata

    def get_model():
        nonlocal model
        if model is None:
            meta = get_metadata()
            if os.path.exists(model_path):
                setattr(__main__, "FeatureEngineer", FeatureEngineer)
                model = joblib.load(model_path)
            else:
                model = _make_placeholder_model(meta.get("class_labels") or [1])
        return model

    @app.get("/")
    def home():
        meta = get_metadata()
        return render_template(
            "index.html",
            base_columns=meta.get("base_columns", []),
            model_available=os.path.exists(model_path),
        )

    @app.get("/api/metadata")
    def api_metadata():
        meta = get_metadata()
        return jsonify(
            {
                **meta,
                "model_available": os.path.exists(model_path),
                "metadata_available": os.path.exists(metadata_path),
            }
        )

    @app.post("/api/predict")
    def api_predict():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Invalid JSON payload"}), 400

        meta = get_metadata()
        cols = meta.get("base_columns", [])
        if not isinstance(cols, list) or not cols:
            return jsonify({"error": "metadata.json is missing base_columns"}), 500

        if isinstance(payload, dict) and "rows" in payload:
            rows = payload["rows"]
        else:
            rows = payload

        if isinstance(rows, dict):
            rows = [rows]
        if not isinstance(rows, list) or not rows:
            return jsonify({"error": "Provide a feature object or a list of feature objects"}), 400

        normalized_rows = []
        for r in rows:
            if not isinstance(r, dict):
                return jsonify({"error": "Each row must be a JSON object"}), 400
            normalized = {}
            for k, v in r.items():
                try:
                    normalized[k] = _safe_float(v)
                except Exception:
                    normalized[k] = v
            normalized_rows.append(normalized)

        df = pd.DataFrame(normalized_rows)
        df = _ensure_columns(df, cols)

        clf = get_model()
        pred = clf.predict(df)
        pred_list = [int(p) if isinstance(p, (int, np.integer)) else p for p in pred]

        return jsonify(
            {
                "predictions": pred_list,
                "model_available": os.path.exists(model_path),
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=True)
