"""
app.py
------
Smart Crop Recommendation System - Flask Backend

Endpoints:
    GET  /                  -> Home page with input form
    POST /predict            -> Predict crop (form submit, renders result page)
    POST /api/predict        -> JSON API for prediction (top-3 + confidence)
    GET  /history            -> View prediction history
    GET  /admin               -> Admin dashboard (stats + table + chart data)
    GET  /crop-info/<crop>    -> Crop information page
    GET  /api/crops           -> List all supported crops
"""

import os
import pickle
import sqlite3
from datetime import datetime

import numpy as np
from flask import Flask, jsonify, render_template, request, g

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
DB_PATH = os.path.join(BASE_DIR, "database.db")

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# ---------------------------------------------------------------------------
# Load ML artifacts once at startup
# ---------------------------------------------------------------------------
with open(os.path.join(MODEL_DIR, "crop_model.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)
with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
    label_encoder = pickle.load(f)

# ---------------------------------------------------------------------------
# Static crop info & fertilizer recommendation data (bonus feature)
# ---------------------------------------------------------------------------
CROP_INFO = {
    "rice": {"season": "Kharif (Jun-Nov)", "water": "High (flooded fields)", "yield": "3.5-6 t/ha",
              "fertilizer": "Urea + DAP + MOP (split N application)"},
    "maize": {"season": "Kharif/Rabi", "water": "Moderate", "yield": "2.5-5 t/ha",
              "fertilizer": "NPK 120:60:40 kg/ha"},
    "chickpea": {"season": "Rabi (Oct-Mar)", "water": "Low", "yield": "1-2 t/ha",
                 "fertilizer": "Low N, Rhizobium inoculation, P-rich fertilizer"},
    "kidneybeans": {"season": "Rabi/Kharif", "water": "Moderate", "yield": "1.5-2.5 t/ha",
                    "fertilizer": "Balanced NPK, low N"},
    "pigeonpeas": {"season": "Kharif (Jun-Dec)", "water": "Low-Moderate", "yield": "0.8-1.5 t/ha",
                   "fertilizer": "Low N, P-rich"},
    "mothbeans": {"season": "Kharif", "water": "Low (drought tolerant)", "yield": "0.4-0.8 t/ha",
                  "fertilizer": "Minimal N, P-rich"},
    "mungbean": {"season": "Kharif/Summer", "water": "Low-Moderate", "yield": "0.6-1 t/ha",
                 "fertilizer": "Low N, P & K balanced"},
    "blackgram": {"season": "Kharif/Rabi", "water": "Low-Moderate", "yield": "0.6-1 t/ha",
                  "fertilizer": "Low N, P-rich"},
    "lentil": {"season": "Rabi (Oct-Mar)", "water": "Low", "yield": "0.8-1.2 t/ha",
               "fertilizer": "Low N, balanced P & K"},
    "pomegranate": {"season": "Year-round (perennial)", "water": "Moderate", "yield": "10-15 t/ha",
                    "fertilizer": "Organic manure + NPK split doses"},
    "banana": {"season": "Year-round (perennial)", "water": "High", "yield": "30-40 t/ha",
               "fertilizer": "High N & K, moderate P"},
    "mango": {"season": "Year-round (perennial)", "water": "Moderate", "yield": "8-12 t/ha",
              "fertilizer": "FYM + balanced NPK"},
    "grapes": {"season": "Year-round (perennial)", "water": "Moderate", "yield": "15-20 t/ha",
               "fertilizer": "High P & K, moderate N"},
    "watermelon": {"season": "Summer", "water": "Moderate-High", "yield": "15-25 t/ha",
                   "fertilizer": "High N early, K during fruiting"},
    "muskmelon": {"season": "Summer", "water": "Moderate", "yield": "10-15 t/ha",
                  "fertilizer": "Balanced NPK"},
    "apple": {"season": "Temperate, perennial", "water": "Moderate", "yield": "10-20 t/ha",
              "fertilizer": "FYM + balanced NPK"},
    "orange": {"season": "Year-round (perennial)", "water": "Moderate", "yield": "10-15 t/ha",
               "fertilizer": "Balanced NPK + micronutrients"},
    "papaya": {"season": "Year-round (perennial)", "water": "Moderate-High", "yield": "30-50 t/ha",
               "fertilizer": "High N & K"},
    "coconut": {"season": "Year-round (perennial)", "water": "High", "yield": "8-10 t/ha (copra)",
                "fertilizer": "Organic manure + K-rich fertilizer"},
    "cotton": {"season": "Kharif (Apr-Oct)", "water": "Moderate", "yield": "1.5-2.5 t/ha",
               "fertilizer": "High N, balanced P & K"},
    "jute": {"season": "Kharif (Mar-Jul)", "water": "High", "yield": "2-3 t/ha (fiber)",
             "fertilizer": "Moderate N, P & K"},
    "coffee": {"season": "Year-round (perennial)", "water": "Moderate-High", "yield": "0.8-1.5 t/ha",
               "fertilizer": "Organic manure + balanced NPK"},
}

# ---------------------------------------------------------------------------
# Database helpers (SQLite)
# ---------------------------------------------------------------------------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            n REAL, p REAL, k REAL,
            temperature REAL, humidity REAL, ph REAL, rainfall REAL,
            predicted_crop TEXT,
            confidence REAL,
            top3 TEXT,
            created_at TEXT
        )
        """
    )
    conn.commit()
    conn.close()


init_db()


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------
def validate_inputs(data):
    """Validate and coerce incoming soil/climate parameters. Returns (values, error)."""
    bounds = {
        "N": (0, 200), "P": (0, 200), "K": (0, 250),
        "temperature": (-10, 55), "humidity": (0, 100),
        "ph": (0, 14), "rainfall": (0, 500),
    }
    values = []
    for key in FEATURES:
        raw = data.get(key)
        if raw is None or str(raw).strip() == "":
            return None, f"Missing value for '{key}'"
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None, f"Invalid numeric value for '{key}'"
        lo, hi = bounds[key]
        if not (lo <= val <= hi):
            return None, f"'{key}' must be between {lo} and {hi}"
        values.append(val)
    return values, None


def predict_crop(values):
    """Run model inference. Returns (best_crop, confidence, top3_list)."""
    X = np.array(values).reshape(1, -1)
    X_scaled = scaler.transform(X)
    probs = model.predict_proba(X_scaled)[0]
    classes = label_encoder.inverse_transform(np.arange(len(probs)))

    ranked = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
    top3 = [{"crop": c, "confidence": round(float(p) * 100, 2)} for c, p in ranked[:3]]
    best_crop, best_conf = top3[0]["crop"], top3[0]["confidence"]
    return best_crop, best_conf, top3


def save_prediction(values, best_crop, confidence, top3):
    db = get_db()
    db.execute(
        """INSERT INTO predictions
           (n, p, k, temperature, humidity, ph, rainfall, predicted_crop, confidence, top3, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (*values, best_crop, confidence, ",".join(t["crop"] for t in top3),
         datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    db.commit()


# ---------------------------------------------------------------------------
# Routes - Pages
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_page():
    values, error = validate_inputs(request.form)
    if error:
        return render_template("index.html", error=error)

    best_crop, confidence, top3 = predict_crop(values)
    save_prediction(values, best_crop, confidence, top3)

    info = CROP_INFO.get(best_crop, {})
    return render_template(
        "result.html",
        crop=best_crop, confidence=confidence, top3=top3, info=info,
        inputs=dict(zip(FEATURES, values)),
    )


@app.route("/history")
def history():
    db = get_db()
    rows = db.execute(
        "SELECT * FROM predictions ORDER BY id DESC LIMIT 100"
    ).fetchall()
    return render_template("history.html", rows=rows)


@app.route("/admin")
def admin_dashboard():
    db = get_db()
    rows = db.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    total = len(rows)
    crop_counts = {}
    for r in rows:
        crop_counts[r["predicted_crop"]] = crop_counts.get(r["predicted_crop"], 0) + 1
    avg_conf = round(sum(r["confidence"] for r in rows) / total, 2) if total else 0
    return render_template(
        "admin.html", rows=rows[:50], total=total,
        crop_counts=crop_counts, avg_conf=avg_conf,
    )


@app.route("/crop-info/<crop_name>")
def crop_info_page(crop_name):
    crop_name = crop_name.lower()
    info = CROP_INFO.get(crop_name)
    if not info:
        return render_template("crop_info.html", crop=crop_name, info=None), 404
    return render_template("crop_info.html", crop=crop_name, info=info)


# ---------------------------------------------------------------------------
# Routes - JSON API
# ---------------------------------------------------------------------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or request.form
    values, error = validate_inputs(data)
    if error:
        return jsonify({"success": False, "error": error}), 400

    best_crop, confidence, top3 = predict_crop(values)
    save_prediction(values, best_crop, confidence, top3)

    return jsonify({
        "success": True,
        "recommended_crop": best_crop,
        "confidence": confidence,
        "top_3": top3,
        "crop_info": CROP_INFO.get(best_crop, {}),
    })


@app.route("/api/crops")
def api_crops():
    return jsonify({"crops": sorted(CROP_INFO.keys()), "count": len(CROP_INFO)})


@app.route("/api/history")
def api_history():
    db = get_db()
    rows = db.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 100").fetchall()
    return jsonify([dict(r) for r in rows])


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404


@app.errorhandler(500)
def server_error(e):
    return render_template("500.html"), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
