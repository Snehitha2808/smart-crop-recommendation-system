# 🌱 Smart Crop Recommendation System Using Machine Learning

A full-stack web application that recommends the most suitable crop for cultivation
based on soil nutrients (N, P, K), pH, and climate conditions (temperature, humidity,
rainfall), powered by a trained Scikit-learn classifier.

---

## 1. Tech Stack

| Layer       | Technology |
|-------------|------------|
| Frontend    | HTML5, CSS3, Bootstrap 5, vanilla JavaScript |
| Backend     | Python 3.11, Flask |
| ML          | Scikit-learn (RandomForest, DecisionTree, KNN, SVM) |
| Database    | SQLite (prediction history) |
| Deployment  | Render / Heroku (Gunicorn WSGI) |
| Charts      | Chart.js (admin analytics) |

---

## 2. Project Structure

```
crop_recommendation/
├── app.py                      # Flask backend (routes, API, DB)
├── train_model.py              # ML training pipeline (EDA + 4 models + selection)
├── requirements.txt
├── Procfile                    # Heroku/Render start command
├── runtime.txt                 # Python version pin
├── database.db                 # SQLite (auto-created on first run)
├── data/
│   ├── generate_dataset.py     # Synthetic dataset generator
│   └── Crop_recommendation.csv # 2200 rows x 22 crops
├── model/
│   ├── crop_model.pkl          # Best trained model (pickled)
│   ├── scaler.pkl              # StandardScaler
│   ├── label_encoder.pkl       # LabelEncoder
│   └── model_comparison.pkl    # Accuracy/F1 of all 4 models
├── static/
│   ├── css/style.css
│   ├── js/script.js            # validation + weather autofill
│   ├── js/i18n.js              # English/Telugu toggle
│   └── plots/                  # EDA charts (heatmap, distributions)
└── templates/
    ├── base.html, index.html, result.html, history.html,
    │   admin.html, crop_info.html, 404.html, 500.html
```

---

## 3. Dataset

`data/Crop_recommendation.csv` — 2,200 rows, 22 crop classes (100 samples each):
`N, P, K, temperature, humidity, ph, rainfall → label`.

Since the project must run offline, the dataset is **synthetically generated**
(`data/generate_dataset.py`) by sampling each crop's 7 features from normal
distributions centered on real agronomic ranges (the same schema as the popular
Kaggle "Crop Recommendation Dataset"). To swap in the real Kaggle dataset, simply
replace `data/Crop_recommendation.csv` with the same column names and re-run
`train_model.py`.

Regenerate dataset:
```bash
cd data && python generate_dataset.py
```

---

## 4. Machine Learning Pipeline (`train_model.py`)

1. **Load & clean** — drop duplicates/nulls, validate domain ranges (pH 0–14, humidity 0–100%, etc.)
2. **EDA** — correlation heatmap + feature distribution histograms saved to `static/plots/`
3. **Preprocessing** — `LabelEncoder` for target, `StandardScaler` for features, 80/20 stratified split
4. **Model training & comparison** (5-fold CV + held-out test set):

   | Model | Accuracy | F1-score |
   |-------|----------|----------|
   | **Random Forest** | **97.3%** | **0.973** |
   | SVM | 95.5% | 0.955 |
   | KNN | 93.4% | 0.934 |
   | Decision Tree | 90.9% | 0.910 |

5. **Best model selection** — Random Forest auto-selected by highest test accuracy
6. **Persistence** — model, scaler, and label encoder saved via `pickle` to `model/`

Re-train:
```bash
python train_model.py
```

---

## 5. Backend (`app.py`) — Routes & API

| Method | Route | Description |
|--------|-------|--------------|
| GET | `/` | Input form (home page) |
| POST | `/predict` | Form submission → renders result page |
| POST | `/api/predict` | JSON API → `{recommended_crop, confidence, top_3, crop_info}` |
| GET | `/history` | Last 100 predictions (HTML) |
| GET | `/api/history` | Last 100 predictions (JSON) |
| GET | `/admin` | Admin dashboard: stats, Chart.js bar chart, recent table |
| GET | `/crop-info/<crop_name>` | Season / water / yield / fertilizer info |
| GET | `/api/crops` | List of all 22 supported crops |

**Server-side validation** — every input is checked for presence, numeric type, and
domain range (e.g. N: 0–200, ph: 0–14, humidity: 0–100) before inference; invalid
input returns HTTP 400 with a descriptive error instead of crashing the model.

### SQLite schema
```sql
CREATE TABLE predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    n REAL, p REAL, k REAL,
    temperature REAL, humidity REAL, ph REAL, rainfall REAL,
    predicted_crop TEXT,
    confidence REAL,
    top3 TEXT,
    created_at TEXT
);
```

---

## 6. Frontend

- **`index.html`** — Bootstrap form for N, P, K, temperature, humidity, pH, rainfall + "Autofill Weather" button (bonus, uses OpenWeatherMap + browser geolocation)
- **`result.html`** — predicted crop, animated confidence progress bar, top-3 cards, fertilizer/crop info, link to crop detail page
- **`history.html`** — sortable table of last 100 predictions
- **`admin.html`** — KPI cards (total predictions, avg confidence, distinct crops) + Chart.js bar chart of crop distribution
- **`crop_info.html`** — season, water requirement, expected yield, fertilizer tips per crop
- **Responsive** — Bootstrap grid + custom media queries; tested at 375px (mobile), 768px (tablet), 1440px (desktop)
- **Multi-language** — `static/js/i18n.js` toggles English ⇄ Telugu via `data-i18n` attributes (no page reload, persisted in `localStorage`)

---

## 7. Local Setup

```bash
git clone <repo-url>
cd crop_recommendation
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# (Optional) regenerate dataset and retrain model
python data/generate_dataset.py
python train_model.py

# Run the app
python app.py
# Visit http://localhost:5000
```

---

## 8. Deployment

### Render
1. Push this repo to GitHub.
2. On Render: **New → Web Service** → connect repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app`
5. Add environment variable `PORT` (Render sets this automatically).

### Heroku
```bash
heroku create smart-crop-app
git push heroku main
heroku ps:scale web=1
heroku open
```
`Procfile` (`web: gunicorn app:app`) and `runtime.txt` are already included.

> Note: SQLite on Render/Heroku is **ephemeral** (resets on redeploy/restart) since
> the filesystem is not persistent. For production-grade history storage, swap
> the SQLite connection in `app.py` for a managed Postgres instance
> (e.g. Render Postgres / Heroku Postgres) using `psycopg2` or `SQLAlchemy`.

---

## 9. Testing Procedures

Manual/automated checks performed (see "Smoke test" below for a reproducible script):

1. **Unit-level**: `validate_inputs()` rejects missing fields, non-numeric values, and out-of-range values (HTTP 400 with message).
2. **Integration**: `/predict` (form) and `/api/predict` (JSON) both return a valid crop + confidence + top-3 for known-good inputs.
3. **Persistence**: each prediction is verified to be written to `predictions` table and visible on `/history` and `/admin`.
4. **Page rendering**: `/`, `/history`, `/admin`, `/crop-info/<crop>` all return HTTP 200; unknown crop returns 404.
5. **Model accuracy**: held-out test set accuracy ≥ 90% for the selected model (Random Forest, 97.3%).

Example smoke test (Flask test client):
```python
import app as a
client = a.app.test_client()
r = client.post("/api/predict", json={
    "N": 90, "P": 42, "K": 43, "temperature": 20.8,
    "humidity": 82, "ph": 6.5, "rainfall": 202
})
assert r.status_code == 200
assert r.get_json()["recommended_crop"] == "rice"
```

---

## 10. Sample Output

**Sample input:** N=90, P=42, K=43, Temp=20.8°C, Humidity=82%, pH=6.5, Rainfall=202mm

**Sample output:**
```json
{
  "success": true,
  "recommended_crop": "rice",
  "confidence": 78.0,
  "top_3": [
    {"crop": "rice", "confidence": 78.0},
    {"crop": "jute", "confidence": 19.0},
    {"crop": "banana", "confidence": 1.0}
  ],
  "crop_info": {
    "season": "Kharif (Jun-Nov)",
    "water": "High (flooded fields)",
    "yield": "3.5-6 t/ha",
    "fertilizer": "Urea + DAP + MOP (split N application)"
  }
}
```

EDA artifacts generated by `train_model.py` are saved under `static/plots/`:
- `correlation_heatmap.png` — feature correlation matrix
- `feature_distributions.png` — histogram + KDE for all 7 features

*(Run the app locally and visit each page to capture your own UI screenshots —
the home form, the result page with confidence bar, the admin dashboard with the
Chart.js bar chart, and the Telugu-language toggle.)*

---

## 11. Bonus Features Implemented

- ✅ Fertilizer recommendation (per-crop, shown on result + crop-info pages)
- ✅ Weather API integration (OpenWeatherMap autofill via geolocation — add your API key in `static/js/script.js`)
- ✅ Multi-language support (English / Telugu toggle, `static/js/i18n.js`)
- ✅ Crop information page (season, water requirement, expected yield)
- ✅ Charts & analytics dashboard (Chart.js bar chart on `/admin`)

---

## 12. Non-Functional Notes

- **Modularity**: ML pipeline, Flask routes, and frontend assets are fully separated.
- **Error handling**: custom 404/500 pages; all API errors return structured JSON.
- **Input validation**: range + type checks before every prediction (client-side and server-side).
- **Scalability**: stateless Flask app (model loaded once at startup); swap SQLite → Postgres and add a load balancer / Gunicorn workers for production scale.
- **Security note**: this demo has no authentication on `/admin` — add Flask-Login or a reverse-proxy auth layer before any real deployment.
