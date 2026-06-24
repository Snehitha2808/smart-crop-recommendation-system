"""
generate_dataset.py
--------------------
Generates a synthetic but agronomically realistic Crop Recommendation dataset.
Each crop's N, P, K, temperature, humidity, pH and rainfall values are sampled
from normal distributions centered on typical real-world agronomic ranges
(based on published agricultural research and the well-known Crop
Recommendation dataset structure: N, P, K, temperature, humidity, ph, rainfall -> label).

Run:
    python generate_dataset.py
Produces:
    Crop_recommendation.csv  (2200 rows, 22 crops x 100 samples)
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# crop: (N_mean,N_std, P_mean,P_std, K_mean,K_std, temp_mean,temp_std,
#        humidity_mean,humidity_std, ph_mean,ph_std, rainfall_mean,rainfall_std)
CROP_PARAMS = {
    "rice":        (80, 15, 47, 10, 40, 10, 23.7, 2.0, 82, 4, 6.4, 0.4, 236, 30),
    "maize":       (78, 15, 48, 10, 20, 8, 22.5, 4.0, 65, 8, 6.3, 0.5, 84, 25),
    "chickpea":    (40, 10, 67, 10, 79, 10, 18.9, 2.5, 16, 4, 7.3, 0.4, 80, 20),
    "kidneybeans": (21, 5, 67, 8, 20, 5, 20.1, 2.5, 21, 4, 5.7, 0.4, 105, 20),
    "pigeonpeas":  (21, 5, 67, 8, 20, 5, 27.7, 3.0, 48, 8, 5.8, 0.5, 149, 30),
    "mothbeans":   (21, 5, 48, 8, 20, 5, 28.2, 3.0, 53, 8, 6.8, 0.4, 51, 15),
    "mungbean":    (21, 5, 47, 8, 20, 5, 28.5, 3.0, 85, 5, 6.7, 0.4, 49, 12),
    "blackgram":   (40, 8, 67, 8, 19, 5, 29.7, 2.5, 65, 8, 7.1, 0.4, 68, 18),
    "lentil":      (19, 5, 68, 8, 19, 5, 24.5, 3.0, 65, 8, 6.9, 0.4, 46, 12),
    "pomegranate": (19, 5, 18, 5, 40, 8, 21.8, 3.0, 90, 4, 6.4, 0.4, 107, 20),
    "banana":      (100, 12, 82, 8, 50, 8, 27.4, 2.0, 80, 4, 5.9, 0.4, 105, 20),
    "mango":       (20, 5, 27, 5, 30, 5, 31.2, 2.5, 50, 8, 5.8, 0.4, 95, 25),
    "grapes":      (23, 5, 132, 10, 200, 15, 23.9, 2.5, 81, 4, 6.0, 0.4, 69, 15),
    "watermelon":  (99, 10, 17, 5, 50, 8, 25.6, 2.5, 85, 4, 6.5, 0.4, 51, 12),
    "muskmelon":   (100, 10, 18, 5, 50, 8, 28.7, 2.0, 92, 3, 6.4, 0.4, 24, 8),
    "apple":       (21, 5, 134, 10, 200, 15, 22.6, 3.0, 92, 3, 5.9, 0.4, 113, 20),
    "orange":      (19, 5, 16, 5, 10, 3, 22.8, 3.0, 92, 3, 7.0, 0.4, 110, 20),
    "papaya":      (50, 10, 59, 8, 50, 8, 33.7, 2.5, 92, 3, 6.7, 0.4, 142, 25),
    "coconut":     (22, 5, 17, 5, 31, 5, 27.4, 2.0, 95, 2, 5.9, 0.4, 175, 25),
    "cotton":      (118, 12, 46, 8, 20, 5, 23.9, 3.0, 80, 6, 6.9, 0.4, 80, 20),
    "jute":        (78, 10, 47, 8, 40, 8, 24.9, 2.0, 79, 4, 6.7, 0.4, 174, 25),
    "coffee":      (101, 10, 28, 5, 30, 5, 25.5, 2.5, 58, 8, 6.8, 0.4, 158, 25),
}

SAMPLES_PER_CROP = 100
rows = []

for crop, params in CROP_PARAMS.items():
    (n_m, n_s, p_m, p_s, k_m, k_s, t_m, t_s, h_m, h_s, ph_m, ph_s, r_m, r_s) = params
    N = np.random.normal(n_m, n_s, SAMPLES_PER_CROP).clip(0, 150)
    P = np.random.normal(p_m, p_s, SAMPLES_PER_CROP).clip(0, 150)
    K = np.random.normal(k_m, k_s, SAMPLES_PER_CROP).clip(0, 210)
    temperature = np.random.normal(t_m, t_s, SAMPLES_PER_CROP).clip(8, 45)
    humidity = np.random.normal(h_m, h_s, SAMPLES_PER_CROP).clip(10, 100)
    ph = np.random.normal(ph_m, ph_s, SAMPLES_PER_CROP).clip(3.5, 9.5)
    rainfall = np.random.normal(r_m, r_s, SAMPLES_PER_CROP).clip(20, 300)

    for i in range(SAMPLES_PER_CROP):
        rows.append([
            round(N[i], 2), round(P[i], 2), round(K[i], 2),
            round(temperature[i], 2), round(humidity[i], 2),
            round(ph[i], 2), round(rainfall[i], 2), crop
        ])

df = pd.DataFrame(rows, columns=[
    "N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"
])

df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
df.to_csv("Crop_recommendation.csv", index=False)
print(f"Dataset generated: {df.shape[0]} rows, {df.shape[1]} columns")
print(df['label'].value_counts())
