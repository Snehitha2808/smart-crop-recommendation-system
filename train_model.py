"""
train_model.py
---------------
Smart Crop Recommendation System - Model Training Pipeline

Steps:
 1. Load dataset
 2. Clean / preprocess data
 3. Exploratory Data Analysis (EDA) + correlation heatmap (saved as PNG)
 4. Encode labels, scale features
 5. Train 4 models: Random Forest, Decision Tree, KNN, SVM
 6. Compare accuracy / F1 on test set
 7. Select best model and persist it (model + scaler + label encoder) via pickle

Run:
    python train_model.py
"""

import os
import pickle
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

warnings.filterwarnings("ignore")

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "Crop_recommendation.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"


def load_and_clean_data(path):
    """Load CSV, drop duplicates/nulls, validate ranges."""
    df = pd.read_csv(path)
    print(f"Raw shape: {df.shape}")

    df = df.drop_duplicates()
    df = df.dropna()

    # Basic sanity-range validation (domain knowledge guardrails)
    df = df[df["ph"].between(0, 14)]
    df = df[df["humidity"].between(0, 100)]
    df = df[df["temperature"].between(-10, 60)]
    df = df[(df[["N", "P", "K", "rainfall"]] >= 0).all(axis=1)]

    print(f"Cleaned shape: {df.shape}")
    return df.reset_index(drop=True)


def run_eda(df):
    """Generate EDA plots: distribution + correlation heatmap."""
    plots_dir = os.path.join(os.path.dirname(__file__), "static", "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Correlation heatmap
    plt.figure(figsize=(8, 6))
    corr = df[FEATURES].corr()
    sns.heatmap(corr, annot=True, cmap="YlGnBu", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "correlation_heatmap.png"), dpi=120)
    plt.close()

    # Feature distributions
    fig, axes = plt.subplots(4, 2, figsize=(12, 14))
    axes = axes.flatten()
    for i, col in enumerate(FEATURES):
        sns.histplot(df[col], kde=True, ax=axes[i], color="seagreen")
        axes[i].set_title(f"Distribution: {col}")
    fig.delaxes(axes[-1])
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "feature_distributions.png"), dpi=120)
    plt.close()

    print("EDA plots saved to static/plots/")


def train_models(X_train, X_test, y_train, y_test):
    """Train multiple models and return comparison results."""
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=12),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)

        results[name] = {
            "accuracy": round(acc, 4),
            "f1_score": round(f1, 4),
            "cv_mean": round(cv_scores.mean(), 4),
            "cv_std": round(cv_scores.std(), 4),
        }
        trained_models[name] = model

        print(f"\n--- {name} ---")
        print(f"Accuracy: {acc:.4f} | F1: {f1:.4f} | CV mean: {cv_scores.mean():.4f}")

    return results, trained_models


def main():
    # 1. Load & clean
    df = load_and_clean_data(DATA_PATH)

    # 2. EDA
    run_eda(df)

    # 3. Encode + split
    X = df[FEATURES].values
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Train & compare
    results, trained_models = train_models(X_train_scaled, X_test_scaled, y_train, y_test)

    # 5. Pick best model by accuracy
    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best_model = trained_models[best_name]
    print(f"\n=== Best Model: {best_name} ({results[best_name]['accuracy']*100:.2f}% accuracy) ===")

    print("\nClassification report for best model:")
    print(classification_report(y_test, best_model.predict(X_test_scaled), target_names=le.classes_))

    # 6. Persist artifacts
    with open(os.path.join(MODEL_DIR, "crop_model.pkl"), "wb") as f:
        pickle.dump(best_model, f)
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
    with open(os.path.join(MODEL_DIR, "model_comparison.pkl"), "wb") as f:
        pickle.dump({"results": results, "best_model": best_name}, f)

    print(f"\nModel artifacts saved to: {MODEL_DIR}")
    print("\nModel comparison summary:")
    for name, res in results.items():
        print(f"  {name:<15}: acc={res['accuracy']:.4f}  f1={res['f1_score']:.4f}")


if __name__ == "__main__":
    main()
