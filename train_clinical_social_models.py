"""
Clinical + social mental-health model training.

This script keeps the existing project intact and adds:
1) Improved dementia text model (TSV input)
2) Clinical profile model (CSV input: dx-mmse.csv)
3) Social mental-health model (internet dataset via Hugging Face)
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.data_loader import load_training_data, load_validation_data, prepare_data
from preprocessing.text_preprocessor import TextPreprocessor


def _metrics(y_true, y_pred):
    return {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "F1-Score": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
    }


def train_improved_dementia_text_model():
    print("\n[Clinical+Social] Training improved dementia text model...")
    train_df = load_training_data("SMM4H-HeaRD-2025-Task3-Training.tsv")
    val_df = load_validation_data("SMM4H-HeaRD-2025-Task3-Validation.tsv")
    X_train, y_train, X_val, y_val = prepare_data(train_df, val_df)

    preprocessor = TextPreprocessor()
    X_train_p = preprocessor.preprocess_batch(X_train)
    X_val_p = preprocessor.preprocess_batch(X_val)

    # Hybrid sparse representation: word n-grams + char n-grams
    word_vec = TfidfVectorizer(
        max_features=12000,
        ngram_range=(1, 3),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        max_features=12000,
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
    )

    Xw_train = word_vec.fit_transform(X_train_p)
    Xc_train = char_vec.fit_transform(X_train_p)
    X_train_feat = hstack([Xw_train, Xc_train])

    Xw_val = word_vec.transform(X_val_p)
    Xc_val = char_vec.transform(X_val_p)
    X_val_feat = hstack([Xw_val, Xc_val])

    # Better baseline candidates with balancing and margin models
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
    lr_search = GridSearchCV(
        lr,
        param_grid={"C": [0.5, 1.0, 2.0, 4.0]},
        scoring="f1_weighted",
        cv=cv,
        n_jobs=-1,
    )
    lr_search.fit(X_train_feat, y_train)

    svc = LinearSVC(class_weight="balanced", random_state=42, dual="auto")
    svc_search = GridSearchCV(
        svc,
        param_grid={"C": [0.5, 1.0, 2.0, 4.0]},
        scoring="f1_weighted",
        cv=cv,
        n_jobs=-1,
    )
    svc_search.fit(X_train_feat, y_train)
    svc_best = CalibratedClassifierCV(svc_search.best_estimator_, cv=3)
    svc_best.fit(X_train_feat, y_train)

    candidates = {
        "Logistic Regression (Tuned)": lr_search.best_estimator_,
        "LinearSVC (Tuned+Calibrated)": svc_best,
    }

    rows = []
    best_name = None
    best_f1 = -1.0
    best_model = None
    for name, mdl in candidates.items():
        y_pred = mdl.predict(X_val_feat)
        m = _metrics(y_val, y_pred)
        row = {"Model": name, **m}
        rows.append(row)
        if m["F1-Score"] > best_f1:
            best_f1 = m["F1-Score"]
            best_name = name
            best_model = mdl

    os.makedirs("models", exist_ok=True)
    os.makedirs("evaluation", exist_ok=True)
    joblib.dump(best_model, "models/best_model_clinical_social.joblib")
    joblib.dump(word_vec, "models/tfidf_word_vectorizer_clinical_social.joblib")
    joblib.dump(char_vec, "models/tfidf_char_vectorizer_clinical_social.joblib")
    joblib.dump(preprocessor, "models/preprocessor_clinical_social.joblib")

    dementia_cmp = pd.DataFrame(rows)
    dementia_cmp.to_csv("evaluation/model_comparison_clinical_social.csv", index=False)
    print(f"Saved improved dementia model: {best_name} (F1={best_f1:.4f})")


def train_clinical_profile_model():
    print("\n[Clinical+Social] Training clinical profile model from dx-mmse.csv...")
    df = pd.read_csv("dx-mmse.csv")
    # Normalize non-finite values early because this file contains Inf/-Inf entries
    df = df.replace([np.inf, -np.inf, "Inf", "-Inf", "inf", "-inf"], np.nan)
    df = df[df["dx"].isin(["Control", "ProbableAD"])].copy()
    df["label"] = (df["dx"] == "ProbableAD").astype(int)

    numeric_cols = [
        "age", "mmse", "dur.mean", "dur.sd", "dur.median", "number.utt",
        "dur.max", "dur.min", "distance", "weights"
    ]
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = np.nan
        else:
            # Coerce mixed/string numeric columns and clear non-finite values
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    if "gender" not in df.columns:
        df["gender"] = np.nan

    feature_cols = numeric_cols + ["gender"]
    X = df[feature_cols]
    y = df["label"].astype(int).values

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), ["gender"]),
        ]
    )

    model = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
    ])
    model.fit(X, y)
    y_pred = model.predict(X)
    metrics = _metrics(y, y_pred)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/clinical_profile_model.joblib")
    pd.DataFrame([{"Model": "Clinical Profile (CSV)", **metrics}]).to_csv(
        "evaluation/clinical_profile_metrics.csv", index=False
    )
    print(f"Saved clinical profile model (train-set F1={metrics['F1-Score']:.4f})")


def train_social_mental_model():
    print("\n[Clinical+Social] Training social mental-health model...")
    try:
        from datasets import load_dataset
    except Exception as e:
        print(f"Skipping social mental model (datasets package unavailable): {e}")
        return

    try:
        ds_train = load_dataset("tweet_eval", "emotion", split="train")
        ds_val = load_dataset("tweet_eval", "emotion", split="validation")
    except Exception as e:
        print(f"Skipping social mental model (internet dataset not reachable): {e}")
        return

    # tweet_eval emotion labels: 0 anger, 1 joy, 2 optimism, 3 sadness
    # Distress-oriented proxy: anger/sadness => 1, joy/optimism => 0
    def map_distress(label):
        return 1 if int(label) in (0, 3) else 0

    X_train = [str(x) for x in ds_train["text"]]
    y_train = [map_distress(x) for x in ds_train["label"]]
    X_val = [str(x) for x in ds_val["text"]]
    y_val = [map_distress(x) for x in ds_val["label"]]

    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_train_t = vec.fit_transform(X_train)
    X_val_t = vec.transform(X_val)

    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    clf.fit(X_train_t, y_train)
    y_pred = clf.predict(X_val_t)
    metrics = _metrics(y_val, y_pred)

    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, "models/mental_health_model.joblib")
    joblib.dump(vec, "models/mental_health_vectorizer.joblib")
    pd.DataFrame([{"Model": "Social Mental Health (tweet_eval emotion)", **metrics}]).to_csv(
        "evaluation/mental_health_metrics.csv", index=False
    )
    print(f"Saved social mental-health model (val F1={metrics['F1-Score']:.4f})")


def main():
    print("=" * 70)
    print("Clinical + Social Mental Health Model Training")
    print("=" * 70)
    os.makedirs("evaluation", exist_ok=True)
    train_improved_dementia_text_model()
    train_clinical_profile_model()
    train_social_mental_model()
    print("\nDone. New assets are available under models/ and evaluation/.")


if __name__ == "__main__":
    main()
