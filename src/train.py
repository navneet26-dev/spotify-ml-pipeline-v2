import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NUMERIC_FEATURES = [
    "danceability", "energy", "valence", "tempo",
    "acousticness", "instrumentalness", "liveness",
    "speechiness", "loudness", "duration_ms",
]

def train_models(df: pd.DataFrame, artifacts_dir: str = "artifacts") -> dict:
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["is_high_popularity"] = (df["popularity"] >= 65).astype(int)
    df["text_meta"] = df["track_genre"].fillna("") + " " + df["primary_artist"].fillna("")

    groups = df["primary_artist"].fillna("unknown")
    if groups.nunique() >= 5 and len(df) >= 20:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(splitter.split(df, df["is_high_popularity"], groups=groups))
    else:
        split = int(len(df) * 0.8)
        train_idx, test_idx = np.arange(split), np.arange(split, len(df))

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("txt", TfidfVectorizer(max_features=200), "text_meta"),
        ],
        sparse_threshold=0,
    )
    clf = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", HistGradientBoostingClassifier(random_state=42)),
        ]
    )

    metrics = {}
    if train_df["is_high_popularity"].nunique() > 1 and test_df["is_high_popularity"].nunique() > 1:
        clf.fit(train_df[NUMERIC_FEATURES + ["text_meta"]], train_df["is_high_popularity"])
        preds = clf.predict(test_df[NUMERIC_FEATURES + ["text_meta"]])
        probs = clf.predict_proba(test_df[NUMERIC_FEATURES + ["text_meta"]])[:, 1]
        metrics = {
            "accuracy": float(accuracy_score(test_df["is_high_popularity"], preds)),
            "f1": float(f1_score(test_df["is_high_popularity"], preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(test_df["is_high_popularity"], probs)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "positive_rate_test": float(test_df["is_high_popularity"].mean()),
        }
        joblib.dump(clf, out_dir / "popularity_classifier.joblib")
    else:
        metrics = {
            "note": "Skipped classifier fit due to single-class split in small sample.",
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
        }

    scaler = StandardScaler()
    scaled_audio = scaler.fit_transform(df[NUMERIC_FEATURES[:-1]])
    norms = np.linalg.norm(scaled_audio, axis=1, keepdims=True) + 1e-12
    normalized_audio = scaled_audio / norms

    joblib.dump(scaler, out_dir / "audio_scaler.joblib")
    np.save(out_dir / "similarity_embeddings.npy", normalized_audio)
    catalog = df[["track_id", "track_name", "primary_artist", "track_genre", "popularity"]].reset_index(drop=True)
    catalog.to_json(out_dir / "catalog.json", orient="records")

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/processed_tracks.parquet")
    args = parser.parse_args()
    p = Path(args.input)
    if not p.exists() and p.with_suffix(".csv").exists():
        p = p.with_suffix(".csv")
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    print(json.dumps(train_models(df), indent=2))