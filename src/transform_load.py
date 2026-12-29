import json
from pathlib import Path
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from src.config import settings

AUDIO_COLS = [
    "danceability", "energy", "valence", "tempo",
    "acousticness", "instrumentalness", "liveness",
    "speechiness", "loudness",
]
UNIT_RANGE_COLS = [
    "danceability", "energy", "valence",
    "acousticness", "instrumentalness", "liveness", "speechiness",
]

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    if "track_id" not in df.columns:
        df["track_id"] = [f"trk_{i}" for i in range(len(df))]
    if "track_name" not in df.columns:
        df["track_name"] = df.get("name", "Unknown Track")
    if "artists" in df.columns and "primary_artist" not in df.columns:
        df["primary_artist"] = df["artists"].astype(str).str.split(";").str[0].str.strip()
    elif "primary_artist" not in df.columns:
        df["primary_artist"] = "Unknown Artist"
    if "track_genre" not in df.columns:
        df["track_genre"] = df.get("genre", "unknown")
    if "popularity" not in df.columns:
        df["popularity"] = 50
    if "duration_ms" not in df.columns:
        df["duration_ms"] = 180000
    if "explicit" not in df.columns:
        df["explicit"] = False

    for col in AUDIO_COLS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0).clip(0, 100).astype(int)
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["explicit"] = df["explicit"].astype(bool)

    for col in UNIT_RANGE_COLS:
        df[col] = df[col].clip(0.0, 1.0)

    df = df.dropna(subset=["track_id", "track_name"])
    df = df.drop_duplicates(subset=["track_id"], keep="first")

    for col in AUDIO_COLS:
        median_val = df[col].median()
        df[col] = df[col].fillna(0.0 if np.isnan(median_val) else median_val)
    return df

def validate_data(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Transformed DataFrame is empty.")
    for col in UNIT_RANGE_COLS:
        invalid = df[(df[col] < 0.0) | (df[col] > 1.0)]
        if not invalid.empty:
            raise ValueError(f"Data quality failed: {col} has out-of-range values.")

def save_processed_snapshot(df: pd.DataFrame, out_path: str = "data/processed/processed_tracks.parquet") -> str:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(p, index=False)
        return str(p)
    except Exception:
        csv_fallback = p.with_suffix(".csv")
        df.to_csv(csv_fallback, index=False)
        return str(csv_fallback)

def load_to_postgres(df: pd.DataFrame, manifest: dict | None = None, database_url: str | None = None) -> bool:
    url = database_url or settings.database_url
    try:
        engine = create_engine(url, pool_pre_ping=True)
        with engine.begin() as conn:
            run_id = None
            if manifest:
                res = conn.execute(
                    text("INSERT INTO etl_runs (source_file, file_sha256, row_count, status) VALUES (:source_file, :file_sha256, :row_count, 'RUNNING') RETURNING run_id"),
                    {
                        "source_file": manifest.get("source_file", "unknown"),
                        "file_sha256": manifest.get("sha256", "na"),
                        "row_count": int(len(df)),
                    },
                )
                run_id = res.scalar()

            artists = sorted(df["primary_artist"].dropna().unique().tolist())
            for name in artists:
                conn.execute(
                    text("INSERT INTO artists (artist_name) VALUES (:name) ON CONFLICT (artist_name) DO NOTHING"),
                    {"name": name},
                )

            track_rows = df[[
                "track_id", "track_name", "primary_artist", "track_genre",
                "popularity", "duration_ms", "explicit"
            ]].to_dict(orient="records")
            conn.execute(text("INSERT INTO tracks (track_id, track_name, primary_artist, track_genre, popularity, duration_ms, explicit) VALUES (:track_id, :track_name, :primary_artist, :track_genre, :popularity, :duration_ms, :explicit) ON CONFLICT (track_id) DO UPDATE SET track_name = EXCLUDED.track_name, primary_artist = EXCLUDED.primary_artist, track_genre = EXCLUDED.track_genre, popularity = EXCLUDED.popularity, duration_ms = EXCLUDED.duration_ms, explicit = EXCLUDED.explicit, updated_at = CURRENT_TIMESTAMP"), track_rows)

            feat_rows = df[["track_id"] + AUDIO_COLS].to_dict(orient="records")
            conn.execute(text("INSERT INTO audio_features (track_id, danceability, energy, valence, tempo, acousticness, instrumentalness, liveness, speechiness, loudness) VALUES (:track_id, :danceability, :energy, :valence, :tempo, :acousticness, :instrumentalness, :liveness, :speechiness, :loudness) ON CONFLICT (track_id) DO UPDATE SET danceability = EXCLUDED.danceability, energy = EXCLUDED.energy, valence = EXCLUDED.valence, tempo = EXCLUDED.tempo, acousticness = EXCLUDED.acousticness, instrumentalness = EXCLUDED.instrumentalness, liveness = EXCLUDED.liveness, speechiness = EXCLUDED.speechiness, loudness = EXCLUDED.loudness"), feat_rows)

            if run_id is not None:
                conn.execute(
                    text("UPDATE etl_runs SET status = 'SUCCESS', finished_at = CURRENT_TIMESTAMP WHERE run_id = :run_id"),
                    {"run_id": run_id},
                )
        return True
    except Exception as exc:
        print(f"[WARN] Postgres load skipped/failed ({exc}). Processed snapshot still saved.")
        return False

def run_transform_load(csv_path: str = "data/raw/dataset.csv", manifest: dict | None = None) -> tuple[pd.DataFrame, str, bool]:
    raw_df = pd.read_csv(csv_path)
    df = normalize_columns(raw_df)
    validate_data(df)
    snapshot_path = save_processed_snapshot(df)
    db_loaded = load_to_postgres(df, manifest=manifest)
    return df, snapshot_path, db_loaded

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/raw/dataset.csv")
    args = parser.parse_args()
    df, snap, loaded = run_transform_load(args.csv)
    print(json.dumps({"rows": len(df), "snapshot": snap, "db_loaded": loaded}, indent=2))
