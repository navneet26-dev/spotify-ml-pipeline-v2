import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

app = FastAPI(title="Spotify ML Pipeline API", version="1.0.0")
@app.get("/")
def root():
    return {
        "message": "Spotify ML Pipeline API is running",
        "docs": "/docs",
        "health": "/health",
        "endpoints": ["/similar?track_id=...&top_k=5", "/predict-popularity"],
    }

ARTIFACTS_DIR = Path("artifacts")

class TrackPredictionRequest(BaseModel):
    danceability: float
    energy: float
    valence: float
    tempo: float
    acousticness: float
    instrumentalness: float
    liveness: float
    speechiness: float
    loudness: float
    duration_ms: int = 200000
    track_genre: str = "pop"
    primary_artist: str = "Unknown"

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/similar")
def similar_tracks(track_id: str = Query(...), top_k: int = Query(5, ge=1, le=20)):
    catalog_path = ARTIFACTS_DIR / "catalog.json"
    emb_path = ARTIFACTS_DIR / "similarity_embeddings.npy"
    if not catalog_path.exists() or not emb_path.exists():
        raise HTTPException(status_code=404, detail="Artifacts not found. Run pipeline first.")

    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    embeddings = np.load(emb_path)
    idx_map = {row["track_id"]: i for i, row in enumerate(catalog)}
    if track_id not in idx_map:
        raise HTTPException(status_code=404, detail=f"track_id '{track_id}' not found.")

    idx = idx_map[track_id]
    scores = embeddings @ embeddings[idx]
    results = []
    for i in np.argsort(-scores):
        if int(i) == idx:
            continue
        item = dict(catalog[int(i)])
        item["similarity"] = float(scores[int(i)])
        results.append(item)
        if len(results) >= top_k:
            break
    return {"query_track_id": track_id, "recommendations": results}

@app.post("/predict-popularity")
def predict_popularity(req: TrackPredictionRequest):
    model_path = ARTIFACTS_DIR / "popularity_classifier.joblib"
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="Classifier artifact not found.")

    model = joblib.load(model_path)
    row = pd.DataFrame([{
        "danceability": req.danceability,
        "energy": req.energy,
        "valence": req.valence,
        "tempo": req.tempo,
        "acousticness": req.acousticness,
        "instrumentalness": req.instrumentalness,
        "liveness": req.liveness,
        "speechiness": req.speechiness,
        "loudness": req.loudness,
        "duration_ms": req.duration_ms,
        "text_meta": f"{req.track_genre} {req.primary_artist}",
    }])
    prob = float(model.predict_proba(row)[0, 1])
    return {"high_popularity_probability": prob, "is_high_popularity": prob >= 0.5}
