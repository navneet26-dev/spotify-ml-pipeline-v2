import pandas as pd
from fastapi.testclient import TestClient

from api.app import app
from src.transform_load import normalize_columns, validate_data

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_normalize_and_validate_audio_ranges():
    raw = pd.DataFrame(
        [
            {
                "track_id": "t1",
                "track_name": "Test Song",
                "artists": "Artist A; Artist B",
                "track_genre": "pop",
                "popularity": 120,  # out of range -> should clip to 100
                "danceability": 1.5,  # out of range -> should clip to 1.0
                "energy": -0.2,  # out of range -> should clip to 0.0
                "valence": 0.6,
                "acousticness": 0.2,
                "instrumentalness": 0.0,
                "liveness": 0.1,
                "speechiness": 0.05,
                "tempo": 120.0,
                "loudness": -5.5,
                "duration_ms": 180000,
                "explicit": False,
            }
        ]
    )
    cleaned = normalize_columns(raw)
    validate_data(cleaned)

    assert cleaned.loc[0, "primary_artist"] == "Artist A"
    assert cleaned.loc[0, "popularity"] == 100
    assert cleaned.loc[0, "danceability"] == 1.0
    assert cleaned.loc[0, "energy"] == 0.0


def test_deduplication_on_track_id():
    raw = pd.DataFrame(
        [
            {"track_id": "dup_1", "track_name": "First", "popularity": 50},
            {"track_id": "dup_1", "track_name": "Duplicate", "popularity": 80},
        ]
    )
    cleaned = normalize_columns(raw)
    assert len(cleaned) == 1
    assert cleaned.loc[0, "track_name"] == "First"