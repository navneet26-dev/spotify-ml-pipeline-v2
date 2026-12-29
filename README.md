# Spotify ML & ETL Pipeline (v2)
**Live Demo:** https://spotify-ml-pipeline-v2-62b6uehhqtefxstjdmurbx.streamlit.app/
End-to-end Spotify data ingestion, normalized PostgreSQL warehouse loading, artist-grouped ML training, FastAPI inference, and a Streamlit dashboard with automatic local-artifact fallback.

## Project Structure
```text
spotify_ml_pipeline-v2/
├── .github/
│   └── workflows/
│       └── ci.yml                # GitHub Actions pytest CI
├── .streamlit/
│   └── config.toml               # Dark-mode dashboard theme
├── api/
│   └── app.py                    # FastAPI endpoints (/health, /similar, /predict-popularity)
├── artifacts/                    # Saved models, embeddings, catalog, metrics
├── data/
│   ├── raw/                      # Place your Kaggle dataset.csv here
│   └── processed/                # Cleaned/processed snapshots
├── sql/
│   └── schema.sql                # Normalized PostgreSQL schema
├── src/
│   ├── config.py                 # Env-backed configuration
│   ├── extract.py                # Raw CSV ingestion + SHA-256 checksum & manifest
│   ├── transform_load.py         # Data validation, normalization & idempotent Postgres upsert
│   ├── train.py                  # GroupShuffleSplit classifier + cosine similarity index
│   ├── evaluate.py               # Evaluation report generator
│   └── pipeline.py               # End-to-end CLI orchestrator
├── tests/
│   └── test_api_and_data.py      # API & data-quality unit tests
├── ui/
│   └── app.py                    # Streamlit dashboard (FastAPI + local artifact fallback)
├── .env.example
├── .gitignore
├── docker-compose.yml
├── requirements.txt
└── README.md