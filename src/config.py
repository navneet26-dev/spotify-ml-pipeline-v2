import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://spotify_user:spotify_pass@localhost:5432/spotify_ml",
    )
    raw_data_dir: str = os.getenv("RAW_DATA_DIR", "data/raw")
    processed_data_dir: str = os.getenv("PROCESSED_DATA_DIR", "data/processed")
    artifacts_dir: str = os.getenv("ARTIFACTS_DIR", "artifacts")

settings = Settings()
