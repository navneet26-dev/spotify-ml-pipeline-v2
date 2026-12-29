import argparse
import json
from src.extract import extract_dataset
from src.transform_load import run_transform_load
from src.train import train_models
from src.evaluate import generate_report

def main(csv_path: str = "data/raw/dataset.csv") -> None:
    manifest = extract_dataset(csv_path)
    df, snapshot_path, db_loaded = run_transform_load(manifest["staged_file"], manifest=manifest)
    metrics = train_models(df)
    report = generate_report()
    print(json.dumps({
        "manifest": manifest,
        "snapshot_path": snapshot_path,
        "db_loaded": db_loaded,
        "metrics": metrics,
        "report": report,
    }, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/raw/dataset.csv", help="Path to Kaggle Spotify dataset.csv")
    args = parser.parse_args()
    main(args.csv)
