import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def extract_dataset(source_csv: str = "data/raw/dataset.csv", raw_dir: str = "data/raw") -> dict:
    src_path = Path(source_csv)
    if not src_path.exists():
        raise FileNotFoundError(
            f"Source CSV not found: {src_path}. Place your dataset.csv inside data/raw/ and try again."
        )

    out_dir = Path(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    checksum = compute_sha256(src_path)
    dest_path = out_dir / f"dataset_{checksum[:12]}.csv"
    if not dest_path.exists():
        shutil.copy2(src_path, dest_path)

    df = pd.read_csv(dest_path)
    manifest = {
        "source_file": str(src_path),
        "staged_file": str(dest_path),
        "sha256": checksum,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "extracted_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "latest_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/raw/dataset.csv")
    args = parser.parse_args()
    print(json.dumps(extract_dataset(args.csv), indent=2))
