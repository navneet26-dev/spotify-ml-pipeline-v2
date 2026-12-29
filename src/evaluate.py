import json
from pathlib import Path

def generate_report(artifacts_dir: str = "artifacts") -> dict:
    out_dir = Path(artifacts_dir)
    metrics_path = out_dir / "metrics.json"
    catalog_path = out_dir / "catalog.json"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    catalog = json.loads(catalog_path.read_text(encoding="utf-8")) if catalog_path.exists() else []

    report = {"catalog_size": len(catalog), "metrics": metrics}
    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    print(json.dumps(generate_report(), indent=2))
