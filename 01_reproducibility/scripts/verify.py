"""Re-hash every file in a run and compare each to the receipt (run.json)."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import data_sha256, load_data


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# filename -> receipt key holding its expected hash
CHECKS = {
    "config.json": "config_sha256",
    "dataset.json": "split_sha256",
    "source.zip": "source_sha256",
    "environment.json": "environment_sha256",
    "model.pt": "model_sha256",
    "metrics.json": "metrics_sha256",
}


def main() -> None:
    run_dir = Path(sys.argv[1])
    receipt = json.loads((run_dir / "run.json").read_text())

    ok = True
    for filename, key in CHECKS.items():
        actual = sha256_file(run_dir / filename)
        expected = receipt[key]
        match = actual == expected
        ok = ok and match
        print(f"{'OK' if match else 'MISMATCH':9} {filename}")

    # The data itself is not stored inside the run dir (it is large and shared),
    # so re-load it and re-hash to confirm it is the same data.
    train_data, _ = load_data()
    match = data_sha256(train_data) == receipt["data_sha256"]
    ok = ok and match
    print(f"{'OK' if match else 'MISMATCH':9} data (reloaded)")

    print("\nRUN VALID" if ok else "\nRUN TAMPERED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
