"""Train the Fashion-MNIST CNN and log the run to MLflow Tracking.

Each run logs:
  params   the config (lr, epochs, batch_size, seed)
  tags     the Class 1 hashes: data, split, source, config
  metrics  accuracy, macro-F1, and the coat-as-dress count (the business gate)
  artifact the confusion matrix (rows = actual, columns = predicted)
  model    the trained weights (pickle)

Runs that share data/split/source hashes are comparable; only the config differs.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

import mlflow
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import build_split, data_sha256, load_data, split_subsets
from src.model import TinyCNN

ROOT = Path(__file__).resolve().parent.parent
TRACKING_URI = "sqlite:///" + str(ROOT / "work" / "mlflow" / "tracking.db")
EXPERIMENT = "fashion-mnist-cnn"

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def json_digest(obj) -> str:
    # Matches Class 1's write_json + sha256_file (indent=2, sort_keys, no newline).
    return sha256_bytes(json.dumps(obj, indent=2, sort_keys=True).encode())


def source_digest() -> str:
    files = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))
    return sha256_bytes("".join(p.read_text() for p in files).encode())


def train_and_predict(config, train_sub, val_sub):
    torch.manual_seed(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(train_sub, batch_size=config["batch_size"],
                              shuffle=True, generator=generator)
    val_loader = DataLoader(val_sub, batch_size=1000)

    model = TinyCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    for _ in range(config["epochs"]):
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()

    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for images, batch_labels in val_loader:
            preds.append(model(images).argmax(1))
            labels.append(batch_labels)
    return model, torch.cat(preds).numpy(), torch.cat(labels).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    run_name = args.name or Path(args.config).stem

    (ROOT / "work" / "mlflow").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    train_data, _ = load_data()
    split = build_split(config["seed"])
    train_sub, val_sub = split_subsets(train_data, split)

    with mlflow.start_run(run_name=run_name) as run:
        # 1. Shared controls as tags: data, split, source (same across runs).
        data_hash = data_sha256(train_data)
        split_hash = json_digest(split)
        source_hash = source_digest()
        config_hash = json_digest(config)

        mlflow.set_tag("data_sha256", data_hash)
        mlflow.set_tag("split_sha256", split_hash)
        mlflow.set_tag("source_sha256", source_hash)
        mlflow.set_tag("config_sha256", config_hash)

        # 2. The config as params.
        mlflow.log_params(config)

        # 3. Train and evaluate.
        model, preds, labels = train_and_predict(config, train_sub, val_sub)

        accuracy = float((preds == labels).mean())
        macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
        cm = confusion_matrix(labels, preds, labels=list(range(10)))
        coats_as_dress = int(cm[4][3])  # actual Coat (4) predicted as Dress (3)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("macro_f1", macro_f1)
        mlflow.log_metric("coats_as_dress", coats_as_dress)

        # 4. The confusion matrix as an artifact.
        cm_path = ROOT / "work" / "artifacts" / f"{run_name}.confusion.csv"
        cm_path.parent.mkdir(parents=True, exist_ok=True)
        header = ",".join(CLASS_NAMES)
        cm_path.write_text("\n".join([header] + [",".join(map(str, row)) for row in cm]) + "\n")
        mlflow.log_artifact(str(cm_path), artifact_path="confusion")

        # 5. The model.
        info = mlflow.pytorch.log_model(model, artifact_path="model",
                                        serialization_format="pickle")

        # 6. A tracking receipt so we can find this run later.
        receipt = {
            "run_id": run.info.run_id,
            "run_name": run_name,
            "tracking_uri": TRACKING_URI,
            "model_uri": info.model_uri,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "coats_as_dress": coats_as_dress,
            "data_sha256": data_hash,
            "split_sha256": split_hash,
            "source_sha256": source_hash,
            "config_sha256": config_hash,
        }
        receipt_path = ROOT / "work" / "receipts" / f"{run_name}.tracking.json"
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True))

    print(f"run:      {run_name}")
    print(f"accuracy: {accuracy:.4f}   macro_f1: {macro_f1:.4f}   coats_as_dress: {coats_as_dress}")
    print(f"run_id:   {run.info.run_id}")
    print(f"receipt:  work/receipts/{run_name}.tracking.json")


if __name__ == "__main__":
    main()
