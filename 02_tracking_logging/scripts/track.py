"""Train the Fashion-MNIST CNN and log the run to MLflow."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"  # silence a startup hint

import mlflow
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import build_split, load_data, split_subsets
from src.model import TinyCNN

ROOT = Path(__file__).resolve().parent.parent
TRACKING_URI = "sqlite:///" + str(ROOT / "work" / "mlflow" / "tracking.db")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def json_digest(obj) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True))


def source_digest() -> str:
    files = sorted((ROOT / "src").glob("*.py"))
    return json_digest({p.name: p.read_text() for p in files})


def train_one(config, train_sub, val_sub):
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
    correct = total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            correct += (model(images).argmax(1) == labels).sum().item()
            total += len(labels)
    return model, correct / total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    run_name = args.name or Path(args.config).stem

    (ROOT / "work" / "mlflow").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)

    train_data, _ = load_data()
    split = build_split(config["seed"])
    train_sub, val_sub = split_subsets(train_data, split)

    with mlflow.start_run(run_name=run_name) as run:
        # config -> params
        mlflow.log_params(config)

        # the Class 1 hashes -> tags
        mlflow.set_tag("config_sha256", json_digest(config))
        mlflow.set_tag("data_sha256", json_digest(split))
        mlflow.set_tag("source_sha256", source_digest())

        # train, then log metric + model
        model, accuracy = train_one(config, train_sub, val_sub)
        mlflow.log_metric("accuracy", accuracy)
        info = mlflow.pytorch.log_model(model, artifact_path="model", serialization_format="pickle")

        # a receipt we can use to find this run later
        receipt = {
            "run_id": run.info.run_id,
            "run_name": run_name,
            "tracking_uri": TRACKING_URI,
            "model_uri": info.model_uri,
            "accuracy": accuracy,
            "config_sha256": json_digest(config),
            "data_sha256": json_digest(split),
            "source_sha256": source_digest(),
        }
        receipt_path = ROOT / "work" / "receipts" / f"{run_name}.tracking.json"
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True))

    print(f"accuracy: {accuracy:.4f}")
    print(f"run_id:   {run.info.run_id}")
    print(f"receipt:  work/receipts/{run_name}.tracking.json")


if __name__ == "__main__":
    main()
