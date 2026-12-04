"""Train the Fashion-MNIST CNN and write a complete, provable run."""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import yaml
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import build_split, load_data, split_subsets
from src.model import TinyCNN

ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True))


def zip_source(dest: Path, config_path: str) -> None:
    """Snapshot the exact code + config + requirements into one archive."""
    files = sorted((ROOT / "src").glob("*.py"))
    files += sorted((ROOT / "scripts").glob("*.py"))
    files += [ROOT / config_path, ROOT / "requirements.txt"]
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())


def train_model(config, train_sub, val_sub):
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
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"run already exists: {output}. Choose a fresh path.")

    # Write everything to a temp dir first, then publish atomically at the end.
    tmp = Path(tempfile.mkdtemp(prefix=".run-", dir=output.parent))
    try:
        # 1. data: fixed seeded split
        train_data, _ = load_data()
        split = build_split(config["seed"])
        write_json(tmp / "dataset.json", split)

        # 2. code snapshot
        zip_source(tmp / "source.zip", args.config)

        # 3. environment
        write_json(tmp / "environment.json", {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
        })

        # 4. config copy
        write_json(tmp / "config.json", config)

        # 5. train + save model + metrics
        train_sub, val_sub = split_subsets(train_data, split)
        model, accuracy = train_model(config, train_sub, val_sub)
        torch.save(model.state_dict(), tmp / "model.pt")
        write_json(tmp / "metrics.json", {"accuracy": accuracy})

        # 6. the receipt: one record cross-referencing every hash
        receipt = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config_sha256": sha256_file(tmp / "config.json"),
            "data_sha256": sha256_file(tmp / "dataset.json"),
            "source_sha256": sha256_file(tmp / "source.zip"),
            "environment_sha256": sha256_file(tmp / "environment.json"),
            "model_sha256": sha256_file(tmp / "model.pt"),
            "metrics_sha256": sha256_file(tmp / "metrics.json"),
            "accuracy": accuracy,
        }
        write_json(tmp / "run.json", receipt)

        # 7. atomic publish: the run only exists once fully written
        tmp.rename(output)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    print(f"run written to {output}")
    print(f"accuracy: {accuracy:.4f}")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
