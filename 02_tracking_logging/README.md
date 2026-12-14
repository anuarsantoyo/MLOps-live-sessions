# Class 2 — Experiment tracking + fair comparison

The skill: log every run so it can be found and compared later, and compare runs fairly
to pick a winner on evidence.

This folder trains three variants of the Fashion-MNIST CNN (different learning rates) and
logs each to MLflow: params, metrics, tags, the confusion matrix, and the model. Then you
compare them fairly (shared controls) and pick a winner using a business rule, not just
the highest score.

## Run

From this folder:

    python scripts/track.py --config configs/baseline.yaml --name baseline
    python scripts/track.py --config configs/lr01.yaml --name lr01
    python scripts/track.py --config configs/lr0001.yaml --name lr0001

Each run trains (about a minute) and logs to a local MLflow store at
work/mlflow/tracking.db. The first run downloads Fashion-MNIST into data/.

Open the UI:

    mlflow ui --backend-store-uri sqlite:///work/mlflow/tracking.db

Then open http://127.0.0.1:5000.

## What each run logs

    params    lr, epochs, batch_size, seed
    tags      data_sha256, split_sha256, source_sha256, config_sha256
    metrics   accuracy, macro_f1, coats_as_dress
    artifact  the confusion matrix (rows = actual, columns = predicted)
    model     the trained weights

## The fair comparison

The three runs share data_sha256, split_sha256 and source_sha256 (same data, split, code),
so they are comparable. Only config_sha256 differs (the learning rate). The declared
primary metric is macro-F1; the business gate is "at most 3% of coats mislabeled as
Dress". Apply the gate first, then rank by macro-F1.

Instructors: see INSTRUCTOR_GUIDE.md for the full teaching flow.
