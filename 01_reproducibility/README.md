# Class 1 — Reproducibility: making a run provable and recreatable

The skill: turn a trained model and a number into a run you can prove and recreate.
A model file and an accuracy are not a result; a result is the model plus a record of
everything that produced it, cross-referenced by hashes.

This folder is a tiny project that trains the Fashion-MNIST CNN from Class 0 and writes a
complete, provable run. Run it, inspect the run, then tamper with it and watch
verification fail.

## Run

From this folder (the project root):

    python scripts/train.py --config configs/baseline.yaml --output work/runs/baseline
    python scripts/verify.py work/runs/baseline

The first run downloads Fashion-MNIST into data/ (needs internet, about 30 MB). Training
takes about a minute on CPU.

## What a run contains

    config.json        a copy of the settings that were used
    dataset.json       the fixed, seeded train/val split
    environment.json   the library versions at run time
    source.zip         a snapshot of the exact code that ran
    model.pt           the trained weights
    metrics.json       {"accuracy": 0.88}
    run.json           the receipt: a hash of everything above, plus the raw data

The receipt (run.json) cross-references every fingerprint, so "this model came from this
data + this split + this config + this code + this environment" is provable.

## Verify

scripts/verify.py re-hashes every file and compares each to the receipt. Tamper with any
file (for example, append a byte to model.pt) and it reports MISMATCH.

Instructors: see INSTRUCTOR_GUIDE.md for the full teaching flow.
