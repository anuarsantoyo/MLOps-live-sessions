# Class 1 — Reproducibility: Instructor's Guide

## What this class teaches

One skill: turn a trained model and a number into a run you can prove and recreate.

A model file and an accuracy are not a result. A result is the model plus a record of
everything that produced it, cross-referenced by hashes. By the end, students can answer
"which data, which settings, which code, which environment produced this model?" for any
run they make.

The vehicle: the same Fashion-MNIST CNN from Class 0, now trained by a script that writes
a complete, provable run directory instead of just saving model.pt.

## Where it sits in the course

Class 0 built the model and saved model.pt plus a number. This class asks whether that is
a result, and builds the receipt. The receipt's fields are exactly what MLflow stores in
Class 2 (params, metrics, tags, artifacts), so students meet every field by hand before
the tool does it for them.

## What students already know

The TinyCNN (conv, pool, flatten, linear), the training loop (loss, backward, step),
Fashion-MNIST, and that a saved model is just weights, not the code that made them.

## The demo at a glance

scripts/train.py trains the CNN and writes a run directory. scripts/verify.py re-hashes
every file in that directory and compares each to the receipt. The whole class is: build a
run, read the receipt, then tamper and get caught.

## Setup and environment

Everything runs with the system Python:

    /usr/bin/python3

Required packages (already installed on this machine):

    torch 2.11.0+cpu, torchvision 0.26.0+cpu, numpy, PyYAML

Check with:

    /usr/bin/python3 -c "import torch, torchvision, numpy, yaml; print(torch.__version__)"

All commands below run from the class folder (01_reproducibility).

## Before class (15 min prep)

1. cd into the class folder.
2. Pre-run one baseline so you have a finished run to inspect (the first run downloads
   Fashion-MNIST into data/, about 30 MB, needs internet):

       python scripts/train.py --config configs/baseline.yaml --output work/runs/baseline

   Training takes about a minute. Expected accuracy: around 0.87-0.88.
3. Verify it, and keep the output to show:

       python scripts/verify.py work/runs/baseline

4. Keep a pristine copy of model.pt so you can restore after the tamper demo:

       cp work/runs/baseline/model.pt work/runs/baseline/model.pt.pristine

5. Open configs/baseline.yaml and work/runs/baseline/run.json side by side so you can flip
   between them live.

## The command cheat sheet

    train   python scripts/train.py --config configs/baseline.yaml --output work/runs/NAME
    verify  python scripts/verify.py work/runs/NAME
    tamper  printf 'x' >> work/runs/NAME/model.pt

## The 90-minute flow, beat by beat

Each beat: the point (what they learn), what to say (talking points), what to show (the
live demo), and the moment to land (the one line to leave them with).

### Beat 1. The failure mode (8 min)

Point: a bare model file and a number are not a result.

What to say:
    "Class 0 ended with model.pt and 89.6%. Is that a result? Two weeks from now someone
    asks you: which data, which settings, which code? You cannot answer, because none of it
    was recorded. Today we make it answerable."

What to show:
    Hold up the Class 0 notebook's last two lines (torch.save + the accuracy print). Ask the
    class: what produced this number? Which settings, which split, which version of the
    code? No answer exists.

Moment to land: a model file is the output, not the experiment. The experiment is the model
plus everything that produced it.

### Beat 2. Content-addressing: identity by content (8 min)

Point: a file is identified by its content, not its name.

What to say:
    "model.pt is just a name. Rename it to winner.pt and the bytes are identical. Change
    one byte and it is a different file, even with the same name. A hash (SHA256) is a
    fingerprint of the exact bytes: same bytes, same hash, always; different bytes,
    different hash."

What to show:
    Rename a file, hash both, same hash. Change one byte, hash again, totally different.

        sha256sum work/runs/baseline/model.pt
        cp work/runs/baseline/model.pt work/model-copy.pt
        sha256sum work/model-copy.pt          # same hash: content, not name
        printf 'x' >> work/model-copy.pt
        sha256sum work/model-copy.pt          # different hash: one byte changed

Moment to land: identity by content, not by name. That is what "which model?" will mean
from now on.

### Beat 3. Config vs code, and YAML (12 min)

Point: the settings live in a config file, separate from the code.

What to say:
    "Hyperparameters are settings, not logic. They belong in a config file, not buried in
    train.py. If epochs=3 is hardcoded, changing it means editing code, which risks a bug.
    Put it in a file: configs/baseline.yaml."

    Then the YAML side note: "The ML world writes configs in YAML, not JSON. YAML is key:
    value, indentation instead of braces, and comments with #. Docker Compose, Kubernetes,
    MLflow all use it. Three gotchas: indentation is spaces and must be consistent;
    unquoted yes/no/on/off become booleans; and use yaml.safe_load, never yaml.load,
    because yaml.load can execute code."

What to show:
    Open configs/baseline.yaml (5 lines) and train.py side by side. Point at the
    yaml.safe_load line. Show the config copied into the run as config.json.

        cat configs/baseline.yaml
        cat work/runs/baseline/config.json

Moment to land: settings are data too. They get recorded just like everything else.

### Beat 4. The seed, and determinism (10 min)

Point: with a fixed seed, the same inputs give the same model, bit for bit.

What to say:
    "Training shuffles the data and starts weights at random. To make a run recreatable we
    pin the randomness: torch.manual_seed(seed) plus a seeded DataLoader. Same seed, same
    order, same starting weights, same model."

What to show:
    Run the same command twice into two folders, then compare the model hashes. (Each run
    takes about a minute; talk over it.)

        python scripts/train.py --config configs/baseline.yaml --output work/runs/run_a
        python scripts/train.py --config configs/baseline.yaml --output work/runs/run_b
        grep '"model_sha256"' work/runs/run_a/run.json work/runs/run_b/run.json

    The two model_sha256 values are identical. Point out that created_at differs: when
    differs, what is identical.

Moment to land: same seed, same model, provable. Without the seed, nothing is pinned.

### Beat 5. The data and the fixed split (8 min)

Point: the data and the split are pinned, not implicit.

What to say:
    "Which data did I train on? Fashion-MNIST, but that is a name. We hash the exact pixel
    bytes, so the receipt records the data by content. And which rows were train vs
    validation? A fixed, seeded split, written to dataset.json and hashed. If the data or
    the split changes, the hash changes and the receipt no longer matches."

What to show:
    Open dataset.json and point at the seeded indices. Show the two hashes in the receipt.

        head -c 300 work/runs/baseline/dataset.json
        grep -E 'data_sha256|split_sha256' work/runs/baseline/run.json

Moment to land: data is content-addressed too, and the split is a first-class input.

### Beat 6. The source snapshot and the environment (8 min)

Point: the code and the library versions are pinned, not assumed.

What to say:
    "Which code produced this model? The code on my laptop now might not be the code that
    ran yesterday. So the script zips the exact source (src/, scripts/, the config,
    requirements.txt) into source.zip at train time. And which versions? torch 2.11 today,
    but someone upgrades next week. environment.json records the versions that were
    actually installed."

What to show:
    List and unzip source.zip, then open environment.json.

        unzip -l work/runs/baseline/source.zip
        cat work/runs/baseline/environment.json

Moment to land: code and environment are pinned like data, not trusted to memory.

### Beat 7. Atomic write (4 min)

Point: a run is either fully there or not there, never half-written.

What to say:
    "If the script wrote model.pt, then crashed before writing the receipt, you would have
    a run that looks complete but is not. So it writes everything to a temp directory, then
    renames it into place in one step. The run appears only when it is complete."

What to show:
    Point at the temp-dir-then-rename lines in train.py: mkdtemp near the top,
    tmp.rename(output) at the end.

Moment to land: atomic publish means a half-finished run can never be mistaken for a real
one.

### Beat 8. The receipt, field by field (12 min)

Point: one record cross-references every hash. That record is the deliverable.

What to say:
    "run.json is the receipt. It stores the hash of the data, the split, the config, the
    source, the environment, the model, and the metrics. Read it and you can prove: this
    model came from this data, this split, this config, this code, this environment. That
    sentence is the entire skill."

What to show:
    Open run.json and walk every field, saying what each hash proves.

        cat work/runs/baseline/run.json

Moment to land: the receipt turns "trust me, I got 0.88" into "here is the proof."

### Beat 9. Verify and tamper (12 min)

Point: the receipt catches tampering. This is the climax.

What to say:
    "Now prove the receipt is not just decoration. scripts/verify.py re-hashes every file
    and compares each to the receipt. Watch it pass, then tamper with the model and watch
    it fail."

What to show:
    First, a clean verify:

        python scripts/verify.py work/runs/baseline

    Then tamper: append one byte to model.pt, and verify again.

        printf 'x' >> work/runs/baseline/model.pt
        python scripts/verify.py work/runs/baseline

    verify.py reports MISMATCH on model.pt and RUN TAMPERED. Restore the pristine copy and
    verify again to show it recovers.

        cp work/runs/baseline/model.pt.pristine work/runs/baseline/model.pt
        python scripts/verify.py work/runs/baseline

Moment to land: one changed byte is caught. "Prove what ran" is not a slogan, it is
checkable.

### Beat 10. Wrap and bridge to Class 2 (8 min)

Point: you just hand-built everything MLflow will do for you.

What to say:
    "Everything you wrote by hand here, config, metrics, hashes, the model, MLflow stores
    for you behind a run ID and a UI. Next class we open MLflow and you will recognize
    every field, because you built them yourself today."

What to show:
    Recap the receipt fields and name the MLflow counterpart for each: config becomes
    params, accuracy becomes a metric, hashes become tags, model.pt becomes an artifact.

Moment to land: the tool is a shortcut, not a black box. You already know what it stores.

## The moments to land (the exam-worthy lines)

1. A model file and a number are not a result.
2. Identity is by content, not name (the hash).
3. Settings, data, split, code and environment are all inputs, and all get pinned.
4. The receipt cross-references every hash, so "what produced this model" is provable.
5. verify.py re-hashes everything and catches any change, down to one byte.

## What can go wrong, and what to do

- First run downloads Fashion-MNIST (needs internet, about 30 MB). Pre-run before class.
- Two runs give different model_sha256: you are probably not on CPU, or the DataLoader
  generator was not seeded. This machine is CPU-only and the script seeds both, so it
  should not happen here.
- FileExistsError: you re-ran into an existing output path. Use a fresh --output name.
- verify.py reports a data MISMATCH after you changed machines: the data hash depends on
  the exact bytes on disk. Re-download a clean copy of Fashion-MNIST into data/.

## The bridge to Class 2

Class 2 opens MLflow and logs the same fields: params (the config), metrics (accuracy),
tags (the hashes), and the model artifact. Nothing is new; it is the receipt with a UI.
