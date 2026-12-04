# Class 1 — Reproducibility: making a run provable and recreatable

## The skill

Turn a trained model + a number into a run you can prove and recreate. A model file and
an accuracy are not a result; a result is the model plus a record of everything that
produced it, cross-referenced by hashes.

## The demo

This folder is a tiny project that trains the Fashion-MNIST CNN and writes a complete,
provable run. Run it, inspect the run, then tamper with it and watch verification fail.

## How to run

    python scripts/train.py --config configs/baseline.yaml --output work/runs/baseline
    python scripts/verify.py work/runs/baseline

Run from this folder (the project root). The first run downloads Fashion-MNIST into data/.

## The config format: YAML

The config is a YAML file, not JSON. YAML ("YAML Ain't Markup Language") is the config
format the ML world actually uses — Docker Compose, Kubernetes, CI/CD pipelines, MLflow,
DVC and Hydra all read it.

Why YAML for configs: human-readable (key: value, no braces), comments allowed with #,
and nesting by indentation instead of brackets.

Same data, JSON vs YAML:

    JSON:  {"lr": 0.001, "epochs": 3, "batch_size": 64, "seed": 42}

    YAML:
        lr: 0.001
        epochs: 3
        batch_size: 64
        seed: 42

Gotchas worth telling the class (and why the code uses yaml.safe_load):

- Indentation is meaningful — spaces, not tabs, and consistent depth.
- Unquoted yes / no / on / off become booleans. `retry: yes` is True, not "yes".
- yaml.load() can execute code; always use yaml.safe_load() for config files.

## What a run contains (work/runs/baseline/)

    config.json        a copy of the settings that were used
    dataset.json       the fixed, seeded train/val split
    environment.json   the library versions at run time
    source.zip         a snapshot of the exact code that ran
    model.pt           the trained weights
    metrics.json       {"accuracy": 0.89}
    run.json           the receipt: a hash of every file above + the score

## The teaching beats

1. The failure mode — model.pt + "89%" tell you nothing. Ask: which data, which settings,
   which code? No answer, because none of it was recorded.

2. Config vs code — the settings live in configs/baseline.yaml (a YAML file), not in the script. Change
   epochs in the config, not in train.py. The run copies config.json so the settings used
   are always known.

3. The seed — same seed, same result. Run the same command twice into two folders and show
   the model_sha256 is identical. Without the seed, nothing is pinned.

4. The fixed split — dataset.json holds the seeded train/val indices. The data hash is the
   hash of this split. Change the split and the hash changes.

5. The source snapshot — source.zip is the exact code that ran. "Which code produced this
   model" becomes answerable.

6. The environment — environment.json records the versions actually installed. Pin them in
   requirements.txt; record what was actually there at run time.

7. The receipt — run.json cross-references every hash. The deliverable: "this model = this
   data + this config + this code + this environment."

8. Atomic write — everything is written to a temp dir, then renamed in one step. A run is
   fully there or not there — never half-written.

9. Verify — scripts/verify.py re-hashes every file and compares to the receipt. Tamper with
   model.pt (or edit config.json) and run it again: it reports MISMATCH.

## The 90-minute flow

Rough timings for a live session. Runs take ~1 minute each; the explaining fills the time.

- 10 min — opening: the failure mode. "model.pt + 89.6% — is that a result?" Hook the problem.
- 15 min — config vs code + YAML. The structure, why settings live in a yaml, the YAML gotchas.
- 10 min — the seed / determinism. Run twice, show identical model_sha256.
- 10 min — data + split. dataset.json, the seeded split, why fixed, why hashed.
- 10 min — code + environment. Unzip source.zip, open environment.json.
- 15 min — the receipt. run.json field by field, what each hash proves.
- 5 min — atomic write. Temp + rename; never half-written.
- 10 min — verify + tamper. RUN VALID, then corrupt model.pt -> MISMATCH.
- 5 min — wrap + bridge. The mental model, then "MLflow records all of this for you."

Tip: pre-run one baseline run before class so you have a finished run to inspect, and talk
over the ~1 minute each live training takes.

## The moments to land

- Run twice -> identical model_sha256 (the seed works).
- Tamper with one file -> verify.py catches it (the receipt works).
- The receipt is the answer to "what actually produced this model?"

## The bridge to Class 2

MLflow stores exactly these fields — config as params, scores as metrics, hashes as tags,
the model as an artifact — behind a run_id and a UI. By the time you open MLflow next
class, you already know every field, because you wrote them by hand here.
