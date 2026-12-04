# Class 2 — Experiment tracking I: logging runs with MLflow

## The skill

Log every run so it can be found and compared later. This is Class 1's receipt, done by a
tool: MLflow stores your params, metrics, hashes, and model in a database, gives each run
an ID, and shows them all in a UI.

## The demo

The same Fashion-MNIST CNN. scripts/track.py trains it and logs everything to a local
MLflow store in one pass. Run a couple of configs, then open the MLflow UI and see them.

## How to run

    python scripts/track.py --config configs/baseline.yaml
    python scripts/track.py --config configs/lr01.yaml

    mlflow ui --backend-store-uri sqlite:///work/mlflow/tracking.db

Run from this folder. Runs metadata goes to work/mlflow/tracking.db; model files
(artifacts) go to mlruns/ (both gitignored). Open the UI at http://127.0.0.1:5000.

## The mapping — what Class 1's receipt becomes

    config (yaml)   ->  params     mlflow.log_params(config)
    accuracy        ->  metrics    mlflow.log_metric("accuracy", ...)
    the hashes      ->  tags       mlflow.set_tag("config_sha256", ...)
    model.pt        ->  artifact   mlflow.pytorch.log_model(model, "model")
    run.json        ->  run        with a run_id

Same five things, stored in a database instead of a folder.

## The teaching beats

1. The pain — Class 1's receipt is fine for one run; 50 runs means 50 folders to open.
2. What MLflow is — a tracking store; every run gets an ID and records params/metrics/
   tags/artifacts.
3. The mapping — config->params, accuracy->metrics, hash->tags, model->artifact.
4. First logged run — walk track.py, run it, open the UI, find the run, read its fields.
5. The receipt — run_id + model_uri, the .tracking.json file, fetching a run back.
6. Several runs — run a couple of configs, watch them accumulate in the UI.
7. Bridge — next class: compare these fairly and pick a winner.

## The moments to land

- The UI shows the same fields you wrote by hand in Class 1.
- A run_id is how you find a run a month later.
- The .tracking.json receipt (run_id + model_uri) is the seed of the registry in Class 4.

## The 90-minute flow

- 5 min — the pain: 50 runs, 50 folders.
- 10 min — what MLflow is: a store, a run_id, params/metrics/tags/artifacts.
- 10 min — the mapping from Class 1's receipt.
- 15 min — first logged run: walk track.py, run it, open the UI.
- 10 min — the receipt: run_id, model_uri, .tracking.json.
- 15 min — several runs in the UI.
- 5 min — wrap + bridge to comparing.

## The bridge to Class 3

Now we have runs in a database. Class 3 uses those same tags (data_sha256, source_sha256,
config_sha256) as the controls that make a comparison fair, then ranks and picks a winner.
