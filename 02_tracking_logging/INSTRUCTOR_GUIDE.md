# Class 2 — Experiment tracking + fair comparison: Instructor's Guide

## What this class teaches

One skill: log every run so it can be found and compared later, and compare runs fairly to
pick a winner on evidence.

A week of experiments that leave no trace is worthless. MLflow records params, metrics,
artifacts and the model for each run, so a run can be found and compared a month later.
But comparing only makes sense when the runs are comparable: same data, same split, same
code. Then you pick a winner by a declared rule, not by whatever number looks biggest.

The vehicle: three variants of the Fashion-MNIST CNN (different learning rates), each
logged to MLflow with the Class 1 hashes carried over as tags.

## Where it sits in the course

Class 1 built the receipt by hand: data, split, config, source, environment, model, all
cross-referenced by hashes. This class logs those same hashes to MLflow as tags. The
config becomes params, the score becomes a metric, the model becomes an artifact. Nothing
is new, it is the receipt with a UI.

## What students already know

The TinyCNN and the training loop (Class 0), and the receipt and its hashes (Class 1).
They have NOT used MLflow.

## The demo at a glance

scripts/track.py trains one config and logs it to a local MLflow store (SQLite). Run it
three times with three learning rates, open the UI, and you have three comparable runs.
Then apply a business gate and rank.

## Setup and environment

    /usr/bin/python3

Required packages (already installed): torch 2.11.0+cpu, torchvision 0.26.0+cpu, numpy,
PyYAML, scikit-learn, mlflow 3.18.0.

Run the UI with:

    mlflow ui --backend-store-uri sqlite:///work/mlflow/tracking.db

Open http://127.0.0.1:5000. The experiment is named fashion-mnist-cnn.

All commands below run from the class folder (02_tracking_logging).

## Before class (20 min prep)

1. cd into the class folder.
2. Run all three configs so the store is full and you can open the UI immediately:

       python scripts/track.py --config configs/baseline.yaml --name baseline
       python scripts/track.py --config configs/lr01.yaml --name lr01
       python scripts/track.py --config configs/lr0001.yaml --name lr0001

   Each run trains in about a minute. The first run downloads Fashion-MNIST (~30 MB).
3. Start the UI and confirm three runs are there. Keep it open.
4. Open one receipt (work/receipts/lr01.tracking.json) and one confusion CSV
   (work/artifacts/lr01.confusion.csv) side by side so you can flip to them.

## The real numbers (this machine, seed 42, val set of 10,000)

    run       lr        accuracy   macro_f1   coats_as_dress
    baseline  0.001     0.8767     0.8772     27
    lr01      0.01      0.8937     0.8937     22
    lr0001    0.0001    0.8200     0.8210     34

Shared across all three runs (identical tags):

    data_sha256   1f243a60...
    split_sha256  3e629706...
    source_sha256 13430339...

Differing across runs (the only thing that changed):

    config_sha256  baseline 410c2da5...  lr01 7af69d15...  lr0001 f86bbca6...

Cross-class fact worth showing: data_sha256 and split_sha256 here are the SAME values as
in the Class 1 receipt, and baseline's config_sha256 matches Class 1 too. Same data, same
split, same config. Only source_sha256 differs (this class's code is track.py, not
train.py).

## The command cheat sheet

    train   python scripts/track.py --config configs/NAME.yaml --name NAME
    ui      mlflow ui --backend-store-uri sqlite:///work/mlflow/tracking.db

## The 90-minute flow, beat by beat

Each beat: the point, what to say, what to show, and the moment to land.

### Beat 1. Why track at all (7 min)

Point: ad-hoc tracking breaks down the moment you have more than one experiment.

What to say:
    "Last class we made one run provable. Now imagine a week of experiments: five settings,
    five result folders. Which one was the lr=0.01 run? What did it score? Without a log,
    you reopen five folders and hope. MLflow gives every run a record you can search and
    compare a month later."

What to show:
    A folder full of bare results with no memory (the failure mode), versus the MLflow UI
    listing runs with their params and metrics in one table.

Moment to land: every experiment leaves a trace, or it did not happen.

### Beat 2. What to log, and walking track.py (10 min)

Point: a run is params + metrics + tags + artifacts + model.

What to say:
    "Four things matter about a run. Params are the settings (lr, epochs). Metrics are the
    scores (accuracy, macro_f1). Tags are labels for finding and grouping (the hashes).
    Artifacts are files (the confusion matrix), and then the model itself."

What to show:
    Walk scripts/track.py top to bottom: log_params, log_metric, set_tag, log_artifact,
    log_model. Point at each call and name which of the four it writes.

Moment to land: params in, metrics out, tags to find, artifacts to keep, model to serve.

### Beat 3. Run all three and open the UI (10 min)

Point: see three runs side by side.

What to say:
    "Three runs, identical except the learning rate. Train them, then open the UI and you
    see all three in one table, comparable at a glance."

What to show:
    Run the three commands (or point at the pre-run results), open the UI, and show the
    runs table with accuracy and macro_f1 columns.

Moment to land: the log turns three trainings into one comparable table.

### Beat 4. Shared controls: fair comparison (10 min)

Point: runs are only comparable if they share data, split and code.

What to say:
    "Can I compare a run trained on 60,000 images with one trained on 1,000? No. Can I
    compare runs that used different validation splits? No. A fair comparison needs shared
    controls: same data, same split, same code. We log those three as tags, and we only
    compare runs whose three tags match."

What to show:
    In the UI, open two runs and read their Tags. data_sha256, split_sha256 and
    source_sha256 are identical across all three; config_sha256 is the only tag that
    differs. That is the whole experiment: one thing changed.

Moment to land: same data, same split, same code means the comparison is fair; the
differing config is the thing we are actually testing.

### Beat 5. The primary metric: macro-F1, not accuracy (8 min)

Point: declare one metric that decides, and know why.

What to say:
    "Accuracy can hide a failing class: if 9 classes are perfect and 1 class is always
    wrong, accuracy is still 90%. Macro-F1 averages the F1 score across all 10 classes
    equally, so a class that fails drags it down. When the classes matter equally, macro-F1
    is the honest number."

What to show:
    Point at the accuracy and macro_f1 columns in the UI. They are close here because the
    data is balanced, but state why you would still declare macro-F1 as the primary metric.

Moment to land: one declared primary metric, and a reason for it. Ranking needs a ruler.

### Beat 6. The business gate, and reading the confusion matrix (14 min)

Point: a business rule can override the score, and you read it from the confusion matrix.

What to say:
    "Coats are the most valuable category. A coat filed as a Dress appears in the wrong
    search results and sells slowly. So the business rule: a recipe is only considered if
    at most 3% of the validation coats are mislabeled as Dress. Among those that pass, the
    highest macro-F1 wins. This is a gate, not a score: it filters first, then you rank."

    Then teach the confusion matrix: "Rows are actual, columns are predicted. Coat is row
    4, Dress is column 3. The cell [4][3] is how many actual coats were predicted as Dress.
    That single cell is the gate's number."

What to show:
    Open the confusion CSV for one run. Find row 4 (Coat), column 3 (Dress). Read the
    number. Then show the coats_as_dress metric in the UI holds the same value.

        column-index  cat work/artifacts/lr01.confusion.csv

Moment to land: the gate is not a score, it is a filter, and its number lives in one cell
of the confusion matrix.

### Beat 7. Apply the gate, then rank (8 min)

Point: filter first, rank second.

What to say:
    "Three runs. The gate allows at most 3% of coats as Dress, and the val set has 977
    coats, so the cutoff is about 29. lr01 mislabels 22, baseline 27, lr0001 34. lr0001 is
    disqualified. Among the two that pass, rank by macro-F1: lr01 (0.8937) beats baseline
    (0.8772). The winner is lr01."

    Then the deeper point: "Here the highest-F1 run also passes the gate, so the answer is
    unambiguous. But the gate exists for the other case. Imagine a recipe with macro-F1
    0.90 but 60 coats-as-dress (6%): it scores highest and the gate still disqualifies it.
    That is why the gate comes first. The score says 'good overall'; the gate says 'good
    for the business'."

What to show:
    A small table on the board: the three coats_as_dress numbers vs the 29 cutoff, then the
    surviving ranking.

Moment to land: filter by the business rule first, then rank by the declared metric.

### Beat 8. Autologging vs explicit (5 min)

Point: autologging is convenient but does not know your business.

What to say:
    "MLflow can auto-log for you: mlflow.pytorch.autolog() records params, loss and the
    model with no extra code. But it cannot know your business. It will not set your
    shared-control tags (data, split, source hashes) and it will not compute coats_as_dress,
    because those are your rules, not PyTorch's. Convenience trades away the comparison
    discipline."

What to show:
    State the one-liner and contrast: an autologged run has params and loss but no shared
    hashes and no gate metric, so it cannot enter a fair comparison.

Moment to land: autolog for speed, explicit for the fields that make runs comparable.

### Beat 9. Audit an AI's recommendation (10 min)

Point: trust the logged evidence, not the summary. Recompute every claim.

What to say:
    "You ask an assistant to pick the recipe. It answers: 'Use baseline. It has the best
    accuracy of the three (0.88), only 15 coats mislabeled as Dress, and lr=0.001 is the
    standard choice.' Do not accept it. Check every claim against the store."

What to show:
    Walk the three claims and refute each from the logged records:
    - "best accuracy 0.88": lr01 has 0.8937, higher. Wrong.
    - "15 coats as Dress": baseline has 27, and lr01 has 22 (fewer). Wrong.
    - "lr=0.001 is standard": an opinion, not evidence.
    The correct answer is lr01, and it is found by reading the metrics, not the summary.

Moment to land: a summary is a claim, the store is the evidence. Read the store.

### Beat 10. Bridge to Class 3 (8 min)

Point: tracking is the first half; now pick and freeze one.

What to say:
    "You have three runs and a winner. But 'the winner' is still just a logged run. Which
    file is production? Next class we register the winner as a numbered version, point an
    alias at it, and make rollback possible. Tracking tells you what ran; the registry
    tells you what is live."

What to show:
    Point at the lr01 run in the UI and ask: "what would you put into production, and how
    would someone else know?" That unanswered question is the bridge.

Moment to land: tracking answers "what did I run"; the registry answers "what is live".

## The moments to land (the exam-worthy lines)

1. Every experiment leaves a trace, or it did not happen.
2. Runs are comparable only when they share data, split and code.
3. One declared primary metric, and a reason for it.
4. The gate is a filter, applied before ranking, and its number is one cell of the
   confusion matrix.
5. Trust the logged evidence, not the summary.

## What can go wrong, and what to do

- First run downloads Fashion-MNIST (~30 MB). Pre-run all three before class.
- The UI shows no runs: check you ran from this folder and the store is
  work/mlflow/tracking.db. The experiment is fashion-mnist-cnn, not Default.
- mlflow.pytorch.log_model raises "Unsupported signature type": this is the MLflow 3.x
  pt2 default. track.py already passes serialization_format="pickle" to avoid it.
- Logged-model URIs are models:/m-<hash>, not runs:/<run_id>/model. To load one back, use
  mlflow.pytorch.load_model("models:/m-<hash>").
- list_artifacts(run_id) does not show the logged model (it lives in the models namespace,
  not run artifacts). The confusion CSV does appear; verify the model with load_model.

## The bridge to Class 3

Class 3 registers the lr01 run as a numbered model version, points the active alias at it,
and adds the approval gate and rollback. Tracking made the run findable; the registry will
make it the production answer.
