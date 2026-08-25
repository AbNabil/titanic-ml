# titanic-ml

A minimal end-to-end ML project: trains a classifier on the classic Titanic dataset and predicts passenger survival.

Built as **Phase 1** of an MLOps learning path — focus on getting a clean, reproducible baseline: data → training → evaluation → versioned artifacts.

## What it does

`src/train.py`:

1. Loads `data/train.csv` (891 passengers)
2. Cleans missing values (fills `Age`, drops unusable columns)
3. Splits into train/test sets (80/20, seeded for reproducibility)
4. Trains a `LogisticRegression` model
5. Evaluates on the held-out test set
6. Saves artifacts: `models/model.joblib` + `reports/metrics.json`

## Results

| Metric | Score | Notes |
|---|---|---|
| Accuracy | **0.8045** | vs. 0.6145 for a "predict nobody survives" baseline |
| Precision | 0.7656 | When predicting "survived", correct ~77% of the time |
| Recall | 0.7101 | Catches ~71% of actual survivors |

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
```

Outputs metrics to the terminal and writes `models/model.joblib` + `reports/metrics.json`.

## Run with Docker

```bash
docker build -t titanic-ml .
docker run --rm -p 8000:8000 titanic-ml
```

Check the API:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
	-H "Content-Type: application/json" \
	-d '{"features": [1, 1, 30, 0, 0, 75]}'
```

## Project structure

```
titanic-ml/
├── data/            # raw dataset (Kaggle Titanic train.csv)
├── src/train.py     # training pipeline
├── src/api.py       # FastAPI prediction service
├── Dockerfile       # API container definition
├── models/          # saved model artifact
├── reports/         # metrics.json
└── requirements.txt # pinned dependencies
```

## Dataset

[Titanic — Machine Learning from Titanic](https://www.kaggle.com/c/titanic) (Kaggle). Binary classification target: `Survived` (0/1).

## Roadmap

- [x] Phase 1 — Baseline model, evaluation, GitHub repo
- [ ] Phase 2 — Experiment tracking (MLflow)
- [ ] Phase 3 — CI/CD pipeline
- [ ] Phase 4 — Model serving / API deployment
