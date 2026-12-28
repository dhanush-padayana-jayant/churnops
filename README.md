# churnops: an end-to-end ML workflow for customer churn

A complete, tested machine learning workflow, from raw data to a served model and drift monitoring. Built to show the whole path a model takes in production, not just a notebook.

**The data is synthetic.** Customers are generated with a known churn mechanism (contract type, tenure, charges, support calls and so on), plus noise and a few missing values. Results show that the *workflow* works; they say nothing about a real telecom company. Run `python -m churnops generate` to export the data as CSV, or use `--data` to train on your own CSV with the same columns.

## What is in it

| Stage | What it does | Code |
|---|---|---|
| Data | Reproducible generator with missing values and an optional `drift` knob | `churnops/data.py` |
| Features | Median/most-frequent imputation, scaling and one-hot encoding inside a pipeline | `churnops/modeling.py` |
| Training | Compares logistic regression, random forest and gradient boosting by 5-fold CV AUC | `churnops/modeling.py` |
| Calibration | Isotonic calibration, so probabilities mean what they say | `churnops/modeling.py` |
| Decision | Picks the flagging threshold that minimises business cost on a validation split | `churnops/modeling.py` |
| Evaluation | One pass on an untouched test set: ROC, PR, calibration, cost curve, gains, permutation importance | `churnops/report.py` |
| Tracking | Every training run writes a JSON record (CV scores, metrics, costs) to `runs/` | `churnops/modeling.py` |
| Serving | Flask API with input validation: `/health`, `/model-info`, `/predict`, `/predict-batch` | `churnops/api.py` |
| Monitoring | Population Stability Index per feature against the training data | `churnops/monitor.py` |
| Ops | Dockerfile, Makefile, GitHub Actions CI running the tests | root, `.github/` |

Data split: 64% train, 16% validation (threshold choice), 20% test (used once).

## Results (20,000 synthetic customers, seed 42, 26% churn)

5-fold cross-validated ROC AUC on the training split:

| Model | CV AUC |
|---|---|
| Logistic regression | 0.806 +/- 0.008 |
| Gradient boosting | 0.798 +/- 0.010 |
| Random forest | 0.797 +/- 0.011 |

Logistic regression wins, which is expected here: the synthetic churn mechanism is itself logistic, so a linear model matches it. On real data a boosted model often does better.

Held-out test set (4,000 customers), threshold 0.23:

| Metric | Value |
|---|---|
| ROC AUC | 0.812 |
| Precision / recall for churners | 0.44 / 0.87 |
| Churners reached by contacting the top 20% of customers by risk | 45% |

Business cost, using illustrative costs of 400 for a missed churner and 100 for an unneeded retention offer:

| Strategy | Total cost on test set |
|---|---|
| Contact nobody | 416,000 |
| Contact everybody | 296,000 |
| **Model-guided (threshold 0.23)** | **172,200** |

That is 42% below the best naive strategy. The costs are assumptions, not data. Change `COST_FN` and `COST_FP` in `churnops/modeling.py` and the threshold moves with them.

![evaluation](results/evaluation.png)
![importance](results/feature_importance.png)

Contract type, tenure and support calls matter most, which matches how the data was generated.

### Drift monitoring demo

`python -m churnops drift` scores a freshly generated, deliberately shifted population (younger customers, higher charges, more support calls) against the training data. PSI flags `monthly_charges` (0.45), `support_calls_6m` (0.38) and `age` (0.31) as significant and leaves the other eight features stable (PSI below 0.01).

![drift](results/drift.png)

## Quick start

```bash
pip install -r requirements.txt
python -m churnops train          # trains, writes model.joblib, results/ and runs/
python -m churnops drift          # drift check on a shifted population
python -m churnops serve          # API on http://127.0.0.1:5000
python -m pytest -q               # 7 tests
```

Example request:

```bash
curl -X POST localhost:5000/predict -H 'Content-Type: application/json' -d '{
  "age": 40, "tenure_months": 5, "monthly_charges": 85, "support_calls_6m": 3,
  "late_payments_12m": 1, "num_services": 2, "contract": "month-to-month",
  "internet_service": "fiber", "payment_method": "electronic-check",
  "paperless_billing": "yes", "has_partner": "no"}'
# {"churn_probability": 0.8092, "flag_for_retention": true}
```

Invalid input returns HTTP 400 with the reason. `/predict-batch` takes `{"customers": [...]}` (up to 1,000).

Docker: `docker build -t churnops . && docker run -p 5000:5000 churnops` (the image trains a model during the build). I wrote the Dockerfile but have not built it here, as Docker was not available in my environment.

## Tests

Seven tests cover reproducible data generation, no overlap between splits, threshold choice against the cost ratio (on perfectly calibrated scores), PSI separating drift from noise, the model beating naive strategies, request validation, and the API end to end.

## Limitations and next steps

- Synthetic data, so the absolute numbers are not meaningful for any real business.
- Single model type per run; hyperparameter search and a proper experiment tracker (MLflow) would be the next step.
- Drift monitoring is a script, not a scheduled job, and nothing triggers automatic retraining.
- The API has no authentication or rate limiting.

## Author

Dhanush Padayana Jayant
