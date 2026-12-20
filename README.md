# AI & ML Customer Churn Demo

A small, reproducible machine learning project that trains a binary classifier on generated customer data and exposes a command line prediction workflow.

This is a learning scaffold, not a real churn model. The data is synthetic and the generated labels do not represent real customers or business outcomes.

## What it does

- Generates a deterministic synthetic customer dataset.
- Trains a scikit-learn random forest pipeline with a stratified train/test split.
- Reports accuracy, precision, recall, F1, and ROC AUC.
- Saves the trained pipeline and metrics locally.
- Loads the saved pipeline to score one customer or a JSON list of customers.

## Requirements

- Python 3.10 or newer
- pip

## Setup

From this directory, create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install packages:

```bash
python -m pip install -r requirements.txt
```

## Train

```bash
python -m aiml_project train
```

The command writes `artifacts/churn_model.joblib` and `artifacts/metrics.json`. The artifacts directory is created automatically.

## Predict

Train once first, then provide one JSON object:

```bash
python -m aiml_project predict --input "{\"tenure_months\": 12, \"monthly_charges\": 74.5, \"support_tickets\": 2, \"contract_months\": 12, \"uses_autopay\": 1}"
```

Or pass a JSON file containing one object or a list of objects:

```bash
python -m aiml_project predict --input-file examples/customers.json
```

The output includes the predicted class and the model's probability estimate for the positive class. These scores are only meaningful within this synthetic demonstration.

## Project layout

```text
aiml_project/       Dataset generation, model training, and CLI
examples/           Sample inference inputs
artifacts/          Created model and metrics (ignored by git)
```

## Input features

| Feature | Meaning | Demo range |
| --- | --- | --- |
| `tenure_months` | Months as a customer | 0–72 |
| `monthly_charges` | Monthly charge amount | 20–120 |
| `support_tickets` | Recent support tickets | 0–10 |
| `contract_months` | Contract length in months | 1, 12, or 24 |
| `uses_autopay` | Whether automatic payment is enabled | 0 or 1 |

## Next steps

For a real project, replace the synthetic generator with an approved, documented dataset; define the target carefully; check for data leakage and unfair performance differences; tune the model against a useful business metric; and add monitoring before deployment.
