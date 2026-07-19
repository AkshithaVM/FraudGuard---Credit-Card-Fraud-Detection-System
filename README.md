# Credit Card Fraud Detection

A machine learning system that detects fraudulent credit card transactions using a Random Forest classifier trained on the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), with SMOTE applied to handle severe class imbalance. Predictions are served through a FastAPI REST endpoint.

## Overview

Credit card fraud detection is a classic imbalanced classification problem — in this dataset, only ~0.17% of transactions are fraudulent. This project:

- Explores and visualizes the class imbalance
- Scales features with `StandardScaler`
- Balances the training data using SMOTE (Synthetic Minority Oversampling Technique)
- Trains a Random Forest classifier
- Serves predictions via a FastAPI `/predict` endpoint

## Project Structure

```
credit_card_fraud_detection/
├── venv/                    # Virtual environment (not tracked in Git)
├── data/
│   └── creditcard.csv       # Dataset (not tracked in Git — see Setup)
├── notebooks/
│   └── fraud_detection.ipynb  # Data exploration and visualization
├── scripts/
│   └── train_model.py       # Trains and saves the model + scaler
├── models/
│   ├── fraud_model.pkl      # Trained Random Forest model (not tracked in Git)
│   └── scaler.pkl           # Fitted StandardScaler (not tracked in Git)
├── api/
│   ├── __init__.py
│   └── app.py                # FastAPI app serving predictions
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/AkshithaVM/FraudGuard---Credit-Card-Fraud-Detection-System
cd credit_card_fraud_detection
```

### 2. Create and activate a virtual environment

**Windows (Git Bash):**
```bash
python -m venv venv
source venv/Scripts/activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (requires a free Kaggle account) and place it in the `data/` folder:

```
data/creditcard.csv
```

## Usage

### Explore the data

Open `notebooks/fraud_detection.ipynb` in VS Code or Jupyter to explore the dataset, visualize the class imbalance, and inspect features.

### Train the model

```bash
cd scripts
python train_model.py
```

This will:
- Load and preprocess the data
- Apply SMOTE to balance the training set
- Train a Random Forest classifier (100 trees)
- Print a classification report and confusion matrix
- Save the trained model and scaler to `models/`

### Run the API

From the project root:

```bash
uvicorn api.app:app --reload
```

The API will be available at `http://127.0.0.1:8000`. Interactive documentation (Swagger UI) is available at:

```
http://127.0.0.1:8000/docs
```

### Making a prediction

Send a POST request to `/predict` with a JSON payload containing all 30 features (`Time`, `V1`–`V28`, `Amount`):

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"Time": 0, "V1": -1.36, "V2": -0.07, "...": "...", "Amount": 149.62}'
```

Response:

```json
{"fraud": false}
```

## Model Performance

Evaluated on a held-out test set (20% of the data, stratified to preserve the real-world class ratio):

| Metric | Score |
|---|---|
| Precision (fraud) | 0.89 |
| Recall (fraud) | 0.92 |
| F1-score (fraud) | 0.90 |

Because fraud detection is highly imbalanced, accuracy alone is not a meaningful metric — precision and recall on the fraud class are the primary indicators of model quality here. Recall is generally prioritized, since missing actual fraud (a false negative) is typically costlier than a false alarm.

## Tech Stack

- **Python 3.11**
- **pandas** — data loading and manipulation
- **scikit-learn** — preprocessing, model training, evaluation
- **imbalanced-learn (SMOTE)** — class imbalance handling
- **FastAPI** — REST API for serving predictions
- **uvicorn** — ASGI server
- **joblib** — model/scaler serialization
- **matplotlib** — visualization

## Future Improvements

- Hyperparameter tuning (grid search / randomized search on Random Forest parameters)
- Experiment with alternative models (XGBoost, LightGBM)
- Containerize with Docker for consistent deployment
- Add input validation and logging to the API
- Add automated tests for the API and model pipeline

## License

This project uses the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle, released under the Open Database License (ODbL).
