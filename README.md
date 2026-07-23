# RiskEngine: Credit Risk Prediction

A machine learning pipeline and API that predicts loan default probability using extensive feature engineering and optimized gradient boosting.

## Architecture

- **Model:** XGBoost Classifier
- **Hyperparameter Optimization:** Optuna
- **Backend:** Flask REST API
- **Database:** PostgreSQL for prediction logging and tracking
- **Performance:** 0.91 AUC-ROC

## Usage

### Training

```bash
python train.py
```

### Running the API

```bash
python api.py
```

### Making a Prediction

```bash
curl -X POST -H "Content-Type: application/json" -d '{
    "income": 75000,
    "loan_amount": 25000,
    "credit_history": 5,
    "employment_length": 3,
    "debt_to_income": 0.42
}' http://localhost:8000/predict
```
