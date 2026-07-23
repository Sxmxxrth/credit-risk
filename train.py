import xgboost as xgb
import optuna
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import joblib

def create_synthetic_data(n_samples=50000):
    """Generate synthetic credit risk data for demonstration"""
    np.random.seed(42)
    income = np.random.normal(60000, 20000, n_samples)
    loan_amount = np.random.normal(15000, 8000, n_samples)
    credit_history = np.random.randint(0, 15, n_samples)
    emp_length = np.random.randint(0, 10, n_samples)
    dti = np.random.normal(0.3, 0.1, n_samples)
    
    # Generate risk based on rules
    risk_score = (loan_amount / income) * 2 - (credit_history * 0.1) + dti
    target = (risk_score > np.percentile(risk_score, 80)).astype(int)
    
    df = pd.DataFrame({
        'income': income,
        'loan_amount': loan_amount,
        'credit_history': credit_history,
        'employment_length': emp_length,
        'debt_to_income': dti
    })
    
    return df, target

def objective(trial, X_train, y_train, X_val, y_val):
    params = {
        'max_depth': trial.suggest_int('max_depth', 3, 9),
        'learning_rate': trial.suggest_loguniform('learning_rate', 0.01, 0.3),
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 7),
        'subsample': trial.suggest_uniform('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_uniform('colsample_bytree', 0.6, 1.0),
        'objective': 'binary:logistic',
        'eval_metric': 'auc'
    }
    
    model = xgb.XGBClassifier(**params, use_label_encoder=False)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    
    preds = model.predict_proba(X_val)[:, 1]
    return roc_auc_score(y_val, preds)

def main():
    print("Generating data...")
    X, y = create_synthetic_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    print("Running Optuna optimization...")
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, X_train, y_train, X_val, y_val), n_trials=20)
    
    print("Best params:", study.best_params)
    
    print("Training final model...")
    best_model = xgb.XGBClassifier(**study.best_params, use_label_encoder=False, objective='binary:logistic')
    best_model.fit(X_train, y_train)
    
    test_preds = best_model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, test_preds)
    print(f"Final Test AUC-ROC: {auc:.4f}")
    
    joblib.dump(best_model, 'risk_model.joblib')
    print("Model saved to risk_model.joblib")

if __name__ == '__main__':
    main()
