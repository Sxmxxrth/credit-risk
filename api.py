from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
import datetime
# import psycopg2 # Intended for production logging

app = Flask(__name__)

try:
    model = joblib.load('risk_model.joblib')
except:
    model = None
    print("Warning: Model not found. Please run train.py first.")

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({"error": "Model not loaded"}), 500
        
    data = request.json
    
    try:
        # Expected features: income, loan_amount, credit_history, employment_length, debt_to_income
        features = pd.DataFrame([data])
        
        # Calculate risk score
        prob = model.predict_proba(features)[0][1]
        
        # Determine risk category
        risk_category = "LOW"
        if prob > 0.8:
            risk_category = "HIGH"
        elif prob > 0.5:
            risk_category = "MEDIUM"
            
        result = {
            "success": True,
            "default_probability": float(prob),
            "risk_category": risk_category,
            "timestamp": datetime.datetime.now().isoformat()
        }
        
        # In production: Log prediction to PostgreSQL here
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=False)
