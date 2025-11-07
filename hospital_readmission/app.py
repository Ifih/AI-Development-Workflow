import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
import joblib
from src.preprocessing import DataPreprocessor

app = Flask(__name__)

# Load the model and preprocessor
model = joblib.load('models/readmission_model.joblib')
preprocessor = joblib.load('models/preprocessor.joblib')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from request
        data = request.get_json()

        # Required fields
        required_fields = [
            'age', 'gender', 'length_of_stay', 'prior_admissions_count',
            'high_risk_medications_count', 'abnormal_vitals_count',
            'comorbidity_score', 'admission_type', 'discharge_disposition'
        ]

        # Check if all required fields are present
        if not all(key in data for key in required_fields):
            return jsonify({'error': 'Missing required fields'}), 400

        # Convert to DataFrame
        df = pd.DataFrame([data])

        # Map gender to match training data
        if 'gender' in df.columns:
            df['gender'] = df['gender'].map({'M': 'Male', 'F': 'Female'})

        # Map admission_type to match training data
        if 'admission_type' in df.columns:
            df['admission_type'] = df['admission_type'].map({'emergency': 'Emergency', 'elective': 'Elective', 'urgent': 'Urgent'})

        # Map discharge_disposition to match training data
        if 'discharge_disposition' in df.columns:
            df['discharge_disposition'] = df['discharge_disposition'].map({'home': 'Home', 'snf': 'Facility', 'rehab': 'Facility'})  # Assuming snf and rehab are both Facility

        # Preprocess the data
        X = preprocessor.transform(df)
        
        # Get prediction probability
        risk_probability = model.predict_proba(X)[0][1]
        
        # Get feature importance
        feature_importance = dict(zip(preprocessor.get_feature_names(), model.feature_importances_))

        # Sort features by importance
        top_features = dict(sorted(feature_importance.items(),
                                 key=lambda x: abs(x[1]),
                                 reverse=True)[:5])

        # Convert numpy types to Python types for JSON serialization
        top_features = {k: float(v) for k, v in top_features.items()}
        
        return jsonify({
            'risk_probability': float(risk_probability),
            'risk_level': 'High' if risk_probability >= 0.5 else 'Low',
            'top_contributing_factors': top_features
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)