import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing import DataPreprocessor

def generate_synthetic_data(n_samples=10000):
    """Generate synthetic diabetic patient data for hospital readmission prediction"""
    np.random.seed(42)

    data = {
        'age': np.random.normal(65, 15, n_samples).clip(18, 100),
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'length_of_stay': np.random.exponential(5, n_samples).clip(1, 30),
        'prior_admissions_count': np.random.poisson(2, n_samples),
        'high_risk_medications_count': np.random.poisson(1.5, n_samples),
        'abnormal_vitals_count': np.random.poisson(1, n_samples),
        'comorbidity_score': np.random.normal(3, 1.5, n_samples).clip(0, 10),
        'admission_type': np.random.choice(['Emergency', 'Elective', 'Urgent'], n_samples),
        'discharge_disposition': np.random.choice(['Home', 'Facility'], n_samples)
    }

    df = pd.DataFrame(data)

    # Create target variable (readmission risk) based on features
    # Higher risk for older patients, longer stays, more prior admissions, etc.
    risk_score = (
        df['age'] * 0.01 +
        df['length_of_stay'] * 0.1 +
        df['prior_admissions_count'] * 0.2 +
        df['high_risk_medications_count'] * 0.15 +
        df['abnormal_vitals_count'] * 0.1 +
        df['comorbidity_score'] * 0.05 +
        (df['admission_type'] == 'Emergency').astype(int) * 0.3 +
        (df['discharge_disposition'] == 'Facility').astype(int) * 0.2
    )

    # Add some noise
    risk_score += np.random.normal(0, 0.1, n_samples)

    # Convert to binary target (high risk if score > median)
    df['readmission_risk'] = (risk_score > np.median(risk_score)).astype(int)

    return df

def main():
    print("Generating synthetic diabetic data...")
    df = generate_synthetic_data()

    print(f"Dataset shape: {df.shape}")
    print(f"Readmission risk distribution: {df['readmission_risk'].value_counts(normalize=True)}")

    # Split features and target
    X = df.drop('readmission_risk', axis=1)
    y = df['readmission_risk']

    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize preprocessor
    preprocessor = DataPreprocessor()

    # Fit and transform training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform test data
    X_test_processed = preprocessor.transform(X_test)

    print("Training RandomForest model...")
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_processed, y_train)

    # Evaluate
    y_pred = model.predict(X_test_processed)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Save model and preprocessor
    print("Saving model and preprocessor...")
    joblib.dump(model, 'models/readmission_model.joblib')
    joblib.dump(preprocessor, 'models/preprocessor.joblib')

    print("Model training completed successfully!")

if __name__ == '__main__':
    main()
