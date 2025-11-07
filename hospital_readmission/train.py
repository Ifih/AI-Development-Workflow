import numpy as np
import pandas as pd
from src.model import ReadmissionModel
from src.preprocessing import DataPreprocessor
import joblib

# Generate dummy data
np.random.seed(42)
n_samples = 1000

data = {
    'age': np.random.randint(18, 90, n_samples),
    'length_of_stay': np.random.randint(1, 30, n_samples),
    'prior_admissions_count': np.random.randint(0, 5, n_samples),
    'high_risk_medications_count': np.random.randint(0, 10, n_samples),
    'abnormal_vitals_count': np.random.randint(0, 5, n_samples),
    'comorbidity_score': np.random.randint(0, 10, n_samples),
    'gender': np.random.choice(['Male', 'Female'], n_samples),
    'admission_type': np.random.choice(['Emergency', 'Elective', 'Urgent'], n_samples),
    'discharge_disposition': np.random.choice(['Home', 'Facility', 'Expired'], n_samples),
    'readmission': np.random.choice([0, 1], n_samples, p=[0.7, 0.3])  # Imbalanced
}

df = pd.DataFrame(data)

# Split into train and test (simple split)
train_df = df[:800]
test_df = df[800:]

X_train = train_df.drop('readmission', axis=1)
y_train = train_df['readmission']

X_test = test_df.drop('readmission', axis=1)
y_test = test_df['readmission']

# Preprocess
preprocessor = DataPreprocessor()
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Train model
model = ReadmissionModel()
model.train(X_train_processed, y_train, X_test_processed, y_test)

# Evaluate
metrics = model.evaluate(X_test_processed, y_test)
print("Model Metrics:", metrics)

# Save model and preprocessor
model.save_model('models/readmission_model.joblib')
joblib.dump(preprocessor, 'models/preprocessor.joblib')

print("Models saved successfully.")
