import requests
import json

# Test data
test_data = {
    "age": 70,
    "gender": "M",
    "length_of_stay": 5,
    "prior_admissions_count": 2,
    "high_risk_medications_count": 3,
    "abnormal_vitals_count": 1,
    "comorbidity_score": 4,
    "admission_type": "emergency",
    "discharge_disposition": "home"
}

# Make request
response = requests.post('http://127.0.0.1:5000/predict', json=test_data)

print(f"Status Code: {response.status_code}")
print(f"Response: {response.json()}")
