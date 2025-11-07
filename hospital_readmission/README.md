# Hospital Readmission Risk Predictor

A Flask-based web application that predicts the risk of hospital readmission for diabetic patients using machine learning. The application provides both a user-friendly web interface and a REST API for predictions.

## Features

- **Web Interface**: Intuitive form-based UI for inputting patient data and viewing predictions
- **Machine Learning Model**: XGBoost-based classifier trained on synthetic diabetic patient data
- **Risk Assessment**: Provides readmission risk probability and risk level (High/Low)
- **Feature Importance**: Displays top contributing factors to the prediction
- **REST API**: JSON-based API for programmatic access
- **Data Preprocessing**: Automated preprocessing pipeline with scaling and encoding
- **Model Training**: Scripts for training and evaluating the model

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd hospital_readmission
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Train the model (optional, pre-trained models are included):
   ```bash
   python src/train_model.py
   ```

## Usage

### Running the Web Application

1. Start the Flask server:
   ```bash
   python app.py
   ```

2. Open your browser and navigate to `http://127.0.0.1:5000`

3. Fill in the patient information form and click "Predict Readmission Risk"

### API Usage

The application provides a REST API endpoint for predictions.

#### Endpoint: `/predict`

- **Method**: POST
- **Content-Type**: application/json

**Request Body:**
```json
{
  "age": 70,
  "gender": "M",
  "length_of_stay": 5,
  "prior_admissions_count": 2,
  "high_risk_medications_count": 3,
  "abnormal_vitals_count": 1,
  "comorbidity_score": 4.0,
  "admission_type": "emergency",
  "discharge_disposition": "home"
}
```

**Response:**
```json
{
  "risk_probability": 0.75,
  "risk_level": "High",
  "top_contributing_factors": {
    "prior_admissions_count": 0.234,
    "age": 0.189,
    "length_of_stay": 0.156,
    "comorbidity_score": 0.098,
    "high_risk_medications_count": 0.087
  }
}
```

**Error Response:**
```json
{
  "error": "Missing required fields"
}
```

### Testing the API

Use the provided test script:

```bash
python test_predict.py
```

This will send a sample request to the running Flask app and print the response.

## Model Training

To train a new model:

1. Run the training script:
   ```bash
   python src/train_model.py
   ```

2. The script will:
   - Generate synthetic diabetic patient data
   - Preprocess the data
   - Train a RandomForest classifier
   - Evaluate the model
   - Save the model and preprocessor to the `models/` directory

Alternatively, use the XGBoost model:
```bash
python train.py
```

## Project Structure

```
hospital_readmission/
├── app.py                      # Main Flask application
├── train.py                    # XGBoost model training script
├── test_predict.py             # API testing script
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── src/
│   ├── preprocessing.py        # Data preprocessing utilities
│   ├── train_model.py          # RandomForest model training
│   └── model.py                # XGBoost model class
├── templates/
│   └── index.html              # Web interface template
├── models/                     # Trained models and preprocessors
│   ├── readmission_model.joblib
│   └── preprocessor.joblib
└── data/                       # Dataset files
    └── dataset_diabetes/
        ├── diabetic_data.csv
        └── IDs_mapping.csv
```

## Dependencies

- numpy==1.21.0
- pandas==1.3.0
- scikit-learn==0.24.2
- xgboost==1.4.2
- flask==2.0.1
- joblib==1.0.1
- python-dotenv==0.19.0
- gunicorn==20.1.0

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Disclaimer

This application is for educational and demonstration purposes only. It should not be used for actual medical decision-making without proper validation and clinical oversight.
