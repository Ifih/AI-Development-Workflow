import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

class DataPreprocessor:
    def __init__(self):
        self.numerical_features = [
            'age', 'length_of_stay', 'prior_admissions_count',
            'high_risk_medications_count', 'abnormal_vitals_count',
            'comorbidity_score'
        ]
        
        self.categorical_features = [
            'gender', 'admission_type', 'discharge_disposition'
        ]
        
        self.preprocessor = None

    def create_pipeline(self):
        # Numerical pipeline
        numeric_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        # Categorical pipeline
        categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ])

        # Column transformer
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_pipeline, self.numerical_features),
                ('cat', categorical_pipeline, self.categorical_features)
            ])

        return self.preprocessor

    def fit_transform(self, X):
        """Fit the preprocessor and transform the data"""
        if self.preprocessor is None:
            self.create_pipeline()
        return self.preprocessor.fit_transform(X)

    def transform(self, X):
        """Transform data using the fitted preprocessor"""
        if self.preprocessor is None:
            raise ValueError("Preprocessor has not been fitted. Call fit_transform first.")
        return self.preprocessor.transform(X)

    def get_feature_names(self):
        """Get feature names after transformation"""
        if self.preprocessor is None:
            raise ValueError("Preprocessor has not been fitted. Call fit_transform first.")
            
        numeric_features = self.numerical_features
        
        # Get categorical feature names after one-hot encoding
        cat_features = []
        onehot = self.preprocessor.named_transformers_['cat'].named_steps['onehot']
        for i, feature in enumerate(self.categorical_features):
            cat_values = onehot.categories_[i][1:]  # Exclude first category (dropped)
            cat_features.extend([f"{feature}_{val}" for val in cat_values])
            
        return numeric_features + cat_features