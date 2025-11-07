import numpy as np
import xgboost as xgb
from sklearn.metrics import precision_score, recall_score, roc_auc_score
import joblib

class ReadmissionModel:
    def __init__(self):
        self.model = xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            min_child_weight=6,
            gamma=0,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='binary:logistic',
            scale_pos_weight=5,  # Adjust based on class imbalance
            random_state=42
        )

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train the model with optional validation set"""
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))

        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=True
        )

    def predict(self, X):
        """Make binary predictions"""
        return self.model.predict(X)

    def predict_proba(self, X):
        """Get probability predictions"""
        return self.model.predict_proba(X)[:, 1]

    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.predict(X_test)
        y_pred_proba = self.predict_proba(X_test)

        metrics = {
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        return metrics

    def save_model(self, filepath):
        """Save the model to disk"""
        joblib.dump(self.model, filepath)

    def load_model(self, filepath):
        """Load the model from disk"""
        self.model = joblib.load(filepath)

    def get_feature_importance(self, feature_names=None):
        """Get feature importance scores"""
        importance = self.model.feature_importances_
        if feature_names is not None:
            return dict(zip(feature_names, importance))
        return importance