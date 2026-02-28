import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, precision_recall_fscore_support
import joblib
import os


class AttritionPredictor:
    def __init__(self):
        self.models = {
            'random_forest': None,
            'logistic_regression': None,
            'decision_tree': None,
            'gradient_boosting': None
        }
        self.best_model = None
        self.best_model_name = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.model_path = 'predictor/static/attrition_model.pkl'
        self.encoders_path = 'predictor/static/label_encoders.pkl'
        self.results = {}
        
    def prepare_data(self, df):
        """Prepare and encode data - Using 12 Balanced Features across all categories"""
        # Keep only the most important features (balanced across categories)
        # Compensation (3), Experience (3), Satisfaction (2), Demographics (2), Work (2)
        important_features = [
            'MonthlyIncome', 'DailyRate', 'MonthlyRate',  # Compensation
            'TotalWorkingYears', 'YearsAtCompany', 'YearsWithCurrManager',  # Experience
            'EnvironmentSatisfaction', 'JobInvolvement',  # Satisfaction
            'Age', 'MaritalStatus',  # Demographics
            'OverTime', 'DistanceFromHome',  # Work
            'Attrition'  # Target
        ]
        
        # Keep only important columns that exist
        df = df[[col for col in important_features if col in df.columns]]
        
        # Handle missing values
        df = df.fillna(df.median(numeric_only=True))
        
        # Encode categorical variables
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col != 'Attrition':
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        # Encode target variable
        if 'Attrition' in df.columns:
            le_target = LabelEncoder()
            df['Attrition'] = le_target.fit_transform(df['Attrition'])
            self.label_encoders['Attrition'] = le_target
        
        return df
    
    def train(self, data_path):
        """Train multiple models and select the best one"""
        df = pd.read_csv(data_path)
        
        # Prepare data
        df = self.prepare_data(df)
        
        # Split features and target
        X = df.drop('Attrition', axis=1)
        y = df['Attrition']
        
        self.feature_columns = X.columns.tolist()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train multiple models
        self.models['random_forest'] = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42
        )
        self.models['logistic_regression'] = LogisticRegression(
            max_iter=1000, random_state=42
        )
        self.models['decision_tree'] = DecisionTreeClassifier(
            max_depth=10, random_state=42
        )
        self.models['gradient_boosting'] = GradientBoostingClassifier(
            n_estimators=100, random_state=42
        )
        
        best_score = 0
        
        for name, model in self.models.items():
            # Train model
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_scaled, y, cv=5)
            cv_mean = cv_scores.mean()
            
            # Store results
            self.results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'cv_score': cv_mean,
                'classification_report': classification_report(y_test, y_pred),
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
            }
            
            # Select best model based on F1 score
            if f1 > best_score:
                best_score = f1
                self.best_model = model
                self.best_model_name = name
        
        # Save best model
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(self.best_model, self.model_path)
        joblib.dump({
            'encoders': self.label_encoders,
            'features': self.feature_columns,
            'scaler': self.scaler,
            'best_model_name': self.best_model_name,
            'results': self.results
        }, self.encoders_path)
        
        return {
            'best_model': self.best_model_name,
            'results': self.results
        }
    
    def load_model(self):
        """Load trained model"""
        if os.path.exists(self.model_path):
            self.best_model = joblib.load(self.model_path)
            encoder_data = joblib.load(self.encoders_path)
            self.label_encoders = encoder_data['encoders']
            self.feature_columns = encoder_data['features']
            self.scaler = encoder_data['scaler']
            self.best_model_name = encoder_data.get('best_model_name', 'random_forest')
            # Load results if available
            self.results = encoder_data.get('results', {})
            return True
        return False
    
    def predict(self, employee_data):
        """Predict attrition for a single employee - Using TOP 10 Features"""
        if self.best_model is None:
            self.load_model()
        
        # Prepare input data
        df = pd.DataFrame([employee_data])
        
        # Encode categorical variables
        for col in df.columns:
            if col in self.label_encoders:
                le = self.label_encoders[col]
                try:
                    df[col] = le.transform(df[col].astype(str))
                except:
                    # Handle unseen categories
                    df[col] = 0
        
        # Ensure correct feature order
        df = df[self.feature_columns]
        
        # Scale features
        df_scaled = self.scaler.transform(df)
        
        # Predict probability
        probability = self.best_model.predict_proba(df_scaled)[0][1]
        
        return probability
    
    def get_feature_importance(self):
        """Get feature importance from the model"""
        if self.best_model is None:
            self.load_model()
        
        if hasattr(self.best_model, 'feature_importances_'):
            importance = self.best_model.feature_importances_
            features = self.feature_columns
            
            return sorted(
                zip(features, importance),
                key=lambda x: x[1],
                reverse=True
            )
        return []
    
    def get_model_comparison(self):
        """Get comparison of all trained models"""
        return self.results
