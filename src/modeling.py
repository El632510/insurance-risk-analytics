# src/modeling.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report
import xgboost as xgb

def prepare_modeling_datasets(df):
    """
    Prepares target flags for both Frequency and Severity modeling tasks.
    """
    processed_df = df.copy()
    
    # 1. Frequency Target: 1 if a claim occurred, else 0
    processed_df['ClaimOccurred'] = (processed_df['TotalClaims'] > 0).astype(int)
    
    # 2. Severity Subset: Restrict strictly to historical claim incidents
    severity_df = processed_df[processed_df['TotalClaims'] > 0].copy()
    
    print(f"✅ Frequency dataset shape: {processed_df.shape}")
    print(f"✅ Severity dataset shape: {severity_df.shape}")
    return processed_df, severity_df

def build_preprocessing_pipeline(categorical_cols, numerical_cols):
    """
    Creates an industrial-grade ColumnTransformer pipeline handling both 
    missing values and numeric scales without leaking information.
    """
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    return preprocessor

def get_model_instance(model_name, task_type='regression'):
    """
    Returns configured baseline model structures for standard evaluation.
    """
    if task_type == 'regression':
        if model_name == 'LinearRegression':
            return LinearRegression()
        elif model_name == 'RandomForest':
            return RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        elif model_name == 'XGBoost':
            return xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)
            
    elif task_type == 'classification':
        if model_name == 'LogisticRegression':
            return LogisticRegression(max_iter=1000, random_state=42)
        elif model_name == 'RandomForest':
            return RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1, class_weight='balanced')
        elif model_name == 'XGBoost':
            return xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)
            
    raise ValueError(f"Unknown model name '{model_name}' or task type '{task_type}'")

def train_and_evaluate_regressor(model_name, X_train, X_test, y_train, y_test, preprocessor):
    """
    Assembles preprocessing + model pipeline, trains it, and computes metrics.
    """
    model = get_model_instance(model_name, task_type='regression')
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
    
    print(f"🚀 Training Regression model: {model_name}...")
    pipeline.fit(X_train, y_train)
    
    preds = pipeline.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    
    print(f"📊 {model_name} -> RMSE: {rmse:.2f} | R²: {r2:.4f}")
    return pipeline, {"RMSE": rmse, "R2": r2}

def train_and_evaluate_classifier(model_name, X_train, X_test, y_train, y_test, preprocessor):
    """
    Assembles preprocessing + classifier pipeline, trains it, and evaluates targets.
    """
    model = get_model_instance(model_name, task_type='classification')
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
    
    print(f"🚀 Training Classification model: {model_name}...")
    pipeline.fit(X_train, y_train)
    
    preds = pipeline.predict(X_test)
    # Safely look for predict_proba if available for downstream premium scaling
    probs = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline['model'], 'predict_proba') else preds
    
    acc = accuracy_score(y_test, preds)
    print(f"📊 {model_name} -> Evaluation Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds, zero_division=0))
    
    return pipeline, probs

def calculate_risk_based_premium(p_claim, pred_severity, expense_loading=50.0, profit_margin=0.15):
    """
    Applies the mathematical insurance pricing framework:
    Premium = (P(claim) * Predicted Severity) + Expense Loading + Profit Margin Layout
    """
    pure_premium = p_claim * pred_severity
    base_premium = pure_premium + expense_loading
    final_premium = base_premium / (1 - profit_margin)
    return final_premium
if __name__ == "__main__":
    print("✅ Modular engineering functions loaded flawlessly with no circular imports!")