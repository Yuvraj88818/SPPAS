import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns

def train_and_evaluate():
    # Load dataset
    df = pd.read_csv('data/student_performance.csv')
    
    # Feature engineering / Preprocessing
    X = df[['study_hours', 'attendance', 'previous_marks', 'assignment_score', 'sleep_hours', 'extracurricular_hours']]
    y_reg = df['final_score']
    y_class = df['pass_fail'].map({'PASS': 1, 'FAIL': 0})
    
    # Train/Test Split
    X_train, X_test, y_reg_train, y_reg_test, y_class_train, y_class_test = train_test_split(
        X, y_reg, y_class, test_size=0.2, random_state=42
    )
    
    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 1. Linear Regression (Score Prediction)
    lin_reg = LinearRegression()
    lin_reg.fit(X_train_scaled, y_reg_train)
    y_reg_pred = lin_reg.predict(X_test_scaled)
    
    reg_metrics = {
        'mae': round(mean_absolute_error(y_reg_test, y_reg_pred), 2),
        'mse': round(mean_squared_error(y_reg_test, y_reg_pred), 2),
        'rmse': round(np.sqrt(mean_squared_error(y_reg_test, y_reg_pred)), 2),
        'r2': round(r2_score(y_reg_test, y_reg_pred), 2),
        'coefficients': dict(zip(X.columns, lin_reg.coef_))
    }
    
    # 2. Logistic Regression (Pass/Fail Prediction)
    log_reg = LogisticRegression()
    log_reg.fit(X_train_scaled, y_class_train)
    y_class_pred = log_reg.predict(X_test_scaled)
    
    class_metrics = {
        'accuracy': round(accuracy_score(y_class_test, y_class_pred) * 100, 2),
        'precision': round(precision_score(y_class_test, y_class_pred) * 100, 2),
        'recall': round(recall_score(y_class_test, y_class_pred) * 100, 2),
        'f1': round(f1_score(y_class_test, y_class_pred) * 100, 2),
        'confusion_matrix': confusion_matrix(y_class_test, y_class_pred).tolist()
    }
    
    # Ensure models directory exists
    os.makedirs('models', exist_ok=True)
    
    # Save models and scaler
    joblib.dump(lin_reg, 'models/score_model.pkl')
    joblib.dump(log_reg, 'models/pass_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    
    # Save metrics
    with open('models/metrics.json', 'w') as f:
        json.dump({'regression': reg_metrics, 'classification': class_metrics}, f)
        
    print("Models and scaler saved successfully!")
    
    # Generate Analytics Charts
    os.makedirs('static/images', exist_ok=True)
    
    # Set seaborn style
    sns.set_theme(style="whitegrid")
    
    # Chart 1: Study Hours vs Final Score
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x='study_hours', y='final_score', data=df, alpha=0.6)
    plt.title('Study Hours vs Final Score')
    plt.xlabel('Study Hours')
    plt.ylabel('Final Score')
    plt.savefig('static/images/study_vs_score.png')
    plt.close()
    
    # Chart 2: Attendance vs Final Score
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x='attendance', y='final_score', data=df, alpha=0.6, color='green')
    plt.title('Attendance vs Final Score')
    plt.xlabel('Attendance (%)')
    plt.ylabel('Final Score')
    plt.savefig('static/images/attendance_vs_score.png')
    plt.close()
    
    # Chart 3: Distribution of Final Scores
    plt.figure(figsize=(8, 5))
    sns.histplot(df['final_score'], bins=20, kde=True, color='purple')
    plt.title('Distribution of Final Scores')
    plt.xlabel('Final Score')
    plt.ylabel('Count')
    plt.savefig('static/images/score_distribution.png')
    plt.close()
    
    # Chart 4: Pass vs Fail Distribution
    plt.figure(figsize=(6, 5))
    sns.countplot(x='pass_fail', data=df, palette='Set2')
    plt.title('Pass vs Fail Distribution')
    plt.xlabel('Result')
    plt.ylabel('Count')
    plt.savefig('static/images/pass_fail_distribution.png')
    plt.close()
    
    print("Analytics charts generated and saved successfully!")

if __name__ == "__main__":
    train_and_evaluate()
