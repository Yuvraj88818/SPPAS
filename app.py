import sqlite3
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
import json
from datetime import datetime
import os

app = Flask(__name__)
app.secret_key = 'super_secret_key_student_performance'

DB_PATH = 'database/students.db'

# Ensure database directory exists
os.makedirs('database', exist_ok=True)

# Initialize Database
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            study_hours REAL,
            attendance REAL,
            previous_marks REAL,
            assignment_score REAL,
            sleep_hours REAL,
            extracurricular_hours REAL,
            predicted_score REAL,
            pass_probability REAL,
            prediction TEXT,
            created_at TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Load models and scaler
try:
    score_model = joblib.load('models/score_model.pkl')
    pass_model = joblib.load('models/pass_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
except Exception as e:
    print(f"Warning: Models not loaded. Please run scripts/train_models.py first. Error: {e}")
    score_model, pass_model, scaler = None, None, None

def get_prediction(data_dict):
    """Helper function to run ML prediction pipeline"""
    if score_model is None or pass_model is None or scaler is None:
        raise ValueError("Machine Learning models are not loaded.")
        
    df = pd.DataFrame([data_dict])
    
    # Scale features
    scaled_features = scaler.transform(df)
    
    # Predict
    predicted_score = round(float(score_model.predict(scaled_features)[0]), 1)
    pass_prob = round(float(pass_model.predict_proba(scaled_features)[0][1]), 2)
    prediction_class = "PASS" if pass_prob >= 0.5 else "FAIL"
    
    return predicted_score, pass_prob, prediction_class

def save_prediction_to_db(data, score, prob, pred):
    """Save the prediction details to SQLite"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO predictions 
        (study_hours, attendance, previous_marks, assignment_score, sleep_hours, extracurricular_hours, predicted_score, pass_probability, prediction, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        data['study_hours'], data['attendance'], data['previous_marks'], 
        data['assignment_score'], data['sleep_hours'], data['extracurricular_hours'],
        score, prob, pred, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))
    conn.commit()
    conn.close()

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            # Extract form data
            data = {
                'study_hours': float(request.form['study_hours']),
                'attendance': float(request.form['attendance']),
                'previous_marks': float(request.form['previous_marks']),
                'assignment_score': float(request.form['assignment_score']),
                'sleep_hours': float(request.form['sleep_hours']),
                'extracurricular_hours': float(request.form['extracurricular_hours'])
            }
            
            # Basic validation
            for key, val in data.items():
                if val < 0:
                    flash(f"Error: {key.replace('_', ' ').title()} cannot be negative.", "danger")
                    return redirect(url_for('predict'))
                    
            if data['attendance'] > 100 or data['previous_marks'] > 100 or data['assignment_score'] > 100:
                flash("Error: Attendance, Previous Marks, and Assignment Score cannot exceed 100.", "danger")
                return redirect(url_for('predict'))
                
            predicted_score, pass_prob, prediction = get_prediction(data)
            
            save_prediction_to_db(data, predicted_score, pass_prob, prediction)
            
            # Render result
            # Pass data and prediction to result template
            return render_template('result.html', data=data, score=predicted_score, prob=pass_prob*100, prediction=prediction)
            
        except ValueError as e:
            flash(f"Error processing input: {str(e)}", "danger")
            return redirect(url_for('predict'))
        except Exception as e:
            flash("An unexpected error occurred. Please try again.", "danger")
            print(f"Error: {e}")
            return redirect(url_for('predict'))
            
    return render_template('predict.html')

@app.route('/analytics')
def analytics():
    return render_template('analytics.html')

@app.route('/model-performance')
def model_performance():
    try:
        with open('models/metrics.json', 'r') as f:
            metrics = json.load(f)
    except Exception:
        metrics = None
        
    return render_template('model_performance.html', metrics=metrics)

@app.route('/history')
def history():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM predictions ORDER BY id DESC LIMIT 50')
    predictions = cursor.fetchall()
    conn.close()
    return render_template('history.html', predictions=predictions)

# REST API
@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON payload provided"}), 400
            
        required_keys = ['study_hours', 'attendance', 'previous_marks', 'assignment_score', 'sleep_hours', 'extracurricular_hours']
        if not all(key in data for key in required_keys):
            return jsonify({"error": f"Missing required fields. Required: {required_keys}"}), 400
            
        predicted_score, pass_prob, prediction = get_prediction(data)
        
        save_prediction_to_db(data, predicted_score, pass_prob, prediction)
        
        return jsonify({
            "predicted_score": predicted_score,
            "pass_probability": pass_prob,
            "prediction": prediction
        }), 200
        
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "Internal Server Error"}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
