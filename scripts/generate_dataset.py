import pandas as pd
import numpy as np
import os

def generate_data(num_samples=1000):
    np.random.seed(42)
    
    student_id = np.arange(1, num_samples + 1)
    
    # Generate independent variables
    study_hours = np.random.uniform(1, 10, num_samples).round(1)
    attendance = np.random.uniform(60, 100, num_samples).round(1)
    previous_marks = np.random.uniform(40, 95, num_samples).round(1)
    assignment_score = np.random.uniform(50, 100, num_samples).round(1)
    sleep_hours = np.random.uniform(4, 9, num_samples).round(1)
    extracurricular_hours = np.random.uniform(0, 5, num_samples).round(1)
    
    # Calculate final score with some weights and random noise
    # Adjusting weights to ensure a good mix of passing and failing students
    base_score = -15
    score = (
        base_score +
        (study_hours * 2.0) +
        (attendance * 0.25) +
        (previous_marks * 0.4) +
        (assignment_score * 0.15) +
        (sleep_hours * 1.2) -
        (extracurricular_hours * 0.8)
    )
    
    # Add random noise
    noise = np.random.normal(0, 3, num_samples)
    final_score = np.clip(score + noise, 0, 100).round(1)
    
    # Calculate pass/fail (Pass if final score >= 50)
    pass_fail = np.where(final_score >= 50, 'PASS', 'FAIL')
    
    # Create DataFrame
    df = pd.DataFrame({
        'student_id': student_id,
        'study_hours': study_hours,
        'attendance': attendance,
        'previous_marks': previous_marks,
        'assignment_score': assignment_score,
        'sleep_hours': sleep_hours,
        'extracurricular_hours': extracurricular_hours,
        'final_score': final_score,
        'pass_fail': pass_fail
    })
    
    return df

if __name__ == "__main__":
    df = generate_data()
    
    # Ensure data directory exists
    os.makedirs('data', exist_ok=True)
    
    # Save to CSV
    df.to_csv('data/student_performance.csv', index=False)
    print("Dataset generated and saved to data/student_performance.csv")
