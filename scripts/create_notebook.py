import nbformat as nbf

nb = nbf.v4.new_notebook()

# Cells
cells = [
    nbf.v4.new_markdown_cell("# Student Performance Prediction & Analysis\nThis notebook demonstrates the machine learning pipeline for predicting student performance. We will load the dataset, perform Exploratory Data Analysis (EDA), train our models, and evaluate them."),
    
    nbf.v4.new_code_cell("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LinearRegression, LogisticRegression\nfrom sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix\n\n# Set seaborn style\nsns.set_theme(style='whitegrid')"),
    
    nbf.v4.new_markdown_cell("## 1. Dataset Loading and Inspection"),
    nbf.v4.new_code_cell("df = pd.read_csv('../data/student_performance.csv')\ndf.head()"),
    nbf.v4.new_code_cell("df.info()"),
    nbf.v4.new_code_cell("df.describe()"),
    
    nbf.v4.new_markdown_cell("## 2. Exploratory Data Analysis (EDA)"),
    nbf.v4.new_code_cell("plt.figure(figsize=(8, 5))\nsns.scatterplot(x='study_hours', y='final_score', data=df)\nplt.title('Study Hours vs Final Score')\nplt.show()"),
    nbf.v4.new_code_cell("plt.figure(figsize=(8, 5))\nsns.histplot(df['final_score'], bins=20, kde=True)\nplt.title('Distribution of Final Scores')\nplt.show()"),
    
    nbf.v4.new_markdown_cell("## 3. Data Preprocessing"),
    nbf.v4.new_code_cell("X = df[['study_hours', 'attendance', 'previous_marks', 'assignment_score', 'sleep_hours', 'extracurricular_hours']]\ny_reg = df['final_score']\ny_class = df['pass_fail'].map({'PASS': 1, 'FAIL': 0})\n\nX_train, X_test, y_reg_train, y_reg_test, y_class_train, y_class_test = train_test_split(\n    X, y_reg, y_class, test_size=0.2, random_state=42\n)\n\nscaler = StandardScaler()\nX_train_scaled = scaler.fit_transform(X_train)\nX_test_scaled = scaler.transform(X_test)"),
    
    nbf.v4.new_markdown_cell("## 4. Model Training and Evaluation\n### Linear Regression (Score Prediction)"),
    nbf.v4.new_code_cell("lin_reg = LinearRegression()\nlin_reg.fit(X_train_scaled, y_reg_train)\ny_reg_pred = lin_reg.predict(X_test_scaled)\n\nprint('RMSE:', np.sqrt(mean_squared_error(y_reg_test, y_reg_pred)))\nprint('R2 Score:', r2_score(y_reg_test, y_reg_pred))"),
    
    nbf.v4.new_markdown_cell("### Logistic Regression (Pass/Fail Prediction)"),
    nbf.v4.new_code_cell("log_reg = LogisticRegression()\nlog_reg.fit(X_train_scaled, y_class_train)\ny_class_pred = log_reg.predict(X_test_scaled)\n\nprint('Accuracy:', accuracy_score(y_class_test, y_class_pred))\nprint('Confusion Matrix:\\n', confusion_matrix(y_class_test, y_class_pred))"),
    
    nbf.v4.new_markdown_cell("## 5. Sample Prediction"),
    nbf.v4.new_code_cell("sample_data = [[6.5, 85, 72, 80, 7, 2]]\nsample_scaled = scaler.transform(sample_data)\n\nprint('Predicted Score:', lin_reg.predict(sample_scaled)[0])\nprint('Pass Probability:', log_reg.predict_proba(sample_scaled)[0][1])")
]

nb['cells'] = cells

import os
os.makedirs('notebooks', exist_ok=True)
with open('notebooks/student_analysis.ipynb', 'w') as f:
    nbf.write(nb, f)
    
print("Notebook created.")
