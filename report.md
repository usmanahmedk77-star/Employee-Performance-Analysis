# Employee Performance Analysis

## Problem
Understand the factors affecting employee performance.

## Features
- Experience
- Working Hours
- Training Hours
- Projects Completed

## Output
- Performance Score

## 1. Objective
The objective is to explore employee data, identify relationships between employee characteristics and performance, and build a machine-learning model that predicts Performance Score.

## 2. Dataset
No original company dataset was attached. Therefore, this project contains a **synthetic dataset of 150 employees** created for demonstration and assignment purposes. Replace the CSV with the real HR dataset before making business decisions.

## 3. Data Preprocessing
The dataset was checked for missing values, data types, and unique values. All variables used in this demonstration are numeric.

## 4. Exploratory Data Analysis
Descriptive statistics and a correlation matrix were calculated. Scatter plots were created for every feature against Performance Score.

The strongest absolute correlation with Performance Score in this example is:
**ProjectsCompleted (correlation = 0.522)**

Correlation shows association and does not prove that one variable causes another.

## 5. Machine Learning
A Multiple Linear Regression model was used.

### Input features
- Experience
- Working Hours
- Training Hours
- Projects Completed

### Target
Performance Score

### Train/Test Split
- 80% training
- 20% testing
- Random state: 42

## 6. Model Evaluation
- MAE: **4.502**
- RMSE: **5.538**
- R²: **0.718**

Lower MAE and RMSE indicate lower prediction error. R² indicates how much variation in Performance Score is explained by the model.

## 7. Factor Analysis
The largest absolute regression coefficient in this demonstration is:
**ProjectsCompleted (coefficient = 1.267)**

The coefficient table in `outputs/model_coefficients.csv` contains all estimated effects.

## 8. Business Interpretation
1. Experience can be related to performance because experienced employees may have stronger skills and knowledge.
2. Training hours can indicate investment in employee development and may be associated with higher performance.
3. Projects completed can reflect productivity and practical output.
4. Working hours may be related to performance, but increasing working hours alone should not automatically be considered a good HR strategy.
5. HR should validate these findings using real organizational data and additional variables.

## 9. Recommendations
- Provide targeted training based on employee skill gaps.
- Monitor project workload and completion rates.
- Study performance across different experience levels.
- Avoid using working hours as the only productivity measure.
- Add future variables such as job role, absenteeism, satisfaction, manager ratings, salary, and workload.
- Test the model on future data before using it operationally.

## 10. Limitations
This is a synthetic demonstration dataset. The model metrics and relationships are not real company findings.

## 11. Project Files
- `data/employee_performance.csv` — synthetic dataset
- `outputs/data_quality_check.csv`
- `outputs/descriptive_statistics.csv`
- `outputs/correlation_matrix.csv`
- `outputs/model_coefficients.csv`
- `outputs/model_metrics.csv`
- `outputs/*.png` — charts
- `src/employee_performance_analysis.py` — complete Python code
- `README.md` — instructions
- `report.md` — complete report
- `analysis_walkthrough.md` — step-by-step explanation
