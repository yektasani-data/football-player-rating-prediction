Football Player Rating Prediction

## Project Overview
This project focuses on predicting football player ratings using machine learning regression models. The goal is to analyze player performance data, identify relevant patterns, and build predictive models to estimate player ratings.

## Dataset
- Records: 173,587
- Features: 63
- Target Variable: player_rating

The dataset contains match-level football player performance information used for exploratory data analysis and predictive modeling.

## Project Workflow
1. Data Exploration and Quality Assessment
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Analysis
5. Model Training and Evaluation
6. Model Comparison
7. Interactive Dashboard Development

## Machine Learning Models
Four regression algorithms were implemented and compared:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

## Best Model Performance

Random Forest Regressor achieved the best performance on the test data.

| Metric | Result |
|---|---:|
| R² Score | 0.8389 |
| MAE | 0.2030 |
| RMSE | 0.3014 |

## Interactive Dashboard
An interactive dashboard was developed using Streamlit to explore the dataset and present the modeling results.

The dashboard includes:
- Project Overview
- Dataset Analysis
- Model Comparison
- Prediction Analysis
- Residual Analysis

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Jupyter Notebook

## Repository Structure
football-player-rating-prediction/
│
├── 01_Data_Exploration_and_Cleaning.ipynb
├── dashboard_analysis.ipynb
├── dashboard.py
├── Run_Dashboard.command
├── final_predictions.csv
├── model_comparison.csv
├── final_project_report.docx
├── Football Player Rating Prediction.docx
└── README.md
## How to Run the Dashboard

Install the required libraries:
pip install pandas numpy scikit-learn matplotlib streamlit
Run the dashboard:
streamlit run dashboard.py
## Project Type
Final Project — Data Analytics Bootcamp, Daneshkar Academy

## Author
Yekta Mohammadisani  
Mathematics and Applications Student | Aspiring Data Analyst
