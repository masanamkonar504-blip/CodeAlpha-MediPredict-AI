# CodeAlpha-MediPredict-AI
Disease Prediction from Medical Data using Machine Learning
# MediPredict AI — Disease Prediction Using Machine Learning

MediPredict AI is an educational machine learning application that predicts disease classes using trained models and patient-provided input features.

## Live Website

[Open MediPredict AI](https://codealpha-medipredict-ai-lfkjsklgrjdbbp9qu7z6hq.streamlit.app/)

## Project Overview

This project uses machine learning algorithms to build prediction models for three disease datasets:

- Heart Disease Prediction
- Diabetes Prediction
- Breast Cancer Prediction

The application is developed using Python and Streamlit.

## Features

- Three disease prediction modules.
- Interactive patient information forms.
- Machine learning model predictions.
- Model performance information.
- Positive-class probability display where supported.
- User-friendly web interface.

## Machine Learning Algorithms

The following algorithms were evaluated:

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- XGBoost

## Best Model Performance

| Disease | Selected Model | F1 Score |
|---|---|---:|
| Heart Disease | Random Forest | 90.00% |
| Diabetes | Random Forest | 98.44% |
| Breast Cancer | SVM | 97.62% |

*These are model evaluation results, not measures of clinical accuracy.*

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib
- Streamlit
- UCI Machine Learning Repository

## Project Structure

```text
CodeAlpha-MediPredict-AI/
│
├── app.py
├── requirements.txt
├── model_results.csv
│
└── models/
    ├── diabetes/
    │   ├── metadata.json
    │   └── model.joblib
    │
    ├── heart_disease/
    │   ├── metadata.json
    │   └── model.joblib
    │
    └── breast_cancer/
        ├── metadata.json
        └── model.joblib
```

## Installation and Run Locally

1. Clone the repository:

```bash
git clone https://github.com/masanamkonar504-blip/CodeAlpha-MediPredict-AI.git
```

2. Open the project directory:

```bash
cd CodeAlpha-MediPredict-AI
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## Disclaimer

This application is developed for educational and learning purposes only. It is not a medical diagnostic tool and must not replace professional medical advice, diagnosis, or treatment.

## Developer

**Konar Masanam**

GitHub: [masanamkonar504-blip](https://github.com/masanamkonar504-blip)

---

**Project:** MediPredict AI  
**Internship:** CodeAlpha
