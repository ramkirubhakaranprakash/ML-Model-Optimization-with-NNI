# 🚀 Machine Learning Model Optimization using Microsoft NNI

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-RandomForest-orange)
![Microsoft NNI](https://img.shields.io/badge/Microsoft-NNI-success)
![License](https://img.shields.io/badge/License-MIT-green)

## 📌 Project Overview

This project demonstrates **Machine Learning Model Optimization** using **Microsoft Neural Network Intelligence (NNI)** for automated hyperparameter tuning.

A **Random Forest Classifier** is trained on the **Breast Cancer Wisconsin Dataset**, and NNI automatically searches for the optimal hyperparameter combination to maximize classification accuracy.

The project also generates performance visualizations, saves the trained model, and stores experiment results for reproducibility.

---

## 🎯 Objectives

- Build a Random Forest classifier
- Optimize hyperparameters using Microsoft NNI
- Improve model accuracy automatically
- Save the best model
- Generate evaluation metrics
- Visualize model performance

---

## 🛠 Technologies Used

- Python 3.11
- Microsoft NNI
- Scikit-Learn
- NumPy
- Matplotlib
- Joblib
- JSON

---

## 📂 Project Structure

```
ML-Model-Optimization-with-NNI
│
├── config/
├── data/
├── experiment/
├── results/
│   ├── accuracy_chart.png
│   ├── confusion_matrix.png
│   ├── best_model.pkl
│   ├── best_result.json
│   └── results.txt
│
├── screenshots/
│   ├── overview.png
│   ├── trial_jobs.png
│   ├── best_trial.png
│   └── confusion_matrix.png
│
├── src/
│   ├── model.py
│   ├── train.py
│   ├── tuner.py
│   └── utils.py
│
├── config.yml
├── search_space.json
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 📊 Dataset

**Breast Cancer Wisconsin Dataset**

Source:
Scikit-Learn Built-in Dataset

Features: 30

Classes:
- Malignant
- Benign

Samples: 569

---

# ⚙ Hyperparameters Optimized

NNI searches the best combination of:

- Number of Trees (`n_estimators`)
- Maximum Tree Depth (`max_depth`)
- Split Criterion (`criterion`)
- Minimum Samples Split (`min_samples_split`)

Example Search Space

```json
{
    "n_estimators":[50,100,150,200],
    "max_depth":[5,10,15,20],
    "criterion":["gini","entropy"],
    "min_samples_split":[2,4,6]
}
```

---

# 📈 Results

## Best Accuracy

**96.49 %**

Best Hyperparameters

| Parameter | Value |
|------------|------|
| n_estimators | 100 |
| max_depth | 10 |
| criterion | gini |
| min_samples_split | 2 |

---

# 📉 Confusion Matrix

![Confusion Matrix](screenshots/confusion_matrix.png)

---

# 📊 Accuracy Chart

![Accuracy Chart](screenshots/accuracy_chart.png)

---

# 🔍 Microsoft NNI Dashboard

## Experiment Overview

![Overview](screenshots/overview.png)

---

## Trial Jobs

![Trial Jobs](screenshots/trial_jobs.png)

---

## Best Trial

![Best Trial](screenshots/best_trial.png)

---

# ▶ Running the Project

## Clone Repository

```bash
git clone https://github.com/ramkirubhakaranprakash/ML-Model-Optimization-with-NNI.git
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Train Model

```bash
python src/train.py
```

---

## Start NNI Hyperparameter Tuning

```bash
nnictl create --config config.yml
```

---

## Open Dashboard

```
http://127.0.0.1:8080
```

---

# 📌 Features

✔ Random Forest Classification

✔ Hyperparameter Optimization

✔ Microsoft NNI Integration

✔ Automatic Model Selection

✔ Model Serialization

✔ Accuracy Visualization

✔ Confusion Matrix Generation

✔ Experiment Tracking

---

# 📜 Future Improvements

- Support XGBoost
- Support LightGBM
- Support CatBoost
- Cross Validation
- Docker Deployment
- Streamlit Dashboard
- MLflow Integration

---

# 👨‍💻 Author

**Ram Kirubhakaran Prakash**

GitHub:
https://github.com/ramkirubhakaranprakash

LinkedIn:
(Add your LinkedIn URL)

---

## ⭐ If you found this project useful, consider giving it a star!