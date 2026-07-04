import os
import json
import joblib
import nni

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from model import create_model
from utils import save_confusion_matrix, save_accuracy_chart


# -----------------------------
# Load Dataset
# -----------------------------
data = load_breast_cancer()

X = data.data
y = data.target


# -----------------------------
# Split Dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------
# Get Parameters from NNI
# -----------------------------
params = nni.get_next_parameter()

# Default parameters when running without NNI
if not params:
    params = {
        "n_estimators": 100,
        "max_depth": 10,
        "criterion": "gini",
        "min_samples_split": 2
    }


# -----------------------------
# Create Model
# -----------------------------
model = create_model(params)


# -----------------------------
# Train Model
# -----------------------------
model.fit(X_train, y_train)


# -----------------------------
# Prediction
# -----------------------------
predictions = model.predict(X_test)


# -----------------------------
# Accuracy
# -----------------------------
accuracy = accuracy_score(y_test, predictions)


# -----------------------------
# Create Results Folder
# -----------------------------
os.makedirs("results", exist_ok=True)


# -----------------------------
# Save Trained Model
# -----------------------------
joblib.dump(model, "results/best_model.pkl")


# -----------------------------
# Save JSON Results
# -----------------------------
result = {
    "accuracy": round(accuracy, 6),
    "hyperparameters": params
}

with open("results/best_result.json", "w") as file:
    json.dump(result, file, indent=4)


# -----------------------------
# Save Text Results
# -----------------------------
with open("results/results.txt", "w") as file:

    file.write("Machine Learning Model Optimization using Microsoft NNI\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Model Accuracy : {accuracy:.6f}\n\n")

    file.write("Best Hyperparameters\n")
    file.write("-" * 30 + "\n")

    for key, value in params.items():
        file.write(f"{key}: {value}\n")


# -----------------------------
# Save Graphs
# -----------------------------
save_confusion_matrix(y_test, predictions)
save_accuracy_chart(accuracy)


# -----------------------------
# Report Result to NNI
# -----------------------------
nni.report_final_result(accuracy)


# -----------------------------
# Print Output
# -----------------------------
print("=" * 60)
print("Machine Learning Model Optimization using Microsoft NNI")
print("=" * 60)

print(f"Model Accuracy : {accuracy:.6f}\n")

print("Best Hyperparameters")

for key, value in params.items():
    print(f"{key}: {value}")

print("\nResults successfully saved inside the results folder.")