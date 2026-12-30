import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATA_PATH = "dataset/student_performance.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET INFORMATION ==========")

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

df = df.drop_duplicates()
df = df.dropna()

print("\nMissing Values:")
print(df.isnull().sum())

def classify_performance(marks):
    if marks < 50:
        return "Low"
    elif marks < 75:
        return "Medium"
    else:
        return "High"

df["performance"] = df["final_marks"].apply(classify_performance)

print("\nPerformance Distribution:")
print(df["performance"].value_counts())

X = df[
    [
        "study_hours",
        "attendance",
        "previous_marks",
        "assignment_score",
        "sleep_hours",
        "extracurricular"
    ]
]

y = df["performance"]

categorical_features = ["extracurricular"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=4,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42
            )
        )
    ]
)

model.fit(X_train, y_train)

print("\nModel training completed successfully!")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=["Low", "Medium", "High"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=["Low", "Medium", "High"]
    )
)

os.makedirs("model", exist_ok=True)

joblib.dump(
    model,
    "model/student_model.pkl"
)

print("\nModel saved successfully!")
print("File: model/student_model.pkl")

print("\nSTUDENT PERFORMANCE PREDICTION READY!")