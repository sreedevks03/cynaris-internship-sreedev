
# =====================================================
# W2D3: HANDLING IMBALANCED DATA USING SMOTE
# AI/ML 1M - Cynaris Solutions
# =====================================================

import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE


# STEP 1: CREATE AN IMBALANCED DATASET

X, y = make_classification(
    n_samples=1000,
    n_features=6,
    n_informative=4,
    n_redundant=1,
    weights=[0.95, 0.05],
    random_state=42
)

# Convert features into a Pandas DataFrame
feature_names = [
    "Feature_1", "Feature_2", "Feature_3",
    "Feature_4", "Feature_5", "Feature_6"
]

X = pd.DataFrame(X, columns=feature_names)
y = pd.Series(y, name="Target")

print("\nORIGINAL CLASS DISTRIBUTION")
print(y.value_counts().sort_index())


# STEP 2: SPLIT FEATURES AND TARGET INTO TRAIN AND TEST

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING CLASS DISTRIBUTION")
print(y_train.value_counts().sort_index())


# STEP 3: SCALE THE FEATURES

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# STEP 4: TRAIN BASELINE MODEL WITHOUT SMOTE

baseline_model = LogisticRegression(max_iter=1000)

baseline_model.fit(X_train_scaled, y_train)

baseline_predictions = baseline_model.predict(X_test_scaled)


# STEP 5: APPLY SMOTE TO TRAINING DATA ONLY

smote = SMOTE(
    sampling_strategy="auto",
    random_state=42,
    k_neighbors=5
)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train_scaled,
    y_train
)

print("\nCLASS DISTRIBUTION AFTER SMOTE")
print(y_train_resampled.value_counts().sort_index())

print("\nTraining shape before SMOTE:", X_train_scaled.shape)
print("Training shape after SMOTE:", X_train_resampled.shape)


# STEP 6: TRAIN MODEL USING SMOTE DATA

smote_model = LogisticRegression(max_iter=1000)

smote_model.fit(X_train_resampled, y_train_resampled)

smote_predictions = smote_model.predict(X_test_scaled)


# STEP 7: EVALUATE BOTH MODELS

def evaluate_model(name, actual, predicted):

    print(f"\n{'=' * 45}")
    print(name)
    print("=" * 45)

    print("Accuracy :", round(accuracy_score(actual, predicted), 4))
    print("Precision:", round(precision_score(actual, predicted, zero_division=0), 4))
    print("Recall   :", round(recall_score(actual, predicted, zero_division=0), 4))
    print("F1 Score :", round(f1_score(actual, predicted, zero_division=0), 4))

    print("\nClassification Report:")
    print(classification_report(
        actual,
        predicted,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(actual, predicted))


# Evaluate baseline model
evaluate_model(
    "BASELINE MODEL - WITHOUT SMOTE",
    y_test,
    baseline_predictions
)

# Evaluate SMOTE model
evaluate_model(
    "MODEL AFTER APPLYING SMOTE",
    y_test,
    smote_predictions
)


# STEP 8: FINAL SUMMARY

print("\nW2D3 SMOTE PRACTICAL COMPLETED!")
print("Original dataset:", X.shape)
print("Training samples after SMOTE:", X_train_resampled.shape[0])
print("Testing samples (unchanged):", X_test.shape[0])
