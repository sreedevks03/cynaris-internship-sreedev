
import pandas as pd

from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# STEP 1: Load dataset
iris = load_iris(as_frame=True)

X = iris.data
y = iris.target

print("Dataset shape:", X.shape)
print("Class distribution:")
print(y.value_counts().sort_index())

# STEP 2: Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# STEP 3: Compare three scaling methods using CV
scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler()
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for name, scaler in scalers.items():

    # Pipeline prevents scaling leakage between CV folds
    model = Pipeline([
        ("scaler", scaler),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    results.append({
        "Scaler": name,
        "Mean_CV_Accuracy": scores.mean(),
        "Std_CV_Accuracy": scores.std()
    })

# STEP 4: Display and save results
results_df = pd.DataFrame(results)

print("\nCross-Validation Results:")
print(results_df.to_string(index=False))

output_dir = Path(__file__).resolve().parent / "outputs"
output_dir.mkdir(exist_ok=True)

results_df.to_csv(
    output_dir / "validation_results.csv",
    index=False
)

# STEP 5: Evaluate StandardScaler model on test data
final_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

final_model.fit(X_train, y_train)

predictions = final_model.predict(X_test)

print("\nFinal Test Accuracy:",
      accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# STEP 6: Basic tests
assert len(X_train) == 120
assert len(X_test) == 30
assert len(results_df) == 3
assert results_df["Mean_CV_Accuracy"].between(0, 1).all()

print("\nAll basic tests passed!")
print("W2D4 practical completed successfully.")
