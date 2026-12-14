
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

# ==========================================
# EXERCISE 1: DATA LOADING AND EDA
# ==========================================

folder = Path(__file__).resolve().parent
df = pd.read_csv(folder / "titanic.csv")

print("\n=== RAW DATA ===")
print(df.head())

print("\n=== DATA TYPES ===")
print(df.dtypes)

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== SURVIVAL DISTRIBUTION ===")
print(df["Survived"].value_counts())

print("\n=== STATISTICAL SUMMARY ===")
print(df.describe())

# ==========================================
# EXERCISE 2: HANDLING MISSING VALUES
# ==========================================

print("\n=== BEFORE CLEANING ===")
print(df[["Age", "Embarked"]].isnull().sum())

# Copy the dataset for learning exercises
practice_df = df.copy()

age_imputer = SimpleImputer(strategy="median")
embarked_imputer = SimpleImputer(strategy="most_frequent")

practice_df[["Age"]] = age_imputer.fit_transform(
    practice_df[["Age"]]
)

practice_df[["Embarked"]] = embarked_imputer.fit_transform(
    practice_df[["Embarked"]]
)

print("\n=== AFTER CLEANING ===")
print(practice_df[["Age", "Embarked"]].isnull().sum())

# ==========================================
# EXERCISE 3: ONE-HOT ENCODING
# ==========================================

categorical_columns = ["Sex", "Embarked"]

ohe = OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)

encoded_final = ohe.fit_transform(
    practice_df[categorical_columns]
)

encoded_columns = ohe.get_feature_names_out(
    categorical_columns
)

print("\n=== ENCODED DATA ===")
print(encoded_final[:5])
print("Encoded Columns:", encoded_columns)

# ==========================================
# EXERCISE 4: FEATURE SCALING
# ==========================================

numerical_columns = ["Age", "Fare"]

scaler = StandardScaler()

scaled_data = scaler.fit_transform(
    practice_df[numerical_columns]
)

scaled_df = pd.DataFrame(
    scaled_data,
    columns=numerical_columns,
    index=practice_df.index
)

print("\n=== SCALED DATA ===")
print(scaled_df.head())

print("\nScaled Mean:")
print(scaled_df.mean().round(2))

print("\nScaled Standard Deviation:")
print(scaled_df.std(ddof=0).round(2))

# ==========================================
# EXERCISE 5: COMPLETE PREPROCESSING PIPELINE
# ==========================================

numeric_features = ["Age", "Fare", "SibSp", "Parch"]
categorical_features = ["Sex", "Embarked", "Pclass"]

# Use original data, not practice_df
X = df[numeric_features + categorical_features]
y = df["Survived"]

# Split before fitting preprocessing
x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Numerical pipeline
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical pipeline
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore"
    ))
])

# Combine both pipelines
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Fit only on training data
x_train_ready = preprocessor.fit_transform(x_train)

# Transform test data without refitting
x_test_ready = preprocessor.transform(x_test)

print("\n=== FINAL PIPELINE RESULTS ===")
print("Training shape:", x_train_ready.shape)
print("Testing shape:", x_test_ready.shape)

# ==========================================
# VALIDATION TESTS
# ==========================================

assert x_train_ready.shape[0] == len(x_train)
assert x_test_ready.shape[0] == len(x_test)

assert x_train_ready.shape[1] == x_test_ready.shape[1]

assert np.isfinite(x_train_ready).all()
assert np.isfinite(x_test_ready).all()

print("\nAll validation tests passed!")
print("Exercise 5 completed successfully!")
feature_names = preprocessor.get_feature_names_out()
print("\nProcessed Feature Names:")
print(feature_names)
train_df = pd.DataFrame(
    x_train_ready,
    columns=feature_names,
    index=x_train.index
)
test_df = pd.DataFrame(
    x_test_ready,
    columns=feature_names,
    index=x_test.index
)
train_df["Survived"] = y_train
test_df["Survived"] = y_test
output_folder = folder / "outputs"
output_folder.mkdir(exist_ok=True)
train_df.to_csv(
    output_folder / "train_ml_ready.csv",
    index=False
)

test_df.to_csv(
    output_folder / "test_ml_ready.csv",
    index=False
)
