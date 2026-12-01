
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# W1D3: Data Loading, Cleaning and Inspection

# 1. Load the dataset
DATA_PATH = Path("../iris.csv")
df = pd.read_csv(DATA_PATH)

print("=== DATASET LOADED ===")
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# 2. Inspect the dataset
print("\n=== DATA INSPECTION ===")
print("\nColumn names:", df.columns.tolist())
print("\nData types:")
print(df.dtypes)
print("\nStatistical summary:")
print(df.describe(include="all"))

# 3. Clean column names and remove unnecessary columns
df.columns = df.columns.str.strip()
df = df.loc[:, ~df.columns.str.contains("^Unnamed", case=False)]

# Remove ID columns if present
id_columns = [col for col in df.columns if col.lower() == "id"]
df = df.drop(columns=id_columns)

# Identify the target column
target = next(
    (col for col in df.columns if col.lower() == "species"),
    df.columns[-1]
)

# 4. Check missing values and duplicates
print("\n=== DATA QUALITY CHECK ===")
print("Missing values before cleaning:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

# Remove rows where the target is missing
df = df.dropna(subset=[target]).copy()

# Remove duplicate rows
df = df.drop_duplicates().copy()

# Fill missing feature values
for column in df.columns:
    if column == target:
        continue

    if pd.api.types.is_numeric_dtype(df[column]):
        df[column] = df[column].fillna(df[column].median())
    else:
        mode = df[column].mode()
        if not mode.empty:
            df[column] = df[column].fillna(mode[0])

# 5. Separate features and target
X = df.drop(columns=[target])
y = df[target]

# Convert features to numeric values
X = X.apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median())

# 6. Normalize features using Scikit-learn
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
scaled_df[target] = y.reset_index(drop=True)

# 7. Save cleaned dataset
OUTPUT_PATH = Path("cleaned_iris.csv")
scaled_df.to_csv(OUTPUT_PATH, index=False)

# 8. Final validation tests
assert not scaled_df.isnull().any().any()
assert not scaled_df.duplicated().any()
assert len(scaled_df) == len(y)
assert np.isfinite(X_scaled).all()

print("\n=== FINAL RESULTS ===")
print("Cleaned dataset shape:", scaled_df.shape)
print("Missing values remaining:", scaled_df.isnull().sum().sum())
print("Duplicate rows remaining:", scaled_df.duplicated().sum())
print("Feature means after scaling:", np.round(X_scaled.mean(axis=0), 3))
print("Feature standard deviations:", np.round(X_scaled.std(axis=0), 3))
print("\nAll validation tests passed!")
print("Saved file:", OUTPUT_PATH)
