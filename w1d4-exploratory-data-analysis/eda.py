
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "iris.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

print("\n===== DATASET OVERVIEW =====")
print("Shape:", df.shape)

print("\n===== DATAFRAME INFO =====")
df.info()

print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# Identify column types
numeric_columns = df.select_dtypes(include=np.number).columns
categorical_columns = df.select_dtypes(exclude=np.number).columns

print("\nNumeric columns:", list(numeric_columns))
print("Categorical columns:", list(categorical_columns))

# 1. Distribution of numeric columns
if len(numeric_columns) > 0:
    df[numeric_columns].hist(figsize=(12, 8), bins=15)
    plt.suptitle("Distribution of Numeric Columns")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "distributions.png")
    plt.close()

# 2. Correlation heatmap
if len(numeric_columns) > 1:
    plt.figure(figsize=(9, 6))
    sns.heatmap(
        df[numeric_columns].corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
    plt.close()

# 3. Top 10 category counts

# 3. Top 10 category counts
if len(categorical_columns) > 0:
    category_column = categorical_columns[0]
    category_counts = df[category_column].value_counts().head(10)
    chart_title = f"Top 10 Categories - {category_column}"
else:
    # Create categories from sepal length ranges
    category_counts = pd.cut(
        df[numeric_columns[0]], bins=10
    ).value_counts().sort_values(ascending=False).head(10)
    chart_title = f"Top 10 Value Ranges - {numeric_columns[0]}"

plt.figure(figsize=(10, 5))
category_counts.plot(kind="bar")
plt.title(chart_title)
plt.xlabel("Category / Value Range")
plt.ylabel("Count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "top_categories.png")
plt.close()

# Additional data quality checks
print("\n===== DATA QUALITY =====")
print("Duplicate rows:", df.duplicated().sum())
print("Missing values:", df.isnull().sum().sum())

print("\nEDA completed. Charts saved in:", OUTPUT_DIR)
