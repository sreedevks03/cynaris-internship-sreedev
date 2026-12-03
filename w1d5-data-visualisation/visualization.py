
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

# Set a consistent plotting style
sns.set_theme(style="whitegrid")

# Load dataset
df = pd.read_csv(DATA_PATH)

# Select numerical features
numeric_columns = df.select_dtypes(include=np.number).columns
data = df[numeric_columns]

print("Dataset shape:", df.shape)
print("\nDataset summary:")
print(data.describe())

# 1. Histograms - feature distributions
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for column, ax in zip(numeric_columns, axes.flatten()):
    sns.histplot(data[column], kde=True, ax=ax)
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "histograms.png", dpi=150)
plt.close()

# 2. Boxplots - spread and potential outliers
plt.figure(figsize=(10, 6))
sns.boxplot(data=data)
plt.title("Boxplots of Iris Features")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "boxplots.png", dpi=150)
plt.close()

# 3. Scatter plot - relationship between two features
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df,
    x="sepal length (cm)",
    y="petal length (cm)"
)
plt.title("Sepal Length vs Petal Length")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "scatter_plot.png", dpi=150)
plt.close()

# 4. Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(
    data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Iris Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
plt.close()

print("\nAll four visualizations generated successfully!")
print("Output directory:", OUTPUT_DIR)
