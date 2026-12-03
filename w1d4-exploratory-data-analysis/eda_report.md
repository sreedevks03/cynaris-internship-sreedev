
# Exploratory Data Analysis (EDA) Report

## 1. Dataset Overview

- Dataset: Iris
- Rows: 150
- Columns: 4
- Numeric features: 4
- Missing values: 0
- Duplicate rows: 1

## 2. Five Observations

1. The dataset contains 150 rows and 4 numerical features.
2. All four features use the float64 data type.
3. There are no missing values in the dataset.
4. One duplicate row was detected during data-quality inspection.
5. Petal length and petal width have a very strong positive correlation (0.962865).

## 3. Visualizations

- Numeric distributions: `outputs/distributions.png`
- Correlation heatmap: `outputs/correlation_heatmap.png`
- Top sepal-length ranges: `outputs/top_categories.png`

## 4. EDA Narrative

The Iris dataset contains 150 rows and four numerical features: sepal length, sepal width, petal length, and petal width. All features are stored using the float64 data type. Initial data-quality inspection found no missing values, but one duplicate row was detected.

Histograms were generated to understand the distributions of the numerical features. A correlation heatmap revealed a very strong positive relationship between petal length and petal width, with a correlation coefficient of 0.962865. Sepal length and petal length also showed a strong positive correlation of 0.871754. In contrast, sepal width and petal width showed a negative correlation of -0.366126.

Since the dataset has no categorical columns, sepal-length values were divided into ranges to create a frequency chart. These visualizations help identify patterns and relationships among the measurements.

The dataset appears complete in terms of missing values, although the duplicate row should be investigated before further processing. This EDA provides a useful foundation for future data preprocessing and machine learning tasks.
