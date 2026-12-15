import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
data = load_diabetes(as_frame=True)
df = data.data.copy()
df["target"] = data.target
print(df["target"])
print(df.shape)
print(df.head())
X = data.data
y = data.target

# Explore the data
print("Dataset shape:", X.shape)
print("Feature names:", X.columns)
print(X.head())
print("Missing values:", X.isnull().sum().sum())
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.head())
print()
print(y_train.head())
print(X_train.shape)
print(y_train.shape)
LR = LinearRegression()
LR.fit(X_train, y_train)
print("Coeff", LR.coef_)
print("Intercep", LR.intercept_)
y_pred = LR.predict(X_test)
print("First 5 actual values:", y_test.iloc[:5].values)
print("First 5 predictions:", y_pred[:5])

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R²:", r2)
import matplotlib.pyplot as plt

# Plot 1: Actual vs Predicted
plt.scatter(y_test, y_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "--")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.savefig("actual_vs_predicted.png")
plt.close()

# Plot 2: Residuals
errors = y_test - y_pred
plt.scatter(y_pred, errors)
plt.plot([y_pred.min(), y_pred.max()], [0, 0], "--")
plt.xlabel("Predicted")
plt.ylabel("Error (Actual - Predicted)")
plt.title("Residuals")
plt.savefig("residuals.png")
plt.close()

from sklearn.linear_model import Ridge, Lasso

# Create Ridge and Lasso models
ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=1.0, max_iter=10000)

# Train both models
ridge.fit(X_train, y_train)
lasso.fit(X_train, y_train)

# Make predictions
ridge_pred = ridge.predict(X_test)
lasso_pred = lasso.predict(X_test)

# Print coefficients
print("\nRidge coefficients:", ridge.coef_)
print("Lasso coefficients:", lasso.coef_)

# Count zero coefficients
print("Ridge zero coefficients:",
      np.sum(np.isclose(ridge.coef_, 0)))

print("Lasso zero coefficients:",
      np.sum(np.isclose(lasso.coef_, 0)))
