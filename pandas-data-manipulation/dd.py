import pandas as pd

# Load Indian population dataset
df = pd.read_csv("india_population.csv")

# Display basic information
print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nFirst 10 Rows:")
print(df.head(10))
# Clean population column by removing commas
population_col = "Percent Female Population - 2011 - Persons"

df[population_col] = pd.to_numeric(
    df[population_col].str.replace(",", "", regex=False),
    errors="coerce"
)

# Remove the India total row to analyse individual states
states = df[df["State/Union Territory"] != "India"].copy()

# Filter states with sex ratio above 950
filtered = states[states["Sex Ratio - 2011"] > 950]

print("\nStates with Sex Ratio above 950:")
print(filtered[["State/Union Territory", "Sex Ratio - 2011"]])
# Group states based on growth rate
growth_col = "Average Annual Exponential Growth Rate (%) - 2001-2011"

states["Growth Category"] = pd.cut(
    states[growth_col],
    bins=[0, 1.5, 2.0, float("inf")],
    labels=["Low", "Medium", "High"]
)

# Calculate average sex ratio for each category
result = states.groupby("Growth Category", observed=True)["Sex Ratio - 2011"].mean()

print("\nAverage Sex Ratio by Growth Category:")
print(result)
# Create first DataFrame with state and sex ratio
df1 = states[["State/Union Territory", "Sex Ratio - 2011"]]

# Create second DataFrame with state and growth rate
growth_col = "Average Annual Exponential Growth Rate (%) - 2001-2011"
df2 = states[["State/Union Territory", growth_col]]

# Merge both DataFrames using state name
merged_df = pd.merge(
    df1,
    df2,
    on="State/Union Territory"
)

print("\nMerged Data:")
print(merged_df.head(10))
# Create pivot table for average sex ratio by growth category
pivot = pd.pivot_table(
    states,
    values="Sex Ratio - 2011",
    index="Growth Category",
    aggfunc="mean"
)

print("\nPivot Table:")
print(pivot)
import os

# Export cleaned dataset
states.to_csv("cleaned_population.csv", index=False)
states.to_parquet("cleaned_population.parquet", index=False)

# Compare file sizes
print("\nCSV Size:", os.path.getsize("cleaned_population.csv"), "bytes")
print("Parquet Size:", os.path.getsize("cleaned_population.parquet"), "bytes")