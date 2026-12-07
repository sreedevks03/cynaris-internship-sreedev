
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder

# 1. Load dataset
df = sns.load_dataset("titanic")

print("ORIGINAL DATASET")
print(df.head())
print("Shape:", df.shape)

# 2. Select categorical columns
categorical_columns = ["sex", "embarked", "embark_town", "class"]

# 3. Handle missing values
df[categorical_columns] = df[categorical_columns].fillna("Unknown")

# 4. Create OneHotEncoder
encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)

# 5. Fit and transform selected columns
encoded_data = encoder.fit_transform(df[categorical_columns])

# 6. Get encoded column names
encoded_columns = encoder.get_feature_names_out(categorical_columns)

# 7. Convert encoded data into a DataFrame
encoded_df = pd.DataFrame(
    encoded_data,
    columns=encoded_columns,
    index=df.index
)

# 8. Combine original dataset and encoded columns
df_final = pd.concat([df, encoded_df], axis=1)

# 9. Display results
print("\nENCODED DATA")
print(encoded_df.head())

print("\nENCODED COLUMN NAMES")
print(list(encoded_columns))

print("\nENCODED DATA SHAPE:", encoded_df.shape)

print("\nFINAL DATASET")
print(df_final.head())

print("\nFINAL DATASET SHAPE:", df_final.shape)
