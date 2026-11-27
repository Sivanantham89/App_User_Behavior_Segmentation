# Step 1 - Data Understanding and Cleaning

import pandas as pd

df = pd.read_csv("data/app_user_behavior.csv")

# make column names lowercase with underscores
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

print("Shape of data:", df.shape)
print(df.head())
print()
df.info()
print()
print(df.describe())

# missing values
print("\nMissing values in each column:")
print(df.isnull().sum())

# duplicates
print("\nDuplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()
df = df.drop_duplicates(subset="user_id")

# user_id is only an identifier, not a number to calculate with
df["user_id"] = df["user_id"].astype(str)

num_cols = df.select_dtypes(include="number").columns
cat_cols = df.select_dtypes(exclude="number").columns.drop("user_id")

# fill numeric columns with median (median is not affected much by outliers)
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# clean text columns and fill with most common value
for col in cat_cols:
    df[col] = df[col].str.strip().str.title()
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing values after cleaning:", df.isnull().sum().sum())

# handle outliers by capping at 1st and 99th percentile
for col in num_cols:
    low = df[col].quantile(0.01)
    high = df[col].quantile(0.99)
    df[col] = df[col].clip(low, high)

df.to_csv("data/cleaned_data.csv", index=False)
print("Cleaned data saved. Final shape:", df.shape)
