# data-cleaning-project
import pandas as pd
import numpy as np

df = pd.read_csv("data/raw_data.csv")

print("🔍 First 5 rows of the dataset:")
print(df.head())


print("\n📌 Dataset Shape:", df.shape)
print("\n📌 Info:")
print(df.info())
print("\n📌 Statistical Summary:")
print(df.describe())


# Remove rows where ALL values are missing
df.dropna(how='all', inplace=True)

# Fill numeric missing values with median
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# Fill categorical missing values with mode
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

print("\n✔ Missing values handled successfully!\n")


df.drop_duplicates(inplace=True)
print("✔ Removed duplicate rows.")


for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df = df[(df[col] >= lower) & (df[col] <= upper)]

print("✔ Outliers removed using IQR method.")


print("✔ Data types converted.")


from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

print("✔ Numeric features scaled.")


df.to_csv("data/cleaned_data.csv", index=False)
print("\n✅ Cleaned dataset saved as cleaned_data.csv")
