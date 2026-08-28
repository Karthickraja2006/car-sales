import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("09_used_car_price.csv")

print(df.head())
print(df.shape)
print(df.info())
print("Missing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())
print("\nInvalid Values:")

print("Negative car age:")
print((df["car_age_years"] < 0).sum())

print("Negative kilometers:")
print((df["km_driven"] < 0).sum())

print("Invalid owners:")
print((df["owners"] < 1).sum())
plt.figure(figsize=(10, 6))
sns.boxplot(data=df)
plt.title("Boxplot of Used Car Features")
plt.xticks(rotation=45)
plt.show()
# Car Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["car_age_years"], kde=True)
plt.title("Car Age Distribution")
plt.xlabel("Car Age (Years)")
plt.ylabel("Count")
plt.show()

# Kilometers vs Price
plt.figure(figsize=(8, 5))
sns.scatterplot(x="km_driven", y="price_lakh", data=df)
plt.title("Kilometers Driven vs Price")
plt.xlabel("Kilometers Driven")
plt.ylabel("Price (Lakh)")
plt.show()

# Car Age vs Price
plt.figure(figsize=(8, 5))
sns.scatterplot(x="car_age_years", y="price_lakh", data=df)
plt.title("Car Age vs Price")
plt.xlabel("Car Age (Years)")
plt.ylabel("Price (Lakh)")
plt.show()

# Engine CC vs Price
plt.figure(figsize=(8, 5))
sns.scatterplot(x="engine_cc", y="price_lakh", data=df)
plt.title("Engine CC vs Price")
plt.xlabel("Engine CC")
plt.ylabel("Price (Lakh)")
plt.show()
# Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()
# Data Cleaning

# Remove duplicate rows
df = df.drop_duplicates()

# Replace negative values with NaN
df.loc[df["car_age_years"] < 0, "car_age_years"] = np.nan
df.loc[df["km_driven"] < 0, "km_driven"] = np.nan

# Fill missing values with median
for column in ["car_age_years", "km_driven", "engine_cc", "owners"]:
    df[column] = df[column].fillna(df[column].median())

print("\nAfter Cleaning:")
print(df.isnull().sum())
print("Duplicate Rows:", df.duplicated().sum())
print("Rows and Columns:", df.shape)
# Save cleaned dataset
df.to_csv("cleaned_used_car_price.csv", index=False)

print("\nCleaned dataset saved successfully!")
# Final Insights

print("\n--- Final Insights ---")

print("Average Car Price:", round(df["price_lakh"].mean(), 2), "Lakh")
print("Average Car Age:", round(df["car_age_years"].mean(), 2), "Years")
print("Average KM Driven:", round(df["km_driven"].mean(), 2))
print("Average Engine CC:", round(df["engine_cc"].mean(), 2))

print("\nCorrelation with Price:")
print(df.corr()["price_lakh"].sort_values(ascending=False))
# Search cars by car age
car_age = float(input("\nEnter Car Age (Years): "))

result = df[df["car_age_years"] == car_age]

if result.empty:
    print("\nNo cars found for this car age.")
else:
    print(f"\nCars with {car_age:g} Years Age:")
    print("-------------------------------")
    print(result[
        ["car_age_years", "km_driven", "engine_cc", "owners", "price_lakh"]
    ].to_string(index=False))

