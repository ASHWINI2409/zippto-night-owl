import pandas as pd

orders = pd.read_csv("orders.csv")

print("Total rows:", len(orders))

print("\nColumns:")
print(orders.columns.tolist())

print("\nFirst 5 rows:")
print(orders.head())

print("\nMissing values:")
print(orders.isnull().sum())

print("\nDuplicate rows:")
print(orders.duplicated().sum())

print("\nOrder status:")
print(orders["status"].value_counts())

print("\nCity names:")
print(orders["city"].value_counts())

print("\nSource systems:")
print(orders["source_system"].value_counts())