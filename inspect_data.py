import gzip
import json
import pandas as pd
import numpy as np

print("Loading renttherunway_final_data.json.gz...")
data = []
with gzip.open("renttherunway_final_data.json.gz", "rt", encoding="utf-8") as f:
    for line in f:
        data.append(json.loads(line))

df = pd.DataFrame(data)
print("=" * 60)
print(f"Dataset shape: {df.shape[0]:,} rows, {df.shape[1]} columns")
print("=" * 60)

print("\n--- Column Names & Data Types ---")
print(df.dtypes)

print("\n--- First 3 Sample Records ---")
for i in range(min(3, len(df))):
    print(f"\nRecord {i+1}:")
    for k, v in df.iloc[i].items():
        print(f"  {k}: {repr(v)}")

print("\n" + "=" * 60)
print("--- Target ('fit') Category Distribution ---")
fit_counts = df["fit"].value_counts(dropna=False)
fit_pcts = df["fit"].value_counts(dropna=False, normalize=True) * 100
fit_dist = pd.DataFrame({"Count": fit_counts, "Percentage (%)": fit_pcts.round(2)})
print(fit_dist)

print("\n" + "=" * 60)
print("--- Missing Values Summary ---")
missing_count = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({
    "Missing Count": missing_count,
    "Missing (%)": missing_pct.round(2)
})
print(missing_df.sort_values(by="Missing Count", ascending=False))

print("\n" + "=" * 60)
print("--- Unique Values in Selected Columns ---")
for col in ["fit", "body type", "rented for", "category"]:
    if col in df.columns:
        print(f"\nTop 10 values in '{col}':")
        print(df[col].value_counts(dropna=False).head(10))
