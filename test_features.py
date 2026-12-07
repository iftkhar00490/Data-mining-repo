import gzip
import json
import re
import pandas as pd
import numpy as np

print("Loading dataset...")
data = []
with gzip.open("renttherunway_final_data.json.gz", "rt", encoding="utf-8") as f:
    for line in f:
        data.append(json.loads(line))

df = pd.DataFrame(data)

def parse_height(h):
    if pd.isna(h):
        return np.nan
    match = re.match(r"(\d+)'\s*(\d+)\"?", str(h))
    if match:
        feet = int(match.group(1))
        inches = int(match.group(2))
        return feet * 12 + inches
    return np.nan

def parse_weight(w):
    if pd.isna(w):
        return np.nan
    match = re.match(r"(\d+)lbs", str(w))
    if match:
        return float(match.group(1))
    return np.nan

def parse_bust(b):
    if pd.isna(b):
        return np.nan, np.nan
    match = re.match(r"(\d+)([a-zA-Z]+)", str(b))
    if match:
        band = float(match.group(1))
        cup = match.group(2).lower()
        return band, cup
    return np.nan, np.nan

df['height_in'] = df['height'].apply(parse_height)
df['weight_lbs'] = df['weight'].apply(parse_weight)
bust_parsed = df['bust size'].apply(parse_bust)
df['bust_band'] = [p[0] for p in bust_parsed]
df['bust_cup'] = [p[1] for p in bust_parsed]
df['age_clean'] = pd.to_numeric(df['age'], errors='coerce')
# Remove extreme age outliers (e.g., > 100 or < 14) for inspection
df.loc[(df['age_clean'] < 14) | (df['age_clean'] > 95), 'age_clean'] = np.nan

print("--- Parsed Numerical Summaries ---")
print(df[['height_in', 'weight_lbs', 'bust_band', 'size', 'age_clean']].describe())

# Interaction Features
# 1. BMI = (weight in lbs * 703) / (height in inches)^2
df['bmi'] = (df['weight_lbs'] * 703.0) / (df['height_in'] ** 2)

# 2. Size-to-BMI Ratio (Garment size relative to body volume/mass)
df['size_to_bmi'] = df['size'] / (df['bmi'] + 1e-5)

# 3. Size-to-Height Ratio
df['size_to_height'] = df['size'] / (df['height_in'] + 1e-5)

# 4. Bust-to-Size Ratio
df['bust_to_size'] = df['bust_band'] / (df['size'] + 1.0)

# 5. Ponderal Index = height / cbrt(weight)
df['ponderal_index'] = df['height_in'] / (np.cbrt(df['weight_lbs']) + 1e-5)

print("\n--- Interaction Features Summaries ---")
print(df[['bmi', 'size_to_bmi', 'size_to_height', 'bust_to_size', 'ponderal_index']].describe())

# Check correlations with fit labels (encoded as 0: small, 1: fit, 2: large)
print("\n--- Mean Interaction Metrics by Fit Category ---")
clean_subset = df.dropna(subset=['height_in', 'weight_lbs', 'size', 'bmi', 'bust_band'])
print(clean_subset.groupby('fit')[['bmi', 'size_to_bmi', 'size_to_height', 'bust_to_size', 'ponderal_index', 'size', 'weight_lbs', 'height_in']].mean())
