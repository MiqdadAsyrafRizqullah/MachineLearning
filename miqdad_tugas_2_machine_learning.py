# -*- coding: utf-8 -*-
"""
Miqdad - Tugas Machine Learning (Cleaned - XGBoost Only)
Aplikasi Web: Streamlit Deployment
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 1. LOAD DATA
df = pd.read_csv('diamonds.csv')

# 2. OUTLIER DETECTION & REMOVAL
# Sesuai riset Anda, outlier pada fitur-fitur ini perlu dibersihkan
numerical_cols = ['carat', 'depth', 'table', 'price', 'x', 'y', 'z']

def remove_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df_filtered = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]
    return df_filtered

diamond_df_cleaned = df.copy()
for col in numerical_cols:
    diamond_df_cleaned = remove_outliers_iqr(diamond_df_cleaned, col)

# 3. PREPROCESSING (One-Hot Encoding)
# Mengubah data teks menjadi angka agar bisa dibaca XGBoost
categorical_cols = ['cut', 'color', 'clarity']
diamond_df_encoded = pd.get_dummies(diamond_df_cleaned, columns=categorical_cols, drop_first=True)

# 4. DATA SPLITTING (90% Train / 10% Test - Skenario Akurasi Tertinggi)
X = diamond_df_encoded.drop('price', axis=1)
y = diamond_df_encoded['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# 5. MODEL TRAINING - XGBoost
print("--- Training XGBoost Model (Best Accuracy Scenario) ---")
xgb_model = XGBRegressor(random_state=42)
xgb_model.fit(X_train, y_train)

# 6. EVALUATION
y_pred = xgb_model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f"R-squared: {r2:.2f}")
print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")

# 7. SAVE ASSETS FOR WEB APP
# Menyimpan model agar bisa digunakan di app.py tanpa training ulang
joblib.dump(xgb_model, 'xgboost_diamonds_model.pkl')
joblib.dump(list(X.columns), 'model_columns.pkl')
print("\nSelesai! Model dan Metadata kolom berhasil disimpan.")