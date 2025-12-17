import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

# Libraries for Neural Network
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Libraries for Random Forest
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# --- SETUP ---
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_filename = os.path.join(script_dir, "klcc_parking_data_availability.csv")

# 1. LOAD DATA
if not os.path.exists(csv_filename):
    print("Error: CSV file not found! Run 'train_ai_model.py' first to generate data.")
    exit()

print("Loading dataset...")
df = pd.read_csv(csv_filename)
X = df[['hour', 'day_of_week', 'is_holiday']]
y = df['occupancy']

# Split data (Same split for both models for fair comparison)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# MODEL A: The Neural Network (Current)
# ==========================================
print("\n--- Training Model A: Neural Network ---")
nn_model = Sequential([
    Dense(64, activation='relu', input_shape=(3,)),
    Dense(64, activation='relu'),
    Dense(1)
])
nn_model.compile(optimizer='adam', loss='mse')
nn_model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)

# Evaluate NN
nn_preds = nn_model.predict(X_test, verbose=0)
nn_mse = mean_squared_error(y_test, nn_preds)
nn_r2 = r2_score(y_test, nn_preds)
print(f"Neural Network MSE: {int(nn_mse)}")
print(f"Neural Network Accuracy (R2): {nn_r2:.4f}")

# ==========================================
# MODEL B: Random Forest (The Challenger)
# ==========================================
print("\n--- Training Model B: Random Forest ---")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Evaluate RF
rf_preds = rf_model.predict(X_test)
rf_mse = mean_squared_error(y_test, rf_preds)
rf_r2 = r2_score(y_test, rf_preds)
print(f"Random Forest MSE: {int(rf_mse)}")
print(f"Random Forest Accuracy (R2): {rf_r2:.4f}")

# ==========================================
# 3. THE VERDICT
# ==========================================
print("\n" + "="*30)
print("FINAL COMPARISON")
print("="*30)
if rf_r2 > nn_r2:
    print(f"WINNER: Random Forest is more accurate by {((rf_r2 - nn_r2)*100):.2f}%")
else:
    print(f"WINNER: Neural Network is more accurate by {((nn_r2 - rf_r2)*100):.2f}%")

print("\nInterpretation for Lecturer:")
print("- Neural Networks (NN) are good at smooth curves.")
print("- Random Forests (RF) are good at strict rules (like 'If Saturday, drop traffic').")
print("- Since our data has strict logic rules, RF often performs very well.")