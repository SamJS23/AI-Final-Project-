import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib # Used to save Random Forest models
import os

# --- PATH FIX ---
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_filename = os.path.join(script_dir, "klcc_parking_data_availability.csv")
# Note: We change the extension to .pkl for Random Forest
model_filename = os.path.join(script_dir, "parking_model.pkl")

# ==========================================
# 1. PREPARE THE DATA (Availability Logic)
# ==========================================

fake_holidays = [
    "2016-01-01", "2016-02-08", "2016-05-01", "2016-08-31", "2016-12-25"
]

if not os.path.exists(csv_filename):
    print(f"Creating availability dataset at: {csv_filename}...")
    
    timestamps = pd.date_range(start='2016-01-01', periods=2000, freq='H')
    df = pd.DataFrame({'timestamp': timestamps})
    
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek 
    df['date_str'] = df['timestamp'].dt.strftime('%Y-%m-%d')
    df['is_holiday'] = df['date_str'].isin(fake_holidays).astype(int)

    # --- LOGIC: CALCULATE AVAILABLE SPACES ---
    TOTAL_CAPACITY = 3000 

    base_demand = np.random.randint(50, 200, size=len(df))
    # Rush Hour: Lots of cars entering
    hour_demand = df['hour'].apply(lambda h: 2500 if 10 <= h <= 14 else 0)
    # Weekend: Fewer cars
    weekend_factor = df['day_of_week'].apply(lambda d: 0.3 if d >= 5 else 1.0)
    # Holiday: Fewer cars
    holiday_factor = df['is_holiday'].apply(lambda h: 0.2 if h == 1 else 1.0)

    cars_inside = (base_demand + hour_demand) * weekend_factor * holiday_factor
    
    # Target: Available Spaces
    df['available_spaces'] = TOTAL_CAPACITY - cars_inside
    df['available_spaces'] = df['available_spaces'].clip(lower=0)
    df['occupancy'] = df['available_spaces'].astype(int) 
    
    df.to_csv(csv_filename, index=False)

print("Loading data...")
df = pd.read_csv(csv_filename)

features = ['hour', 'day_of_week', 'is_holiday']
X = df[features]
y = df['occupancy']

print(f"Training on features: {features}")
print("Target: AVAILABLE SPACES (Random Forest)")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 2. TRAIN THE BRAIN (Random Forest)
# ==========================================
print("Building the Random Forest model...")

# n_estimators=100 means we create 100 decision trees
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ==========================================
# 3. SAVE THE BRAIN
# ==========================================
joblib.dump(model, model_filename)
print(f"\nSUCCESS! Random Forest Model saved to: {model_filename}")
print("Please update your dashboard code to use the new .pkl file.")