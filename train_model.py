import numpy as np
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Load ──────────────────────────────────────────────
df = pd.read_csv('uber.csv')
print(f"Loaded: {df.shape[0]:,} rows")

# ── Clean ─────────────────────────────────────────────
df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'], errors='coerce')
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

df = df[(df['fare_amount'] >= 1) & (df['fare_amount'] <= 500)]
df = df[
    df['pickup_longitude'].between(-75, -72) &
    df['pickup_latitude'].between(40, 42) &
    df['dropoff_longitude'].between(-75, -72) &
    df['dropoff_latitude'].between(40, 42)
]
df = df[(df['passenger_count'] >= 1) & (df['passenger_count'] <= 6)]

# ── Feature Engineering ───────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

df['distance_km'] = haversine(
    df['pickup_latitude'], df['pickup_longitude'],
    df['dropoff_latitude'], df['dropoff_longitude']
)
df = df[df['distance_km'] > 0.1]

df['hour']        = df['pickup_datetime'].dt.hour
df['day_of_week'] = df['pickup_datetime'].dt.dayofweek
df['month']       = df['pickup_datetime'].dt.month
df['year']        = df['pickup_datetime'].dt.year
df['is_weekend']  = (df['day_of_week'] >= 5).astype(int)

print(f"After cleaning: {df.shape[0]:,} rows")

# ── Train ─────────────────────────────────────────────
FEATURES = ['distance_km', 'passenger_count', 'hour', 'day_of_week', 'month', 'year', 'is_weekend']

X = df[FEATURES]
y = df['fare_amount']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
print("Training model... (1-2 minutes)")
model.fit(X_train, y_train)

preds = model.predict(X_test)
print(f"MAE  : ${mean_absolute_error(y_test, preds):.2f}")
print(f"RMSE : ${np.sqrt(mean_squared_error(y_test, preds)):.2f}")
print(f"R²   : {r2_score(y_test, preds):.4f}")

# ── Save ──────────────────────────────────────────────
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\n✅ model.pkl saved successfully!")
