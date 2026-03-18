import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

from xgboost import XGBRegressor

from preprocess import load_data

# Load data
data = load_data()

# Features and target
features = ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "hour"]
target = "AC_POWER"

X = data[features]
y = data[target]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# XGBoost model
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("🔍 Model Performance (XGBoost)")
print("R2 Score:", r2)
print("Mean Absolute Error:", mae)

# Save model
with open("models/solar_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ XGBoost model trained and saved successfully")