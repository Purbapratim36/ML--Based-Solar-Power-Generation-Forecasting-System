import pickle
import pandas as pd

# Load model
with open("models/solar_model.pkl", "rb") as f:
    model = pickle.load(f)

# Create input with proper column names
sample = pd.DataFrame([{
    "IRRADIATION": 800,
    "AMBIENT_TEMPERATURE": 32,
    "MODULE_TEMPERATURE": 40,
    "hour": 13
}])

# Predict
prediction = model.predict(sample)

print("Predicted Solar Power:", prediction[0])