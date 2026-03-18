import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocess import load_data
from sklearn.model_selection import train_test_split

# Page config
st.set_page_config(page_title="Solar Power Predictor", page_icon="☀️", layout="wide")

# Load model
with open("models/solar_model.pkl", "rb") as f:
    model = pickle.load(f)

# Title
st.title("☀️ AI Solar Power Generation Predictor")

st.markdown(
"""
Predict solar power output using environmental parameters.
Use the sliders and click **Predict Power**.
"""
)

# Sidebar inputs
st.sidebar.header("Input Parameters")

irr = st.sidebar.slider("Solar Irradiation (W/m²)", 0, 1200, 600)
temp = st.sidebar.slider("Ambient Temperature (°C)", 0, 50, 25)
module_temp = st.sidebar.slider("Module Temperature (°C)", 0, 70, 30)
hour = st.sidebar.slider("Hour of Day", 0, 23, 12)

# Input dataframe
input_data = pd.DataFrame([{
    "IRRADIATION": irr,
    "AMBIENT_TEMPERATURE": temp,
    "MODULE_TEMPERATURE": module_temp,
    "hour": hour
}])

# Prediction section
if st.button("🔮 Predict Power"):

    prediction = model.predict(input_data)[0]

    st.metric("Predicted Solar Power", f"{prediction:.2f} kW")

# Divider
st.markdown("---")

st.header("Model Evaluation")

# Load dataset
data = load_data()

features = ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "hour"]
target = "AC_POWER"

X = data[features]
y = data[target]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Predictions
y_pred = model.predict(X_test)

# Residuals
residuals = y_test - y_pred

col1, col2 = st.columns(2)

# 1. Actual vs Predicted
fig1, ax1 = plt.subplots()

ax1.scatter(y_test, y_pred, alpha=0.5)
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle="--")
ax1.set_title("Actual vs Predicted")
ax1.set_xlabel("Actual Power")
ax1.set_ylabel("Predicted Power")

col1.pyplot(fig1)

# 2. Residual Plot
fig2, ax2 = plt.subplots()

ax2.scatter(y_pred, residuals, alpha=0.5)
ax2.axhline(0, linestyle="--")
ax2.set_title("Residual Plot")
ax2.set_xlabel("Predicted Power")
ax2.set_ylabel("Residuals")

col2.pyplot(fig2)

col3, col4 = st.columns(2)

# 3. Error Distribution
fig3, ax3 = plt.subplots()

ax3.hist(residuals, bins=40)
ax3.set_title("Prediction Error Distribution")

col3.pyplot(fig3)

# 4. Time-series comparison
fig4, ax4 = plt.subplots()

sample_size = 200
ax4.plot(y_test.values[:sample_size], label="Actual")
ax4.plot(y_pred[:sample_size], label="Predicted")
ax4.set_title("Actual vs Predicted (Time Series)")
ax4.legend()

col4.pyplot(fig4)

# Footer
st.markdown("---")

st.write(
"""
This dashboard demonstrates a machine learning model for solar power prediction.

Evaluation includes:
- Actual vs Predicted comparison
- Residual analysis
- Error distribution
- Time-series behavior
"""
)