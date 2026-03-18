import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocess import load_data
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

# Page config
st.set_page_config(
    page_title="Solar Power Model",
    page_icon="☀",
    layout="wide"
)

# Load trained model
with open("models/solar_model.pkl", "rb") as f:
    model = pickle.load(f)

# Header
st.markdown("# SOLAR POWER PREDICTION SYSTEM")
st.markdown("Machine Learning Model for Solar Generation Forecasting")

st.markdown("---")

# Input section
st.markdown("## INPUT PARAMETERS")

col1, col2, col3, col4 = st.columns(4)

irr = col1.slider("IRRADIATION", 0, 1200, 600)
temp = col2.slider("AMBIENT TEMP", 0, 50, 25)
module_temp = col3.slider("MODULE TEMP", 0, 70, 30)
hour = col4.slider("HOUR", 0, 23, 12)

input_data = pd.DataFrame([{
    "IRRADIATION": irr,
    "AMBIENT_TEMPERATURE": temp,
    "MODULE_TEMPERATURE": module_temp,
    "hour": hour
}])

st.markdown("---")

# Prediction
if st.button("RUN MODEL"):

    prediction = model.predict(input_data)[0]

    st.markdown("## MODEL OUTPUT")
    st.metric("PREDICTED SOLAR POWER", f"{prediction:.2f} kW")

st.markdown("---")

# Model evaluation
st.markdown("## MODEL ANALYSIS")

data = load_data()

features = ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "hour"]
target = "AC_POWER"

X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

y_pred = model.predict(X_test)

# Residuals
residuals = y_test - y_pred

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

st.markdown("### Model Performance Metrics")

m1, m2, m3 = st.columns(3)

m1.metric("R² Score", f"{r2:.4f}")
m2.metric("MAE", f"{mae:.2f}")
m3.metric("RMSE", f"{rmse:.2f}")

# Accuracy metrics
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

colA, colB = st.columns(2)

# Actual vs predicted
fig1, ax1 = plt.subplots()

ax1.scatter(y_test, y_pred, alpha=0.5)
ax1.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

ax1.set_title("ACTUAL VS PREDICTED")
ax1.set_xlabel("ACTUAL POWER")
ax1.set_ylabel("PREDICTED POWER")

colA.pyplot(fig1)

# Residual plot
fig2, ax2 = plt.subplots()

ax2.scatter(y_pred, residuals, alpha=0.5)
ax2.axhline(0, linestyle="--")

ax2.set_title("RESIDUAL ANALYSIS")
ax2.set_xlabel("PREDICTED POWER")
ax2.set_ylabel("RESIDUAL ERROR")

colB.pyplot(fig2)

colC, colD = st.columns(2)

# Error distribution
fig3, ax3 = plt.subplots()

ax3.hist(residuals, bins=40)

ax3.set_title("ERROR DISTRIBUTION")

colC.pyplot(fig3)

# Time-series comparison
fig4, ax4 = plt.subplots()

sample_size = 200

ax4.plot(y_test.values[:sample_size], label="ACTUAL")
ax4.plot(y_pred[:sample_size], label="PREDICTED")

ax4.set_title("TIME SERIES COMPARISON")
ax4.legend()

colD.pyplot(fig4)

st.markdown("---")

st.markdown("MODEL: XGBOOST / RANDOM FOREST REGRESSION")
st.markdown("DATASET: SOLAR PLANT GENERATION DATA")