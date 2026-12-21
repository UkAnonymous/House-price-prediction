
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="PriceWise",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 PriceWise - House Price Prediction")
st.write("Predict house prices using Machine Learning.")

# Load model
@st.cache_resource
def load_model():
    if not os.path.exists("price_model.joblib"):
        raise FileNotFoundError("price_model.joblib not found")
    return joblib.load("price_model.joblib")

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file is missing. Please add price_model.joblib.")
    st.stop()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

# Load dataset
@st.cache_data
def load_data():
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X, y, X_train, y_train

try:
    X, y, X_train, y_train = load_data()
except Exception as e:
    st.error(f"Could not load housing dataset: {e}")
    st.stop()

# Add Week 2 feature to training data
X_train = X_train.copy()
X_train["Bedroom_Ratio"] = (
    X_train["AveBedrms"] / X_train["AveRooms"]
)

# Get exact feature order from saved model
feature_names = list(model.feature_names_in_)

st.subheader("Enter House Details")

user_input = {}

# Create sliders using training data limits
for feature in X.columns:

    user_input[feature] = st.slider(
        feature,
        min_value=float(X_train[feature].min()),
        max_value=float(X_train[feature].max()),
        value=float(X_train[feature].median())
    )

# Input validation
if user_input["AveRooms"] <= 0:
    st.warning("Average rooms must be greater than zero.")
    st.stop()

if user_input["AveBedrms"] > user_input["AveRooms"]:
    st.warning(
        "Number of bedrooms cannot exceed the average number of rooms."
    )
    st.stop()

# Calculate Week 2 feature
user_input["Bedroom_Ratio"] = (
    user_input["AveBedrms"] / user_input["AveRooms"]
)

# Create one-row DataFrame
input_df = pd.DataFrame([user_input])

# Match exact training feature order
if set(feature_names) != set(input_df.columns):
    st.error("Input features do not match the saved model.")
    st.stop()

input_df = input_df[feature_names]

# Predict house price
prediction = float(model.predict(input_df)[0])

# Convert to dollars
predicted_price = prediction * 100000

st.subheader("Predicted House Price")

st.metric(
    label="Estimated House Price",
    value=f"${predicted_price:,.2f}"
)

# House price distribution
st.subheader("House Price Distribution")

fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(y * 100000, bins=40)

ax.axvline(
    predicted_price,
    linestyle="--",
    linewidth=2,
    label="Your Predicted Price"
)

ax.set_xlabel("House Price ($)")
ax.set_ylabel("Number of Houses")
ax.set_title("California House Price Distribution")
ax.legend()
st.pyplot(fig)
plt.close(fig)

st.caption(
    "Note: This prediction is an estimate based on the trained "
    "California Housing dataset."
)
