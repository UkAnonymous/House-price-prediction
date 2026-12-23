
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


# --------------------------------
# Sidebar - House Details
# --------------------------------

st.sidebar.header("🏠 House Details")

st.sidebar.write(
    "Adjust the values below to predict a house price."
)

user_input = {}

for feature in X.columns:

    user_input[feature] = st.sidebar.slider(
        label=feature,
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


# --------------------------------
# What-if Explorer
# --------------------------------

st.subheader("🔍 What-if Price Explorer")

st.write(
    "Explore how changing one house feature affects "
    "the predicted house price while keeping other "
    "features constant."
)

# Select feature
selected_feature = st.selectbox(
    "Choose a feature to explore:",
    options=list(X.columns),
    index=list(X.columns).index("MedInc")
)

# Generate 30 values between minimum and maximum
feature_values = np.linspace(
    X_train[selected_feature].min(),
    X_train[selected_feature].max(),
    30
)

# Create 30 copies of current user inputs
what_if_df = pd.DataFrame(
    [user_input.copy() for _ in range(30)]
)

# Change only the selected feature
what_if_df[selected_feature] = feature_values

# Recalculate engineered feature
what_if_df["Bedroom_Ratio"] = (
    what_if_df["AveBedrms"] / what_if_df["AveRooms"]
)

# Match model feature order
what_if_df = what_if_df[feature_names]

# Predict all 30 prices together
what_if_predictions = model.predict(what_if_df) * 100000

# Plot what-if results
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    feature_values,
    what_if_predictions,
    marker="o",
    label="Predicted Price"
)

# Mark current input value
ax.axvline(
    user_input[selected_feature],
    linestyle="--",
    linewidth=2,
    label="Current Feature Value"
)

ax.scatter(
    user_input[selected_feature],
    predicted_price,
    color="red",
    s=100,
    zorder=5,
    label="Current Prediction"
)

ax.set_xlabel(selected_feature)
ax.set_ylabel("Predicted House Price ($)")
ax.set_title(f"What-if Analysis: {selected_feature} vs House Price")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)



# --------------------------------
# California Housing Map
# --------------------------------

st.subheader("🗺️ California Housing Map")

st.write(
    "Explore the geographical distribution of "
    "2,000 housing observations across California."
)

# Select a random sample of 2,000 houses
map_data = X.sample(
    n=2000,
    random_state=42
)[["Latitude", "Longitude"]].copy()

# Rename columns as required by Streamlit
map_data = map_data.rename(
    columns={
        "Latitude": "latitude",
        "Longitude": "longitude"
    }
)

# Display map
st.map(
    map_data,
    latitude="latitude",
    longitude="longitude",
    size=10
)

st.caption(
    "Map displays a sample of 2,000 observations "
    "from the California Housing dataset."
)

# --------------------------------
# What Drives House Prices?
# --------------------------------

st.subheader("📊 What Drives House Prices?")

st.write(
    "The following chart shows how much each feature "
    "contributes to the Random Forest model's predictions."
)

# Get feature importance from trained model
if hasattr(model, "feature_importances_"):

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    })

    # Sort features by importance
    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=True
    )

    # Plot feature importance
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    ax.set_xlabel("Feature Importance")
    ax.set_ylabel("Features")
    ax.set_title("Random Forest Feature Importance")

    st.pyplot(fig)
    plt.close(fig)

    # Display top three features
    top_features = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).head(3)

    st.write("### Top 3 Important Features")

    for _, row in top_features.iterrows():

        st.write(
            f"**{row['Feature']}**: "
            f"{row['Importance']:.2%} importance"
        )

    st.info(
        "Feature importance indicates how useful a feature "
        "was to the Random Forest model. It does not prove "
        "that the feature causes house prices to change."
    )

else:

    st.warning(
        "Feature importance is not available for this model."
    )


# --------------------------------
# What-if Findings
# --------------------------------

st.subheader("💡 Understanding the What-if Results")

st.write(
    "The what-if explorer changes one feature at a time "
    "while keeping the other house details constant. "
    "The results show how the trained model responds "
    "to different input values."
)

st.write(
    "Random Forest predictions may form step-shaped lines "
    "because the model combines predictions from multiple "
    "decision trees."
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

st.divider()

st.caption(
    "Dataset: California Housing Dataset based on 1990 U.S. Census data."
)

st.caption(
    "Note: Predictions are estimates generated by a trained "
    "Machine Learning model and are not actual property valuations."
)
