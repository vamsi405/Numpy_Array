import streamlit as st
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = "model.pkl"

# ---------------------------
# Create Sample Dataset (NumPy)
# ---------------------------
# Features:
# [area, bedrooms, bathrooms, age]

X = np.array([
    [1200, 2, 1, 10],
    [1500, 3, 2, 5],
    [1800, 3, 2, 8],
    [2000, 4, 3, 3],
    [2200, 4, 3, 2],
    [2500, 5, 4, 1],
    [900, 1, 1, 20],
    [1100, 2, 1, 15],
    [1400, 3, 2, 7],
    [1700, 3, 2, 6],
    [2100, 4, 3, 4],
    [2600, 5, 4, 2],
    [1300, 2, 1, 12],
    [1600, 3, 2, 9],
    [1900, 4, 3, 5]
])

# Target: price
y = np.array([
    180000, 250000, 275000, 350000, 380000,
    450000, 120000, 160000, 230000, 260000,
    340000, 470000, 190000, 240000, 310000
])

# ---------------------------
# Train Model if not exists
# ---------------------------
@st.cache_resource
def train_model():
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    pipeline.fit(X_train, y_train)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)

    return pipeline


if not os.path.exists(MODEL_PATH):
    model = train_model()
else:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)


# ---------------------------
# Streamlit UI
# ---------------------------

st.title("🏠 House Price Prediction (NumPy Dataset)")

st.write("Enter house details:")

area = st.number_input("Area (sq ft)", min_value=500)
bedrooms = st.number_input("Bedrooms", min_value=1)
bathrooms = st.number_input("Bathrooms", min_value=1)
age = st.number_input("Age of House (years)", min_value=0)

if st.button("Predict Price"):
    features = np.array([[area, bedrooms, bathrooms, age]])
    prediction = model.predict(features)
    st.success(f"Predicted Price: ${prediction[0]:,.2f}")
