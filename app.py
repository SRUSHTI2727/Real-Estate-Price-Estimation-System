import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


@st.cache_resource
def load_model():

    # Read dataset
    df = pd.read_csv("cleaned_housing.csv")

    # Convert ocean_proximity to numeric columns
    df = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=True)

    # Features and Target
    X = df.drop("median_house_value", axis=1)
    y = df["median_house_value"]

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Train Model
    model = RandomForestRegressor(random_state=42)
    model.fit(X_train, y_train)

    return model

model = load_model()

st.set_page_config(page_title="House Price Prediction", page_icon="🏠")

st.title("🏠 House Price Prediction")
st.write("Enter the housing details below.")

# User Inputs
longitude = st.number_input("Longitude", value=-122.23)
latitude = st.number_input("Latitude", value=37.88)
housing_median_age = st.number_input("Housing Median Age", min_value=1)
total_rooms = st.number_input("Total Rooms", min_value=1)
total_bedrooms = st.number_input("Total Bedrooms", min_value=1)
population = st.number_input("Population", min_value=1)
households = st.number_input("Households", min_value=1)
median_income = st.number_input("Median Income", min_value=0.0)

ocean = st.selectbox(
    "Ocean Proximity",
    ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
)

# One-Hot Encoding
inland = 1 if ocean == "INLAND" else 0
island = 1 if ocean == "ISLAND" else 0
near_bay = 1 if ocean == "NEAR BAY" else 0
near_ocean = 1 if ocean == "NEAR OCEAN" else 0

# Predict Button
if st.button("Predict House Price"):

    data = pd.DataFrame([[
        longitude,
        latitude,
        housing_median_age,
        total_rooms,
        total_bedrooms,
        population,
        households,
        median_income,
        inland,
        island,
        near_bay,
        near_ocean
    ]], columns=[
        'longitude',
        'latitude',
        'housing_median_age',
        'total_rooms',
        'total_bedrooms',
        'population',
        'households',
        'median_income',
        'ocean_proximity_INLAND',
        'ocean_proximity_ISLAND',
        'ocean_proximity_NEAR BAY',
        'ocean_proximity_NEAR OCEAN'
    ])

    prediction = model.predict(data)

    st.success(f"Estimated House Price: ${prediction[0]:,.2f}")
