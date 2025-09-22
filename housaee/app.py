import streamlit as st
import pandas as pd
import joblib

# Load model + features
model = joblib.load("house_price_model.pkl")
model_features = joblib.load("model_features.pkl")

st.title("🏠 House Price Prediction App")

# Numeric inputs
area = st.number_input("Area (sq ft)", 500, 10000, 2000)
bedrooms = st.slider("Bedrooms", 1, 10, 3)
bathrooms = st.slider("Bathrooms", 1, 5, 2)
stories = st.slider("Stories", 1, 4, 2)
parking = st.slider("Parking Spaces", 0, 5, 1)

# Categorical inputs
mainroad = st.selectbox("Near Main Road?", ["yes", "no"])
guestroom = st.selectbox("Guest Room?", ["yes", "no"])
basement = st.selectbox("Basement?", ["yes", "no"])
hotwaterheating = st.selectbox("Hot Water Heating?", ["yes", "no"])
airconditioning = st.selectbox("Air Conditioning?", ["yes", "no"])
prefarea = st.selectbox("Preferred Area?", ["yes", "no"])
furnishingstatus = st.selectbox("Furnishing Status", ["furnished", "semi-furnished", "unfurnished"])

# Create input dataframe
input_dict = {
    "area": area,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "stories": stories,
    "parking": parking,
    "mainroad": mainroad,
    "guestroom": guestroom,
    "basement": basement,
    "hotwaterheating": hotwaterheating,
    "airconditioning": airconditioning,
    "prefarea": prefarea,
    "furnishingstatus": furnishingstatus
}

input_df = pd.DataFrame([input_dict])

# One-hot encode categorical features
input_encoded = pd.get_dummies(input_df, drop_first=True)

# Align columns with training features
input_encoded = input_encoded.reindex(columns=model_features, fill_value=0)

# Predict
if st.button("Predict Price"):
    prediction = model.predict(input_encoded)[0]
    st.success(f"💰 Estimated House Price: ₹{prediction:,.2f}")
