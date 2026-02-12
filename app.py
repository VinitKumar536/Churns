import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle

# ===============================
# Load Model & Preprocessing Objects
# ===============================

model = tf.keras.models.load_model("churn_model.keras")

with open("label_encoder_gender.pkl", "rb") as f:
    label_encoder_gender = pickle.load(f)

with open("onehot_encoder_geo.pkl", "rb") as f:
    onehot_encoder_geo = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# ===============================
# Streamlit UI
# ===============================

st.title("Customer Churn Prediction")

geography = st.selectbox("Geography", onehot_encoder_geo.categories_[0])
gender = st.selectbox("Gender", label_encoder_gender.classes_)
age = st.slider("Age", 18, 92)
balance = st.number_input("Balance", min_value=0.0)
credit_score = st.number_input("Credit Score", min_value=0.0)
estimated_salary = st.number_input("Estimated Salary", min_value=0.0)
tenure = st.slider("Tenure", 0, 10)
num_of_products = st.slider("Number of Products", 1, 4)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])

# ===============================
# Prepare Input Data
# ===============================

input_data = pd.DataFrame({
    "CreditScore": [credit_score],
    "Gender": [label_encoder_gender.transform([gender])[0]],
    "Age": [age],
    "Tenure": [tenure],
    "Balance": [balance],
    "NumOfProducts": [num_of_products],
    "HasCrCard": [has_cr_card],
    "IsActiveMember": [is_active_member],
    "EstimatedSalary": [estimated_salary]
})

# One-hot encode Geography
geo_encoded = onehot_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(["Geography"])
)

# Combine features
input_data = pd.concat([input_data.reset_index(drop=True),
                        geo_encoded_df], axis=1)

# ===============================
# Ensure Column Order Matches Training
# ===============================

expected_columns = scaler.feature_names_in_
input_data = input_data[expected_columns]

# Scale
input_data_scaled = scaler.transform(input_data)

# ===============================
# Predict
# ===============================

prediction = model.predict(input_data_scaled)
probability = prediction[0][0]

st.write(f"Churn Probability: {probability:.2f}")

if probability > 0.5:
    st.error("Customer is likely to churn.")
else:
    st.success("Customer is not likely to churn.")
