import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st

REFERENCE_YEAR = 2026   # must match prep.py
MODEL_PATH = os.path.join(os.path.dirname(__file__), "superkart_sales_model_v1.joblib")
FEATURES = [
    "Product_Weight", "Product_Sugar_Content", "Product_Allocated_Area", "Product_Type",
    "Product_MRP", "Store_Size", "Store_Location_City_Type", "Store_Type", "Store_Age",
]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def prepare(df):
    """Apply the same cleaning and feature engineering as prep.py."""
    df = df.copy()
    df["Product_Sugar_Content"] = df["Product_Sugar_Content"].replace("reg", "Regular")
    df["Store_Age"] = REFERENCE_YEAR - df["Store_Establishment_Year"]
    return df[FEATURES]


def predict(df):
    return np.maximum(0, load_model().predict(prepare(df)))   # sales cannot be negative


st.set_page_config(page_title="SuperKart Sales Forecast")
st.title("SuperKart Sales Forecast")
st.write("Forecast the total sales revenue of a product in a SuperKart store.")

if not os.path.exists(MODEL_PATH):
    st.error("The trained model was not found. Run the GitHub Actions pipeline first; "
             "it commits the model next to this app.")
    st.stop()

tab_single, tab_batch = st.tabs(["Online prediction", "Batch prediction"])

with tab_single:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Product")
        product_weight = st.number_input("Product Weight", min_value=4.0, max_value=22.0, value=12.66, step=0.01)
        product_sugar_content = st.selectbox("Product Sugar Content", ["Low Sugar", "Regular", "No Sugar"])
        product_allocated_area = st.number_input("Product Allocated Area", min_value=0.004, max_value=0.298,
                                                 value=0.027, step=0.001, format="%.3f")
        product_type = st.selectbox("Product Type", [
            "Frozen Foods", "Dairy", "Canned", "Baking Goods", "Health and Hygiene",
            "Snack Foods", "Meat", "Household", "Hard Drinks", "Fruits and Vegetables",
            "Breads", "Soft Drinks", "Breakfast", "Others", "Starchy Foods", "Seafood",
        ])
        product_mrp = st.number_input("Product MRP", min_value=31.0, max_value=266.0, value=117.08, step=0.01)
    with col2:
        st.subheader("Store")
        store_establishment_year = st.number_input("Store Establishment Year", min_value=1987,
                                                   max_value=REFERENCE_YEAR, value=2009, step=1)
        store_size = st.selectbox("Store Size", ["Medium", "High", "Small"])
        store_location_city_type = st.selectbox("Store Location City Type", ["Tier 1", "Tier 2", "Tier 3"])
        store_type = st.selectbox("Store Type", ["Supermarket Type1", "Supermarket Type2",
                                                 "Departmental Store", "Food Mart"])

    input_data = pd.DataFrame([{
        "Product_Weight": product_weight,
        "Product_Sugar_Content": product_sugar_content,
        "Product_Allocated_Area": product_allocated_area,
        "Product_Type": product_type,
        "Product_MRP": product_mrp,
        "Store_Establishment_Year": store_establishment_year,
        "Store_Size": store_size,
        "Store_Location_City_Type": store_location_city_type,
        "Store_Type": store_type,
    }])

    if st.button("Predict Sales", type="primary"):
        prediction = predict(input_data)[0]
        st.subheader("Prediction Result")
        st.success(f"Forecast Product Store Sales Total: **${prediction:,.2f}**")

with tab_batch:
    uploaded = st.file_uploader("Upload a CSV with the same columns as superkart.csv", type=["csv"])
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        required = [c for c in FEATURES if c != "Store_Age"] + ["Store_Establishment_Year"]
        missing = [c for c in required if c not in batch.columns]
        if missing:
            st.error(f"The file is missing these columns: {missing}")
        elif st.button("Predict Batch", type="primary"):
            batch["Predicted_Sales"] = predict(batch).round(2)
            st.dataframe(batch)
            st.download_button("Download predictions", batch.to_csv(index=False),
                               file_name="superkart_predictions.csv", mime="text/csv")
