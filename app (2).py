
import streamlit as st
import pandas as pd
import joblib

# Load saved model
bundle = joblib.load("model.pkl")

model = bundle["model"]
model_name = bundle["model_name"]
feature_names = bundle["feature_names"]
target_names = bundle["target_names"]

feature_min = bundle["feature_min"]
feature_max = bundle["feature_max"]
feature_median = bundle["feature_median"]

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Breast Cancer Prediction Dashboard")

st.write(
    "Week 8 Capstone - Interactive Machine Learning Prediction"
)

st.info(
    "This application is an educational machine learning "
    "demonstration and is not a medical diagnosis tool."
)

st.write("Model used:", model_name)

st.subheader("Enter Feature Values")

input_values = {}

# Create input fields
for feature in feature_names:

    minimum = float(feature_min[feature])
    maximum = float(feature_max[feature])
    default = float(feature_median[feature])

    input_values[feature] = st.number_input(
        label=feature,
        min_value=minimum,
        max_value=maximum,
        value=default,
        format="%.4f"
    )

if st.button("Predict", type="primary"):

    input_df = pd.DataFrame(
        [input_values],
        columns=feature_names
    )

    prediction = model.predict(input_df)[0]

    predicted_class = target_names[prediction]

    st.success(
        f"Predicted Class: {predicted_class.upper()}"
    )

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_df)[0]

        probability_df = pd.DataFrame({
            "Class": target_names,
            "Probability (%)": probabilities * 100
        })

        st.subheader("Prediction Probability")

        st.dataframe(
            probability_df,
            use_container_width=True
        )

        st.bar_chart(
            probability_df.set_index("Class")
        )

st.divider()

st.caption(
    "GetIntern.in | Week 8 ML Capstone"
)
