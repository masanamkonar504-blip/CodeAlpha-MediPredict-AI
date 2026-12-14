
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MediPredict AI",
    page_icon="🏥",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"


# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
h1 {
    color: #183b66;
}
h2, h3 {
    color: #24527a;
}
.stButton > button {
    background-color: #1769aa;
    color: white;
    border-radius: 10px;
    height: 45px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL AND METADATA
# --------------------------------------------------

@st.cache_resource
def load_disease_model(disease):
    folder = MODEL_DIR / disease

    model_path = folder / "model.joblib"
    metadata_path = folder / "metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata not found: {metadata_path}"
        )

    model = joblib.load(model_path)

    with open(metadata_path, "r") as file:
        metadata = json.load(file)

    return model, metadata


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🏥 MediPredict AI")

st.subheader(
    "Disease Prediction System Using Machine Learning"
)

st.write(
    "An educational machine learning application "
    "using trained models for three disease datasets."
)

st.info(
    "⚕️ This application is for educational purposes only. "
    "It is not a medical diagnosis or a substitute for "
    "professional medical advice."
)

st.divider()


# --------------------------------------------------
# DISEASE SELECTION
# --------------------------------------------------

disease_options = {
    "Heart Disease": "heart_disease",
    "Diabetes": "diabetes",
    "Breast Cancer": "breast_cancer"
}

selected_disease = st.selectbox(
    "🩺 Select a disease prediction model",
    list(disease_options.keys())
)

disease_key = disease_options[selected_disease]


# --------------------------------------------------
# LOAD SELECTED MODEL
# --------------------------------------------------

try:
    model, metadata = load_disease_model(disease_key)

except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()


st.markdown(f"### {selected_disease} Prediction")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Best Algorithm",
        metadata.get("best_algorithm", "Not available")
    )

with col2:
    score = metadata.get("best_f1_score")

    if score is not None:
        st.metric("Model F1 Score", f"{score:.2%}")
    else:
        st.metric("Model F1 Score", "Not available")


st.write("Enter the available patient information below.")

features = metadata.get("features", [])

if not features:
    st.error("No input features were found in the metadata.")
    st.stop()


# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

input_values = {}

with st.form("prediction_form"):

    st.markdown("#### Patient Information")

    columns = st.columns(2)

    for index, feature in enumerate(features):

        name = feature["name"]
        label = name.replace("_", " ").title()

        default = feature.get("default")
        feature_type = feature.get("type", "numeric")

        with columns[index % 2]:

            if feature_type == "categorical":

                categories = feature.get("categories", [])

                if not categories:
                    st.error(f"No categories found for {label}")
                    st.stop()

                if default not in categories:
                    default = categories[0]

                input_values[name] = st.selectbox(
                    label,
                    categories,
                    index=categories.index(default),
                    key=f"{disease_key}_{name}"
                )

            else:

                minimum = float(feature["minimum"])
                maximum = float(feature["maximum"])
                default = float(default)

                default = max(minimum, min(maximum, default))

                is_integer = (
                    minimum.is_integer()
                    and maximum.is_integer()
                    and default.is_integer()
                )

                step = 1.0 if is_integer else 0.01

                input_values[name] = st.number_input(
                    label,
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=step,
                    key=f"{disease_key}_{name}"
                )

    submitted = st.form_submit_button(
        "🔍 Predict",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submitted:

    try:

        input_df = pd.DataFrame(
            [input_values],
            columns=[feature["name"] for feature in features]
        )

        prediction = int(model.predict(input_df)[0])

        st.divider()
        st.markdown("## Prediction Result")

        if prediction == 1:

            st.warning(
                "The model predicted the positive class. "
                "Please consult a qualified healthcare professional "
                "for proper evaluation."
            )

        else:

            st.success(
                "The model predicted the negative class. "
                "This does not rule out the possibility of disease."
            )

        # Show model probability if available
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]
            classes = list(model.classes_)

            if 1 in classes:
                positive_index = classes.index(1)
                probability = float(probabilities[positive_index])

                st.metric(
                    "Model-estimated positive-class probability",
                    f"{probability:.2%}"
                )

        st.caption(
            "This is a machine learning prediction, not a "
            "clinically validated risk assessment."
        )

        with st.expander("View submitted patient information"):
            st.dataframe(input_df, use_container_width=True)

    except Exception as error:

        st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "MediPredict AI | Educational Machine Learning Project"
)
