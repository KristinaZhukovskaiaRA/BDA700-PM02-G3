# BDA700 - Health Analytics
# Project Milestone 2 - Heart Disease Classification App

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# Model path and input features

MODEL_PATH = Path(__file__).resolve().parent / "classification_model.joblib"

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak",
    "slope", "ca", "thal"
]


# Categorical feature mappings
# Based on the original Cleveland Heart Disease dataset

SEX = {
    0: "Female",
    1: "Male"
}

CHEST_PAIN = {
    1: "Typical angina",
    2: "Atypical angina",
    3: "Non-anginal pain",
    4: "Asymptomatic"
}

ECG = {
    0: "Normal",
    1: "ST-T wave abnormality",
    2: "Left ventricular hypertrophy (probable or definite)"
}

ST_SLOPE = {
    1: "Upsloping",
    2: "Flat",
    3: "Downsloping"
}

THAL = {
    3: "Normal",
    6: "Fixed defect",
    7: "Reversible defect",
    None: "Unknown / not available"
}

VESSELS = {
    0: "0",
    1: "1",
    2: "2",
    3: "3",
    None: "Unknown / not available"
}

YES_NO = {
    0: "No",
    1: "Yes"
}


# Load the trained model

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# Generate classification prediction and probabilities

def predict_patient(model, values):

    # Convert user inputs into the expected DataFrame format
    patient = pd.DataFrame(
        [values],
        columns=FEATURES,
        dtype=float
    )

    # Generate predicted class
    prediction = int(model.predict(patient)[0])

    # Generate probabilities for both classes
    probabilities = dict(zip(
        model.classes_,
        model.predict_proba(patient)[0]
    ))

    return (
        prediction,
        float(probabilities[0]),
        float(probabilities[1])
    )


# Main Streamlit application

def main():

    # Page configuration
    st.set_page_config(
        page_title="Heart Disease Classification",
        page_icon="🫀",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Application title and description
    st.title("Heart Disease Classification")

    st.caption(
        "BDA700 · Health Analytics · Project Milestone 2"
    )

    st.write(
        "Explore how a trained machine learning model classifies "
        "the presence or absence of heart disease using 13 "
        "features from the Cleveland dataset."
    )

    # Medical disclaimer
    st.warning(
        "Educational demonstration only. This application is not "
        "a medical device, diagnostic tool, or substitute for "
        "professional medical advice. Use example data rather "
        "than personal health information."
    )


    # Load and validate the trained model

    try:
        model = load_model()

        if (
            list(model.feature_names_in_) != FEATURES
            or set(model.classes_) != {0, 1}
        ):
            raise ValueError(
                "Unexpected model feature names or target classes."
            )

    except Exception as exc:

        st.error(
            "The trained model could not be loaded. "
            "Check that the model file and the required "
            "package versions are available."
        )

        st.caption(
            f"Technical detail: {type(exc).__name__}: {exc}"
        )

        st.stop()


    # Sidebar: project information and model performance

    with st.sidebar:

        st.header("About this project")

        st.write("**Dataset:** UCI Cleveland Heart Disease")
        st.write("**Model:** Random Forest (100 trees)")

        st.caption(
            "303 records · 13 features · 80/20 stratified split"
        )

        st.divider()

        st.subheader("Model performance")

        # Retrieve evaluation metrics from the saved model
        metrics = getattr(
            model, "evaluation_", {}
        ).get("metrics", {})

        if metrics:

            left, right = st.columns(2)

            left.metric(
                "Accuracy",
                f"{metrics['Accuracy']:.1%}"
            )

            right.metric(
                "Recall",
                f"{metrics['Recall']:.1%}"
            )

            left.metric(
                "Precision",
                f"{metrics['Precision']:.1%}"
            )

            right.metric(
                "F1-score",
                f"{metrics['F1-score']:.1%}"
            )

            st.metric(
                "ROC-AUC",
                f"{metrics['ROC-AUC']:.3f}"
            )

            st.caption(
                "Held-out test set (61 records); "
                "positive class = presence."
            )

            cv = model.evaluation_.get("cv_mean")

            if cv is not None:
                st.write(
                    f"Mean 5-fold CV accuracy: **{cv:.1%}**"
                )

        st.divider()

        st.subheader("Limitations")

        st.write(
            "Small historical dataset from one cohort; "
            "no external clinical validation. Model probabilities "
            "are not calibrated clinical risk estimates."
        )

        st.markdown(
            "[Dataset and feature definitions]"
            "(https://archive.ics.uci.edu/dataset/45/heart+disease)"
        )


    # Patient input section

    st.header("1. Enter patient characteristics")

    st.write(
        "Edit the prefilled example values below and select "
        "**Predict**. Numeric limits reflect the observed "
        "dataset ranges, not clinical reference ranges. "
        "Only the vessel count and thallium result "
        "may be marked unknown."
    )


    # Create patient input form

    with st.form("patient_form"):

        col1, col2, col3 = st.columns(3, gap="large")


        # Column 1: Patient profile

        with col1:

            st.subheader("Patient profile")

            age = st.number_input(
                "Age (years)",
                min_value=29,
                max_value=77,
                value=43,
                step=1
            )

            sex = st.selectbox(
                "Sex (dataset category)",
                options=list(SEX),
                format_func=SEX.get
            )

            cp = st.selectbox(
                "Chest pain type",
                options=list(CHEST_PAIN),
                index=2,
                format_func=CHEST_PAIN.get
            )

            trestbps = st.number_input(
                "Resting blood pressure (mmHg)",
                min_value=94,
                max_value=200,
                value=122,
                step=1
            )

            chol = st.number_input(
                "Serum cholesterol (mg/dL)",
                min_value=126,
                max_value=564,
                value=213,
                step=1
            )


        # Column 2: Cardiac measurements

        with col2:

            st.subheader("Cardiac measurements")

            fbs = st.selectbox(
                "Fasting blood sugar > 120 mg/dL",
                options=list(YES_NO),
                format_func=YES_NO.get
            )

            restecg = st.selectbox(
                "Resting ECG result",
                options=list(ECG),
                format_func=ECG.get
            )

            thalach = st.number_input(
                "Maximum heart rate achieved (bpm)",
                min_value=71,
                max_value=202,
                value=165,
                step=1
            )

            exang = st.selectbox(
                "Exercise-induced angina",
                options=list(YES_NO),
                format_func=YES_NO.get
            )


        # Column 3: Stress test and imaging

        with col3:

            st.subheader("Stress test & imaging")

            oldpeak = st.number_input(
                "ST depression (oldpeak)",
                min_value=0.0,
                max_value=6.2,
                value=0.2,
                step=0.1,
                format="%.1f",
                help="ST depression induced by exercise relative to rest."
            )

            slope = st.selectbox(
                "Peak exercise ST segment slope",
                options=list(ST_SLOPE),
                index=1,
                format_func=ST_SLOPE.get
            )

            ca = st.selectbox(
                "Number of major vessels (0–3)",
                options=list(VESSELS),
                format_func=VESSELS.get,
                help="Vessels colored by fluoroscopy."
            )

            thal = st.selectbox(
                "Thallium test result (thal)",
                options=list(THAL),
                format_func=THAL.get
            )


        # Prediction button

        submitted = st.form_submit_button(
            "Predict",
            type="primary",
            use_container_width=True
        )


    # Generate and display prediction

    if submitted:

        # Collect patient input values
        values = dict(zip(
            FEATURES,
            [
                age,
                sex,
                cp,
                trestbps,
                chol,
                fbs,
                restecg,
                thalach,
                exang,
                oldpeak,
                slope,
                ca,
                thal
            ]
        ))

        # Generate prediction using the saved pipeline
        try:

            prediction, p_absence, p_presence = predict_patient(
                model, values
            )

        except Exception as exc:

            st.error(
                f"Prediction failed: {type(exc).__name__}. "
                "Check the inputs and model environment."
            )

            return


        # Display classification result

        st.divider()

        st.header("2. Classification result")

        label = (
            "Presence of heart disease"
            if prediction == 1
            else "Absence of heart disease"
        )

        st.info(
            f"Model prediction: **{label} (class {prediction})**"
        )


        # Display classification probabilities

        left, right = st.columns(2)

        left.metric(
            "Probability of absence (class 0)",
            f"{p_absence:.1%}"
        )

        left.progress(p_absence)

        right.metric(
            "Probability of presence (class 1)",
            f"{p_presence:.1%}"
        )

        right.progress(p_presence)

        st.caption(
            "These are probabilities produced by the trained "
            "classifier for the submitted example, not an "
            "estimate of a person's actual medical risk."
        )


        # Inform the user about missing-value imputation

        if ca is None or thal is None:

            st.caption(
                "Unknown inputs were imputed by the saved "
                "preprocessing pipeline."
            )


        # Display submitted features

        with st.expander(
            "View submitted feature values (model encoding)"
        ):

            st.dataframe(
                pd.DataFrame(
                    [values],
                    columns=FEATURES,
                    dtype=float
                ),
                hide_index=True
            )

    else:

        st.caption(
            "The classification result will appear here "
            "after you select Predict."
        )


# Run application

if __name__ == "__main__":
    main()