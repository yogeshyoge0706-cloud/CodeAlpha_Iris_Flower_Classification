from datetime import datetime
import streamlit as st
import pandas as pd
import joblib
import os

# ======================================
# PAGE CONFIGURATION
# ======================================

st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="wide"
)

# ======================================
# CUSTOM DESIGN
# ======================================

st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

h1, h2, h3 {
    color: #38BDF8;
}

[data-testid="stMetric"] {
    background-color: #172033;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ======================================
# LOAD TRAINED MODEL
# ======================================

MODEL_PATH = "outputs/best_iris_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Run model.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)

# ======================================
# HEADER
# ======================================

st.title("🌸 IRIS FLOWER CLASSIFICATION")

st.subheader("Machine Learning Prediction Dashboard")

st.write(
    "Enter flower measurements to predict "
    "the Iris species using our trained ML model."
)

st.divider()

# ======================================
# SIDEBAR
# ======================================

st.sidebar.title("Project Information")

st.sidebar.write("Dataset: Kaggle Iris Dataset")

st.sidebar.write("Total records: 150")

st.sidebar.write("ML Algorithm: Logistic Regression")

st.sidebar.write("Input features: 4")

st.sidebar.write("Target classes: 3")

# ======================================
# INPUT SECTION
# ======================================

st.header("Enter Flower Measurements")

col1, col2 = st.columns(2)

with col1:

    sepal_length = st.number_input(
        "Sepal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=5.1,
        step=0.1
    )

    sepal_width = st.number_input(
        "Sepal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=3.5,
        step=0.1
    )

with col2:

    petal_length = st.number_input(
        "Petal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=1.4,
        step=0.1
    )

    petal_width = st.number_input(
        "Petal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=0.2,
        step=0.1
    )

# ======================================
# PREDICTION
# ======================================


# ======================================
# PREDICTION + HISTORY
# ======================================

st.header("🔍 Flower Species Prediction")

# Initialize prediction history
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if st.button(
    "Predict Iris Species",
    use_container_width=True
):

    input_data = pd.DataFrame(
        [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]],
        columns=[
            "SepalLengthCm",
            "SepalWidthCm",
            "PetalLengthCm",
            "PetalWidthCm"
        ]
    )

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    confidence = max(probabilities) * 100

    # Save prediction
    record = {
        "Date & Time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "Sepal Length": sepal_length,
        "Sepal Width": sepal_width,
        "Petal Length": petal_length,
        "Petal Width": petal_width,
        "Predicted Species": prediction,
        "Confidence (%)": round(confidence, 2)
    }

    st.session_state.prediction_history.append(record)

    st.success("Prediction completed!")

    st.subheader("Prediction Result")

    st.title(f"🌸 {prediction}")

    st.metric(
        "Prediction Confidence",
        f"{confidence:.2f}%"
    )

    probability_df = pd.DataFrame({
        "Species": model.classes_,
        "Probability": probabilities
    })

    st.subheader("Prediction Probabilities")

    st.bar_chart(
        probability_df.set_index("Species")
    )

# ======================================
# PREDICTION HISTORY
# ======================================

st.divider()

st.header("📋 Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.metric(
        "Total Predictions",
        len(history_df)
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    # Download report
    csv_data = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Prediction Report",
        data=csv_data,
        file_name="iris_prediction_history.csv",
        mime="text/csv"
    )

    st.subheader("Species Prediction Summary")

    species_counts = (
        history_df["Predicted Species"]
        .value_counts()
    )

    st.bar_chart(species_counts)

else:

    st.info("No predictions made yet. Try predicting a flower!")


# ======================================
# MODEL PERFORMANCE DASHBOARD
# ======================================

st.divider()

st.header("📊 Model Performance Dashboard")

# Load model comparison results
results_path = "outputs/model_comparison.csv"

if os.path.exists(results_path):

    results = pd.read_csv(results_path)

    results["Accuracy (%)"] = (
        results["Accuracy"] * 100
    )

    # Display model metrics
    col1, col2, col3 = st.columns(3)

    for i, (_, row) in enumerate(results.iterrows()):

        with [col1, col2, col3][i]:

            st.metric(
                label=row["Model"],
                value=f'{row["Accuracy (%)"]:.2f}%'
            )

    st.subheader("Algorithm Comparison")

    st.bar_chart(
        results.set_index("Model")["Accuracy (%)"]
    )

    st.subheader("Confusion Matrix")

    confusion_path = "outputs/confusion_matrix.png"

    if os.path.exists(confusion_path):

        st.image(
            confusion_path,
            caption="Best Model Confusion Matrix",
            use_container_width=True
        )

    st.subheader("Detailed Model Results")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

else:

    st.warning("Model comparison file not found.")

# ======================================
# MODEL INFORMATION
# ======================================

st.divider()

st.header("About This Project")

st.write("""
This application uses a supervised Machine Learning
classification model trained on the Kaggle Iris dataset.

The model analyses four flower measurements and
predicts one of three Iris species:

- Iris-setosa
- Iris-versicolor
- Iris-virginica
""")

st.caption("Developed as a Data Science Internship Project.")
