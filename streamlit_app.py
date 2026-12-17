from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Iris Species Classifier",
    page_icon="🌸",
    layout="centered",
)

MODEL_PATH = Path(__file__).resolve().parent / "iris_random_forest_model.joblib"
SPECIES_NAMES = ["setosa", "versicolor", "virginica"]


@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Serialized model not found at '{path}'.")
    return joblib.load(path)


st.title("Iris Flower Species Classifier")
st.write(
    "Enter sepal and petal measurements (in cm) to predict the Iris species "
    "using the serialized Random Forest model."
)

try:
    model = load_model(MODEL_PATH)
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input("Sepal Length (cm)", min_value=0.1, max_value=10.0, value=5.1, step=0.1)
    sepal_width = st.number_input("Sepal Width (cm)", min_value=0.1, max_value=10.0, value=3.5, step=0.1)
with col2:
    petal_length = st.number_input("Petal Length (cm)", min_value=0.1, max_value=10.0, value=1.4, step=0.1)
    petal_width = st.number_input("Petal Width (cm)", min_value=0.1, max_value=10.0, value=0.2, step=0.1)

if st.button("Predict Species", type="primary"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    pred_id = int(model.predict(features)[0])
    probs = model.predict_proba(features)[0]
    predicted_species = SPECIES_NAMES[pred_id]

    st.success(f"**Predicted Species:** {predicted_species.capitalize()} (Class `{pred_id}`)")

    prob_df = pd.DataFrame({
        "Species": SPECIES_NAMES,
        "Probability": [round(float(p), 4) for p in probs],
    })
    st.dataframe(prob_df, use_container_width=True, hide_index=True)