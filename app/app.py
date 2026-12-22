# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# --- Web Dashboard Framework ---
import streamlit as st

# --- Local Module Imports ---
from model import load_model, predict
from preprocess import preprocess_input


# ==============================================================================
# 1. APP CONFIGURATION & RESOURCE LOADING
# ==============================================================================
# Configuring the browser tab title and layout.
# NOTE: 'st.set_page_config' must be called before any other Streamlit command.
st.set_page_config(
    page_title="Stunting Prediction",
    page_icon="🧒",
    layout="centered"
)

st.header("🧒 Stunting Prediction App")
st.write("Enter the child's details below to predict the likelihood of stunting.")

# 'load_model' is called after the header renders so the UI appears immediately
# while cached resources are loaded for fast subsequent predictions.
gender_enc, stunting_enc, scaler, best_model = load_model()


# ==============================================================================
# 2. INPUT FORM CONSTRUCTION
# ==============================================================================
# Mapping internal model values (Indonesian) to UI display labels (English).
gender_display_names = {
    "Laki-laki": "Male",
    "Perempuan": "Female"
}

# Using 'st.form' creates a batching context.
# Without this, the app would re-run the entire script every time the user
# types a single character in the input fields (inefficient).
with st.form("prediction_form"):
    # Text input for the child's name (used for display only, not passed to the model).
    name = st.text_input(
        "👶 Child's Name",
        value="Susy",
        help="Enter the child's name. Used for display purposes only and does not affect the prediction."
    )

    # Selectbox displays English labels via 'format_func' while returning the Indonesian key for the encoder.
    gender = st.selectbox(
        "🚻 Gender",
        options=list(gender_display_names.keys()),
        index=0,
        format_func=lambda option: gender_display_names[option],
        placeholder="Select gender...",
        help="Select the child's biological sex as required by WHO growth standards."
    )

    # Number input for age with min/max constraints for toddlers (0-2 years).
    age = st.number_input(
        "📅 Age (Months)",
        min_value=0,
        max_value=24,
        value=19,
        step=1,
        help="Enter the child's age in full months (0 to 24 months)."
    )

    # Number input for height (cm) bounded to the valid toddler training range.
    height = st.number_input(
        "📏 Height (cm)",
        min_value=0.0,
        max_value=97.6,
        value=91.6,
        step=0.1,
        help="Enter the child's height or length in centimeters (must be greater than 0, max 97.6 cm)."
    )

    # Number input for weight (kg) bounded to the valid toddler training range.
    weight = st.number_input(
        "⚖️ Weight (kg)",
        min_value=0.0,
        max_value=17.2,
        value=13.3,
        step=0.1,
        help="Enter the child's weight in kilograms (must be greater than 0, max 17.2 kg)."
    )

    # The script waits here until the user clicks 'Predict'.
    submitted = st.form_submit_button(
        "🚀 Predict",
        help="Click to run the stunting classification model with the entered data."
    )


# ==============================================================================
# 3. EXECUTION LOGIC
# ==============================================================================
if submitted:
    # Validate all required fields before running inference.
    # Age allows 0 (newborns), while height and weight must be strictly greater than 0.
    is_valid = (
        bool(name.strip())
        and gender is not None
        and age is not None
        and height is not None and height > 0
        and weight is not None and weight > 0
    )

    if is_valid:
        # 1. Preprocessing: Converting UI inputs -> DataFrame.
        input_value = preprocess_input(gender, age, height, weight)

        # 2. Prediction: Running the full ML pipeline.
        result, conf = predict(gender_enc, stunting_enc, scaler, best_model, input_value)

        # 3. Output Display: Showing the result to the user.
        st.markdown("---")
        st.subheader("🔎 Prediction Result")
        st.write(f"**Name:** {name.strip()}")

        # Displaying the final classification result with a color-coded banner based on severity.
        # Note: 'conf[0]' extracts the number from the array.
        # Note: ':.2%' formats the number into a percentage (e.g., 0.98 becomes 98.00%).
        box = {"Stunted": st.warning, "Severely Stunted": st.error}.get(result, st.success)
        box(f"**Prediction:** {result} with Confidence {conf[0]:.2%}")
    else:
        # Error Handling: Prompting the user if any field is empty or has an invalid zero value.
        st.warning("⚠️ Oops! Please fill in all fields and ensure height and weight are greater than 0.")
