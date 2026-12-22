# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# --- Third-Party Utility Libraries ---
import pandas as pd


# ==============================================================================
# 1. INPUT PREPROCESSING & SCHEMA ALIGNMENT
# ==============================================================================
def preprocess_input(gender, age, height, weight):
    """
    Transforms raw user inputs into a structured DataFrame compatible with the model.
    """
    # --- Data Structure Alignment ---
    # Machine Learning models are sensitive to input structure.
    # Recreate the exact schema (column names and order) used during training
    # to prevent feature mismatch errors in scikit-learn.
    df = pd.DataFrame({
        "Jenis Kelamin": [gender],     # Categorical string input (e.g., "Laki-laki")
        "Umur (bulan)": [age],         # Numerical input in months
        "Tinggi Badan (cm)": [height], # Numerical input in centimeters
        "Berat Badan (kg)": [weight]   # Numerical input in kilograms
    })

    # Return a single-row DataFrame ready for the encoding and scaling pipeline.
    return df
