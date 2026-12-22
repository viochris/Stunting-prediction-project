# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# --- Third-Party Utility Libraries ---
import joblib

# --- Web Dashboard Framework ---
import streamlit as st


# ==============================================================================
# 1. MODEL ARTIFACT LOADING
# ==============================================================================
@st.cache_resource(show_spinner=False)
def load_model():
    """
    Loads serialized model artifacts from the disk into memory.
    """
    # --- Artifact Deserialization (Loading Frozen Assets) ---
    # We are not training the model here. We are loading the saved state
    # from the training phase to ensure reproducibility.

    # 1. Encoders: Translate categorical text (e.g., 'Laki-laki') into numbers the model understands.
    gender_enc = joblib.load("models/Jenis Kelamin_encoder.joblib")
    stunting_enc = joblib.load("models/Stunting_encoder.joblib")

    # 2. Scaler: Ensures new input data uses the same distribution (min/max) as the training data.
    scaler = joblib.load("models/scaler.joblib")

    # 3. Classifier: The trained model ready for inference.
    best_model = joblib.load("models/best_model.joblib")

    return gender_enc, stunting_enc, scaler, best_model


# ==============================================================================
# 2. INFERENCE PIPELINE
# ==============================================================================
def predict(gender_enc, stunting_enc, scaler, best_model, input_data):
    """
    Executes the end-to-end inference pipeline: Encoding -> Scaling -> Prediction -> Decoding.
    """
    df = input_data.copy()

    # --- Step 1: Categorical Encoding ---
    # Transform categorical strings (e.g., 'Perempuan') into the integer values learned during training.
    df["Jenis Kelamin"] = gender_enc.transform(df["Jenis Kelamin"])

    # --- Step 2: Feature Scaling (Normalization) ---
    # Normalize numerical features using the saved scaler statistics.
    # NOTE: Exclude 'Jenis Kelamin' because it is a categorical feature, not a continuous numerical feature.
    cols = df.drop("Jenis Kelamin", axis=1).columns
    df[cols] = scaler.transform(df[cols])

    # --- Step 3: Model Inference ---
    # Generate class index predictions (e.g., [0] or [1]).
    prediction = best_model.predict(df)

    # --- Step 4: Probability Estimation (Confidence Score) ---
    # Take the maximum class probability across columns (axis=1) for this multi-class prediction.
    # Example: If probabilities are [0.1, 0.8, 0.05, 0.05], the confidence is 0.8.
    confidence = best_model.predict_proba(df).max(axis=1)

    # --- Step 5: Decoding (Inverse Transform) ---
    # Convert the predicted integer class back to a human-readable label
    # (e.g., 0 -> 'Normal', 1 -> 'Severely Stunted', 2 -> 'Stunted', 3 -> 'Tall').
    result = stunting_enc.inverse_transform(prediction)[0]

    return result, confidence
