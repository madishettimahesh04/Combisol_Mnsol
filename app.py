
# ==========================================================
# HYBRID GNN SOLVATION FREE ENERGY PREDICTOR
# SINGLE PREDICTION ONLY
# ==========================================================

import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

from rdkit import Chem

from torch_geometric.utils.smiles import from_smiles
from torch_geometric.data import Batch

from model import Model
from feature_generator import build_features


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Hybrid GNN ΔG Predictor",
    page_icon="🧪",
    layout="wide"
)


# ==========================================================
# APPLICATION TITLE
# ==========================================================

st.title("🧪 Hybrid GNN Solvation Free Energy Predictor")

st.write(
    """
    Predict **Solvation Free Energy (ΔG)** using a
    Hybrid Graph Neural Network combined with
    molecular descriptors.
    """
)

st.markdown("---")


# ==========================================================
# DEVICE
# ==========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource
def load_everything():

    # Load model configuration
    config = joblib.load("model_config.pkl")

    # Load feature order
    feature_order = joblib.load("feature_order.pkl")

    # Load scaler
    scaler = joblib.load("scaler.pkl")

    # Initialize model
    model = Model(
        desc_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        heads=config["heads"],
        dropout=config["dropout"]
    )

    # Load trained checkpoint
    checkpoint = torch.load(
        "best_model.pt",
        map_location=device,
        weights_only=False
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

        else:

            model.load_state_dict(checkpoint)

    else:

        model.load_state_dict(checkpoint)

    # Move model to device
    model.to(device)

    model.eval()

    return model, scaler, feature_order


model, scaler, feature_order = load_everything()


# ==========================================================
# SMILES TO GRAPH
# ==========================================================

def smiles_to_graph(smiles):

    graph = from_smiles(smiles)

    graph.x = graph.x.float()

    return graph


# ==========================================================
# CREATE SOLUTE AND SOLVENT GRAPHS
# ==========================================================

def create_batch(solute_smiles, solvent_smiles):

    g1 = smiles_to_graph(solute_smiles)

    g2 = smiles_to_graph(solvent_smiles)

    return (
        Batch.from_data_list([g1]),
        Batch.from_data_list([g2])
    )


# ==========================================================
# SMILES VALIDATION
# ==========================================================

def valid_smiles(smiles):

    try:

        mol = Chem.MolFromSmiles(smiles)

        return mol is not None

    except Exception:

        return False


# ==========================================================
# FEATURE PREPARATION
# ==========================================================

def prepare_features(solute_smiles, solvent_smiles):

    # Generate molecular descriptors
    features = build_features(
        solute_smiles,
        solvent_smiles
    )

    if features is None:

        return None

    # Convert features into DataFrame
    df = pd.DataFrame([features])

    # Remove SMILES columns
    df = df.drop(
        columns=[
            "mol_solute",
            "mol_solvent"
        ],
        errors="ignore"
    )

    # One-hot encoding
    df = pd.get_dummies(df)

    # Add missing columns
    for col in feature_order:

        if col not in df.columns:

            df[col] = 0

    # Maintain training feature order
    df = df[feature_order]

    # Handle NaN and infinite values
    df = df.replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    )

    df = df.fillna(0)

    # Apply trained scaler
    X = scaler.transform(df)

    X = np.asarray(
        X,
        dtype=np.float32
    )

    return X


# ==========================================================
# SINGLE PREDICTION FUNCTION
# ==========================================================

def predict_deltaG(solute_smiles, solvent_smiles):

    try:

        # ------------------------------------------
        # Generate molecular graphs
        # ------------------------------------------

        g1, g2 = create_batch(
            solute_smiles,
            solvent_smiles
        )

        g1 = g1.to(device)

        g2 = g2.to(device)

        # ------------------------------------------
        # Generate descriptor features
        # ------------------------------------------

        X = prepare_features(
            solute_smiles,
            solvent_smiles
        )

        if X is None:

            return None

        X = torch.tensor(
            X,
            dtype=torch.float32,
            device=device
        )

        # ------------------------------------------
        # Model prediction
        # ------------------------------------------

        with torch.no_grad():

            if device.type == "cuda":

                with torch.amp.autocast("cuda"):

                    pred = model(
                        g1,
                        g2,
                        X
                    )

            else:

                pred = model(
                    g1,
                    g2,
                    X
                )

        # Return predicted ΔG
        return float(
            pred.squeeze().cpu().item()
        )

    except Exception as e:

        st.error(
            f"Prediction Error: {e}"
        )

        return None


# ==========================================================
# STREAMLIT USER INTERFACE
# SINGLE PREDICTION ONLY
# ==========================================================

st.markdown("### Enter Molecular Structures")

st.write(
    "Provide the SMILES strings for the solute "
    "and solvent to calculate the predicted "
    "solvation free energy."
)

# ------------------------------------------
# INPUT FIELDS
# ------------------------------------------

col1, col2 = st.columns(2)

with col1:

    solute = st.text_input(
        "Solute SMILES",
        placeholder="Example: CCO"
    )

with col2:

    solvent = st.text_input(
        "Solvent SMILES",
        placeholder="Example: O"
    )


st.markdown("")


# ==========================================================
# PREDICTION BUTTON
# ==========================================================

if st.button(
    "Predict ΔG",
    use_container_width=True
):

    solute = solute.strip()

    solvent = solvent.strip()

    # ------------------------------------------
    # Input validation
    # ------------------------------------------

    if not solute or not solvent:

        st.warning(
            "Please enter both Solute and Solvent SMILES."
        )

    elif not valid_smiles(solute):

        st.error(
            "Invalid Solute SMILES. Please check your input."
        )

    elif not valid_smiles(solvent):

        st.error(
            "Invalid Solvent SMILES. Please check your input."
        )

    else:

        # ------------------------------------------
        # Run prediction
        # ------------------------------------------

        with st.spinner(
            "Predicting solvation free energy..."
        ):

            prediction = predict_deltaG(
                solute,
                solvent
            )

        # ------------------------------------------
        # Display result
        # ------------------------------------------

        if prediction is not None:

            st.success(
                "Prediction completed successfully!"
            )

            st.markdown("### Prediction Result")

            st.metric(
                label="Predicted Solvation Free Energy (ΔG)",
                value=f"{prediction:.4f} kcal/mol"
            )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.caption(
    "Hybrid GNN | Solvation Free Energy Prediction"
)
