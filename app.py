"""
Streamlit front-end for the Hybrid GNN Solvation Free Energy Predictor.
Run with:  streamlit run app.py
"""

import time
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw

from inference import PredictionError, SolvationPredictor

st.set_page_config(page_title="Hybrid GNN ΔG Predictor", page_icon="🧪", layout="wide")

EXAMPLES = {
    "Ethanol in Water": ("CCO", "O"),
    "Benzene in Hexane": ("c1ccccc1", "CCCCCC"),
    "Acetic acid in Water": ("CC(=O)O", "O"),
    "Toluene in Ethanol": ("Cc1ccccc1", "CCO"),
}


# ----------------------------------------------------------
# Resources
# ----------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def get_predictor() -> SolvationPredictor:
    return SolvationPredictor()


def draw_molecule(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    return Draw.MolToImage(mol, size=(300, 220)) if mol else None


def init_state() -> None:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("solute", "")
    st.session_state.setdefault("solvent", "")


def apply_example() -> None:
    choice = st.session_state.get("example")
    if choice in EXAMPLES:
        st.session_state.solute, st.session_state.solvent = EXAMPLES[choice]


# ----------------------------------------------------------
# UI
# ----------------------------------------------------------
init_state()

try:
    predictor = get_predictor()
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

with st.sidebar:
    st.header("About")
    st.write(
        "Predicts solvation free energy (ΔG) with a hybrid Graph Neural Network "
        "combined with molecular descriptors."
    )
    st.caption(f"Device: `{predictor.device}`")
    st.selectbox(
        "Load an example",
        options=[""] + list(EXAMPLES),
        key="example",
        on_change=apply_example,
    )
    if st.button("Clear history", use_container_width=True):
        st.session_state.history = []

st.title("🧪 Hybrid GNN Solvation Free Energy Predictor")
st.caption("Enter SMILES for a solute and a solvent to predict ΔG in kcal/mol.")

col1, col2 = st.columns(2)
with col1:
    solute = st.text_input("Solute SMILES", key="solute", placeholder="e.g. CCO")
with col2:
    solvent = st.text_input("Solvent SMILES", key="solvent", placeholder="e.g. O")

if st.button("Predict ΔG", type="primary", use_container_width=True):
    try:
        start = time.perf_counter()
        with st.spinner("Predicting..."):
            result = predictor.predict(solute, solvent)
        elapsed = time.perf_counter() - start

        st.session_state.history.insert(
            0,
            {
                "Solute": result.solute_canonical,
                "Solvent": result.solvent_canonical,
                "ΔG (kcal/mol)": round(result.delta_g, 4),
            },
        )

        st.subheader("Result")
        m1, m2 = st.columns([1, 2])
        m1.metric("Predicted ΔG", f"{result.delta_g:.4f} kcal/mol")
        m2.caption(f"Inference time: {elapsed * 1000:.0f} ms")

        i1, i2 = st.columns(2)
        for col, name, smi in (
            (i1, "Solute", result.solute_canonical),
            (i2, "Solvent", result.solvent_canonical),
        ):
            img = draw_molecule(smi)
            if img:
                col.image(img, caption=f"{name}: {smi}")

    except PredictionError as exc:
        st.error(str(exc))

if st.session_state.history:
    st.subheader("Session history")
    hist = pd.DataFrame(st.session_state.history)
    st.dataframe(hist, use_container_width=True, hide_index=True)
    st.download_button(
        "Download history (CSV)",
        hist.to_csv(index=False).encode("utf-8"),
        file_name="dg_predictions.csv",
        mime="text/csv",
    )

st.markdown("---")
st.caption("Hybrid GNN | Solvation Free Energy Prediction")
