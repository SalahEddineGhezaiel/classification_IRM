"""Streamlit app: upload one MRI image, see the predicted ACR class, the 4 scores and Grad-CAM.

streamlit run app.py
It never trains and never saves the uploaded file (it stays in memory).
"""
import pandas as pd
import streamlit as st

from src.gradcam import overlay
from src.predict import FINAL_MODEL, load_final, predict

st.set_page_config(page_title="Classification ACR - IRM mammaire")
st.title("Classification ACR d'images IRM mammaires")
st.warning("Prototype académique. Non destiné au diagnostic médical.")
st.info("Le modèle attend **une phase après injection** du produit de contraste (W1 à W7), "
        "avec **un seul sein** par image.")


@st.cache_resource  # load the model once, not at every click
def get_model():
    return load_final()


try:
    model, ckpt = get_model()
except FileNotFoundError:
    st.error(f"Modèle introuvable : {FINAL_MODEL}")
    st.stop()

st.caption(f"Modèle : {ckpt['config']['name']} (époque {ckpt['epoch']})")
if ckpt["data"] == "fake":
    st.error("Ce modèle a été entraîné sur des images synthétiques : ses prédictions "
             "n'ont aucune valeur.")

uploaded = st.file_uploader("Image IRM (JPEG ou PNG)", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    try:
        result = predict(model, uploaded)
    except Exception:  # corrupted file or not an image: clear message instead of a traceback
        st.error("Fichier invalide : impossible de lire cette image.")
        st.stop()

    st.subheader(f"Classe prédite : {result['class']}")
    left, middle, right = st.columns(3)
    left.image(uploaded, caption="Image originale")
    middle.image(result["gray"], clamp=True,
                 caption="Image prétraitée (224 x 224, thorax à gauche, texte masqué)")
    right.image(overlay(result["gray"], result["cam"]), caption="Grad-CAM", clamp=True)
    st.bar_chart(pd.Series(result["scores"], name="score"))
    st.caption("Grad-CAM montre les zones qui ont le plus influencé la prédiction. "
               "Ce n'est pas une localisation de lésion validée médicalement.")
