import streamlit as st
import joblib
import numpy as np

model = joblib.load("meilleur_modele_recrutementFin.pkl")

st.title("📋 Prédiction de Recrutement")

age = st.slider("Âge", 18, 60)
exp = st.slider("Expérience (années)", 0, 40)
score_tech = st.slider("Score Technique", 0, 100)
score_ent = st.slider("Score Entretien", 0, 100)
nb_comp = st.slider("Nombre de compétences", 1, 10)

if st.button("Prédire"):
    score_global = 0.6*score_tech + 0.4*score_ent
    X = np.array([[age, exp, score_tech, score_ent, exp/age, score_global, nb_comp]])
    prediction = model.predict(X)
    
    if prediction[0] == 1:
        st.success("✅ Candidat Recruté")
    else:
        st.error("❌ Candidat Non Recruté")

