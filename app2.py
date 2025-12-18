import streamlit as st
import joblib
#import shap
import numpy as np
import matplotlib.pyplot as plt

model = joblib.load("modele_recrutementAujourd.pkl")
scaler = joblib.load("scalerAu.pkl")
mlb = joblib.load("skills_encoderAu.pkl")
encoder = joblib.load("diplome_encoderAu.pkl")

#explainer = shap.TreeExplainer(model)

def show_shap_explanation(X_input, feature_names):
    shap_values = explainer.shap_values(X_input)

    st.subheader("🔍 Explication de la décision (SHAP)")

    fig, ax = plt.subplots()
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[1][0],
            base_values=explainer.expected_value[1],
            data=X_input[0],
            feature_names=feature_names
        ),
        show=False
    )
    st.pyplot(fig)

st.set_page_config(
    page_title="IA Recrutement",
    page_icon="🧠",
    layout="centered"
)


st.markdown("""
<style>
.main {
    background-color: #f4f6f9;
}
.card {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='text-align:center;'>🧠 IA de Recrutement Intelligent</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Décision explicable et équitable</p>", unsafe_allow_html=True)


with st.form("formulaire"):
    age = st.slider("Âge", 18, 60)
    exp = st.slider("Expérience (années)", 0, 40)
    score_tech = st.slider("Score technique", 0, 100)
    score_ent = st.slider("Score entretien", 0, 100)
    nb_comp = st.slider("Nombre de compétences", 1, 10)

    submitted = st.form_submit_button("🔍 Évaluer le candidat")


if submitted:
    score_global = 0.6*score_tech + 0.4*score_ent
    X_input = np.array([[age, exp, score_tech, score_ent,
                         exp/age, score_global, nb_comp]])

    X_scaled = scaler.transform(X_input)
    prediction = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0][1]

if prediction == 1:
        st.success(f"✅ Candidat recommandé (Probabilité : {proba:.2%})")
else:
        st.error(f"❌ Candidat non recommandé (Probabilité : {proba:.2%})")



