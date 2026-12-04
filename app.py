import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="TRUSTWORTHY AI | Tableau de bord",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: rgba(120,120,120,.07); padding: 14px; border-radius: 10px;}
h1, h2, h3 {letter-spacing: -.02em;}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ TRUSTWORTHY AI")
st.caption("Master 2 Data Science | Apprentissage fédéré, IA explicable et reconnaissance faciale")
st.info(
    "Tableau de bord de recherche. Les indicateurs et graphiques doivent être alimentés par les résultats "
    "réellement obtenus lors des expérimentations dans Google Colab."
)

# --- Barre latérale : chargement des artefacts ---
with st.sidebar:
    st.header("Chargement des artefacts")
    st.caption("Les modèles et fichiers de résultats seront exportés depuis Google Colab.")
    crop_file = st.file_uploader("Modèle agricole (.joblib)", type=["joblib", "pkl"])
    face_file = st.file_uploader("Modèle facial (.keras, .h5)", type=["keras", "h5"])
    metrics_file = st.file_uploader("Indicateurs expérimentaux (.json)", type=["json"])
    clients_file = st.file_uploader("Résultats des clients (.csv)", type=["csv"])
    shap_file = st.file_uploader("Graphique SHAP (.png)", type=["png"])
    gradcam_file = st.file_uploader("Visualisation Grad-CAM (.png)", type=["png"])
    st.divider()
    st.subheader("Paramètres de reconnaissance")
    image_size = st.number_input("Taille d'entrée des images", min_value=64, max_value=512, value=224, step=32)
    class_names_text = st.text_input("Noms des deux classes", value="Membre 1,Membre 2")
    class_names = [v.strip() for v in class_names_text.split(",") if v.strip()]
    st.caption("La taille et le prétraitement doivent correspondre exactement à ceux utilisés pendant l'entraînement.")

def read_json(upload):
    if upload is None:
        return {}
    try:
        return json.load(upload)
    except Exception as exc:
        st.error(f"Lecture du fichier JSON impossible : {exc}")
        return {}

metrics = read_json(metrics_file)

def get_value(section, key):
    return metrics.get(section, {}).get(key)

def metric(label, value, percent=False):
    if value is None:
        st.metric(label, "Non disponible")
    elif isinstance(value, (int, float, np.number)):
        if percent and 0 <= float(value) <= 1:
            st.metric(label, f"{float(value):.2%}")
        else:
            st.metric(label, f"{value:.4g}")
    else:
        st.metric(label, str(value))

onglets = st.tabs([
    "Vue d'ensemble",
    "Agriculture",
    "Apprentissage fédéré",
    "Reconnaissance faciale",
    "IA explicable",
    "Confiance et sécurité",
])

# --- Vue générale ---
with onglets[0]:
    st.subheader("Vue d'ensemble du projet")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric("Exactitude agricole", get_value("agriculture", "accuracy"), True)
    with c2:
        metric("F1-score agricole (macro)", get_value("agriculture", "f1_macro"), True)
    with c3:
        metric("Exactitude faciale", get_value("facial", "accuracy"), True)
    with c4:
        metric("Nombre de clients", get_value("federated", "num_clients"))
    st.markdown("### État des fichiers chargés")
    status = pd.DataFrame([
        {"Artefact": "Modèle agricole", "État": "Chargé" if crop_file else "En attente"},
        {"Artefact": "Modèle facial", "État": "Chargé" if face_file else "En attente"},
        {"Artefact": "Fichier des indicateurs", "État": "Chargé" if metrics_file else "En attente"},
        {"Artefact": "Résultats des clients", "État": "Chargé" if clients_file else "En attente"},
        {"Artefact": "Explication SHAP", "État": "Chargée" if shap_file else "En attente"},
        {"Artefact": "Explication Grad-CAM", "État": "Chargée" if gradcam_file else "En attente"},
    ])
    st.dataframe(status, use_container_width=True, hide_index=True)
    st.markdown("### Objectif scientifique")
    st.write(
        "Présenter deux systèmes d'IA — recommandation de cultures et reconnaissance des membres — "
        "en documentant leurs performances, leur explicabilité, la protection des données et les limites."
    )
    st.caption("Aucune performance n'est préremplie : les valeurs apparaîtront après les expérimentations.")

# --- Agriculture ---
with onglets[1]:
    st.subheader("Module 1 — Recommandation de cultures")
    st.write(
        "Saisis les paramètres agronomiques pour obtenir une prédiction avec le modèle global fédéré. "
        "Le fichier chargé doit être un pipeline Scikit-learn complet, prétraitement inclus."
    )
    if crop_file:
        try:
            import joblib
            model = joblib.load(io.BytesIO(crop_file.getvalue()))
            st.success("Modèle agricole chargé.")
            noms = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
            valeurs = [90.0, 42.0, 43.0, 20.9, 82.0, 6.5, 202.9]
            libelles = {
                "N": "Azote (N)", "P": "Phosphore (P)", "K": "Potassium (K)",
                "temperature": "Température", "humidity": "Humidité",
                "ph": "pH", "rainfall": "Pluviométrie"
            }
            st.markdown("#### Paramètres de l'exploitation")
            cols = st.columns(4)
            saisie = {}
            for i, (nom, valeur) in enumerate(zip(noms, valeurs)):
                with cols[i % 4]:
                    saisie[nom] = st.number_input(libelles[nom], value=float(valeur), key=f"agri_{nom}")
            if st.button("Lancer la recommandation", type="primary"):
                entree = pd.DataFrame([[saisie[n] for n in noms]], columns=noms)
                prediction = model.predict(entree)
                st.success(f"Culture recommandée par le modèle : **{prediction[0]}**")
                if hasattr(model, "predict_proba"):
                    probabilites = model.predict_proba(entree)[0]
                    classes = getattr(model, "classes_", None)
                    if classes is None and hasattr(model, "named_steps"):
                        dernier = list(model.named_steps.values())[-1]
                        classes = getattr(dernier, "classes_", None)
                    if classes is not None:
                        df_prob = pd.DataFrame({"Culture": classes, "Score du modèle": probabilites})
                        df_prob = df_prob.sort_values("Score du modèle", ascending=False).head(10)
                        st.plotly_chart(
                            px.bar(df_prob, x="Culture", y="Score du modèle",
                                   title="Scores de sortie par culture"),
                            use_container_width=True
                        )
                        st.caption("Ces scores ne doivent pas être interprétés comme des probabilités calibrées sans vérification.")
        except Exception as exc:
            st.error(f"Erreur lors du chargement ou de la prédiction : {exc}")
            st.warning("Vérifie le format du pipeline et l'ordre/noms des variables attendues.")
    else:
        st.warning("Charge le modèle global agricole (.joblib) dans la barre latérale.")
    st.caption("Les valeurs initiales du formulaire sont des exemples de saisie, pas des résultats expérimentaux.")

# --- Federated learning ---
with onglets[2]:
    st.subheader("Module 2 — Apprentissage fédéré")
    fed = metrics.get("federated", {})
    a, b, c = st.columns(3)
    with a:
        metric("Nombre de clients", fed.get("num_clients"))
    with b:
        metric("Nombre de cycles (rounds)", fed.get("rounds"))
    with c:
        metric("Paramètre alpha de Dirichlet", fed.get("dirichlet_alpha"))
    st.write(
        "Cette section documente la distribution Dirichlet, les tailles des partitions locales, "
        "les performances des clients et l'évolution du modèle global après agrégation FedAvg."
    )
    if clients_file:
        try:
            df_clients = pd.read_csv(clients_file)
            st.dataframe(df_clients, use_container_width=True, hide_index=True)
            numeriques = df_clients.select_dtypes(include="number").columns.tolist()
            if numeriques and "client_id" in df_clients.columns:
                indicateur = st.selectbox("Indicateur à visualiser", numeriques)
                st.plotly_chart(
                    px.bar(df_clients, x="client_id", y=indicateur,
                           title=f"{indicateur} par client"),
                    use_container_width=True
                )
        except Exception as exc:
            st.error(f"Impossible de lire clients.csv : {exc}")
    else:
        st.info("Charge clients.csv pour afficher les tailles de partitions et/ou les métriques locales.")
    if fed:
        with st.expander("Détails des paramètres fédérés"):
            st.json(fed)
    st.warning(
        "Le Federated Learning ne garantit pas à lui seul la confidentialité. "
        "Le chiffrement et l'agrégation sécurisée doivent être implémentés et évalués séparément."
    )

# --- Reconnaissance faciale ---
with onglets[3]:
    st.subheader("Module 3 — Reconnaissance des deux membres")
    st.warning(
        "Les images faciales sont des données biométriques sensibles. "
        "N'utilise que des photos collectées avec consentement, limite leur accès et leur durée de conservation."
    )
    if face_file:
        st.success("Fichier du modèle facial reçu.")
        try:
            import tensorflow as tf
            ext = ".keras" if face_file.name.lower().endswith(".keras") else ".h5"
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(face_file.getvalue())
                chemin = tmp.name
            modele = tf.keras.models.load_model(chemin, compile=False)
            st.write("Format d'entrée attendu par le modèle :", modele.input_shape)
            photo = st.file_uploader("Charger une image de test", type=["jpg", "jpeg", "png"], key="photo_test")
            if photo:
                image = Image.open(photo).convert("RGB")
                st.image(image, caption="Image soumise au test", width=300)
                if st.button("Analyser l'image", type="primary"):
                    image_redim = image.resize((int(image_size), int(image_size)))
                    tableau = np.asarray(image_redim, dtype=np.float32) / 255.0
                    sortie = np.asarray(modele.predict(np.expand_dims(tableau, axis=0), verbose=0))
                    scores = sortie.reshape(-1)
                    if len(scores) == 1 and len(class_names) == 2:
                        # Sortie sigmoid binaire : score associé à la deuxième classe.
                        score_classe_2 = float(scores[0])
                        indice = 1 if score_classe_2 >= 0.5 else 0
                        score_affiche = score_classe_2 if indice == 1 else 1.0 - score_classe_2
                    else:
                        indice = int(np.argmax(scores))
                        score_affiche = float(scores[indice])
                    nom = class_names[indice] if indice < len(class_names) else f"Classe {indice}"
                    st.success(f"Classe prédite : **{nom}**")
                    st.write(f"Score brut associé à la classe prédite : {score_affiche:.4f}")
                    st.caption(
                        "Le score brut n'est pas nécessairement une probabilité fiable. "
                        "Vérifier la fonction de sortie, l'ordre des classes, le prétraitement et la calibration du modèle."
                    )
        except Exception as exc:
            st.error(f"Erreur de chargement ou de prédiction : {exc}")
            st.info("Le modèle doit être compatible avec TensorFlow/Keras. Vérifie sa taille d'entrée et son prétraitement.")
    else:
        st.info("Charge le modèle facial (.keras ou .h5) dans la barre latérale.")
    st.caption("La taille et la normalisation des images dans l'application doivent reproduire celles de Colab.")

# --- Explainability ---
with onglets[4]:
    st.subheader("Module 4 — Explicabilité des décisions")
    st.write("Les graphiques présentés doivent être générés à partir des modèles réellement entraînés.")
    gauche, droite = st.columns(2)
    with gauche:
        st.markdown("#### SHAP — Modèle agricole")
        if shap_file:
            st.image(shap_file, use_container_width=True)
        else:
            st.info("Charge le graphique SHAP exporté depuis Colab.")
    with droite:
        st.markdown("#### Grad-CAM — Modèle d'images")
        if gradcam_file:
            st.image(gradcam_file, use_container_width=True)
        else:
            st.info("Charge la visualisation Grad-CAM exportée depuis Colab.")
    exp = metrics.get("explainability", {})
    if exp:
        with st.expander("Informations complémentaires sur les explications"):
            st.json(exp)

# --- Trust and security ---
with onglets[5]:
    st.subheader("Module 5 — Confiance, éthique et sécurité")
    sec = metrics.get("security", {})
    st.write(
        "Cette section sert à documenter les mesures effectivement mises en œuvre et les tests réalisés. "
        "Ne déclare pas une protection active si elle n'a pas été vérifiée."
    )
    if sec:
        st.json(sec)
    else:
        st.info("Les informations de sécurité seront renseignées après les expérimentations.")
    st.markdown("""
    **Éléments à documenter :**
    - Consentement, finalité et minimisation des données.
    - Conservation locale des données d'entraînement des clients.
    - Chiffrement des paramètres ou communications transmis.
    - Agrégation sécurisée : mécanisme utilisé, test et limites.
    - Contrôle d'accès aux photographies et aux modèles biométriques.
    - Risques résiduels, biais potentiels et limites d'utilisation.
    """)

st.divider()
st.caption(
    "TRUSTWORTHY AI — Prototype académique. Les sorties du modèle ne doivent pas être utilisées "
    "comme décisions agricoles ou d'identification à fort enjeu sans validation indépendante."
)
