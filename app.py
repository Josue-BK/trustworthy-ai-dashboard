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
    "Tableau de bord de recherche. Les indicateurs affichés proviennent des artefacts "
    "exportés depuis les expérimentations Google Colab."
)

# -------------------------------------------------------------------
# Barre latérale : chargement des artefacts
# -------------------------------------------------------------------
with st.sidebar:
    st.header("Chargement des artefacts")
    st.caption("Importer les fichiers exportés depuis Google Colab.")

    crop_file = st.file_uploader(
        "Modèle agricole FedAvg (.keras)", type=["keras"]
    )
    metadata_file = st.file_uploader(
        "Métadonnées agricoles (.json)", type=["json"]
    )
    fedavg_file = st.file_uploader(
        "Historique FedAvg (.csv)", type=["csv"]
    )
    clients_file = st.file_uploader(
        "Résumé des clients (.csv)", type=["csv"]
    )
    report_file = st.file_uploader(
        "Rapport de classification (.txt)", type=["txt"]
    )
    shap_global_file = st.file_uploader(
        "Graphique SHAP global (.png)", type=["png"]
    )
    shap_local_file = st.file_uploader(
        "Graphique SHAP local (.png)", type=["png"]
    )
    shap_contributions_file = st.file_uploader(
        "Contributions SHAP locales (.csv)", type=["csv"]
    )

    st.divider()
    st.subheader("Reconnaissance faciale")
    face_file = st.file_uploader(
        "Modèle facial (.keras, .h5)", type=["keras", "h5"]
    )
    image_size = st.number_input(
        "Taille d'entrée des images",
        min_value=64, max_value=512, value=224, step=32
    )
    class_names_text = st.text_input(
        "Noms des deux classes", value="Membre 1,Membre 2"
    )
    class_names = [v.strip() for v in class_names_text.split(",") if v.strip()]
    st.caption(
        "La taille et le prétraitement doivent correspondre exactement "
        "à ceux utilisés pendant l'entraînement."
    )

    st.divider()
    st.subheader("Explicabilité image")
    gradcam_file = st.file_uploader(
        "Visualisation Grad-CAM (.png)", type=["png"]
    )

# -------------------------------------------------------------------
# Lecture et validation des artefacts
# -------------------------------------------------------------------
def read_json(upload):
    if upload is None:
        return {}
    try:
        upload.seek(0)
        return json.load(upload)
    except Exception as exc:
        st.error(f"Lecture du fichier JSON impossible : {exc}")
        return {}


def read_csv(upload):
    if upload is None:
        return None
    try:
        upload.seek(0)
        return pd.read_csv(upload)
    except Exception as exc:
        st.error(f"Lecture du fichier CSV impossible : {exc}")
        return None


metadata = read_json(metadata_file)
fedavg_df = read_csv(fedavg_file)
clients_df = read_csv(clients_file)
shap_contributions_df = read_csv(shap_contributions_file)


def load_keras_model(upload):
    """Charge un modèle Keras depuis le fichier téléversé."""
    import tensorflow as tf

    suffix = ".keras" if upload.name.lower().endswith(".keras") else ".h5"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(upload.getvalue())
        model_path = tmp.name
    return tf.keras.models.load_model(model_path, compile=False)


def metric(label, value, percent=False):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        st.metric(label, "Non disponible")
    elif isinstance(value, (int, float, np.number)):
        if percent and 0 <= float(value) <= 1:
            st.metric(label, f"{float(value):.2%}")
        else:
            st.metric(label, f"{value:.4g}")
    else:
        st.metric(label, str(value))


# Les métriques FedAvg sont calculées à partir des fichiers réellement exportés.
final_accuracy = None
final_macro_f1 = None
if fedavg_df is not None and not fedavg_df.empty:
    if "accuracy" in fedavg_df.columns:
        final_accuracy = float(fedavg_df["accuracy"].iloc[-1])
    if "macro_f1" in fedavg_df.columns:
        final_macro_f1 = float(fedavg_df["macro_f1"].iloc[-1])

num_clients = metadata.get("number_of_clients", 8 if clients_df is not None else None)
rounds = metadata.get("rounds", len(fedavg_df) if fedavg_df is not None else None)
alpha = metadata.get("dirichlet_alpha", None)

tabs = st.tabs([
    "Vue d'ensemble",
    "Agriculture",
    "Apprentissage fédéré",
    "Reconnaissance faciale",
    "IA explicable",
    "Confiance et sécurité",
])

# -------------------------------------------------------------------
# Vue d'ensemble
# -------------------------------------------------------------------
with tabs[0]:
    st.subheader("Vue d'ensemble du projet")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric("Exactitude agricole", final_accuracy, True)
    with c2:
        metric("F1-score agricole (macro)", final_macro_f1, True)
    with c3:
        metric("Exactitude faciale", None, True)
    with c4:
        metric("Nombre de clients", num_clients)

    st.markdown("### État des fichiers chargés")
    status = pd.DataFrame([
        {"Artefact": "Modèle agricole FedAvg", "État": "Chargé" if crop_file else "En attente"},
        {"Artefact": "Métadonnées agricoles", "État": "Chargées" if metadata_file else "En attente"},
        {"Artefact": "Historique FedAvg", "État": "Chargé" if fedavg_file else "En attente"},
        {"Artefact": "Résumé des clients", "État": "Chargé" if clients_file else "En attente"},
        {"Artefact": "Rapport de classification", "État": "Chargé" if report_file else "En attente"},
        {"Artefact": "SHAP global", "État": "Chargé" if shap_global_file else "En attente"},
        {"Artefact": "SHAP local", "État": "Chargé" if shap_local_file else "En attente"},
        {"Artefact": "Modèle facial", "État": "Chargé" if face_file else "En attente"},
        {"Artefact": "Grad-CAM", "État": "Chargé" if gradcam_file else "En attente"},
    ])
    st.dataframe(status, use_container_width=True, hide_index=True)

    st.markdown("### Objectif scientifique")
    st.write(
        "Présenter deux systèmes d'IA — recommandation de cultures et reconnaissance des membres — "
        "en documentant leurs performances, leur explicabilité, la protection des données et les limites."
    )
    st.caption(
        "Les indicateurs agricoles sont lus depuis l'historique FedAvg exporté. "
        "Les résultats faciaux restent non disponibles tant que l'expérience correspondante n'est pas intégrée."
    )

# -------------------------------------------------------------------
# Agriculture
# -------------------------------------------------------------------
with tabs[1]:
    st.subheader("Module 1 — Recommandation de cultures")
    st.write(
        "Le modèle global Keras entraîné par FedAvg reçoit sept paramètres agronomiques. "
        "L'application applique les paramètres de normalisation sauvegardés dans metadata.json."
    )

    if crop_file and metadata:
        try:
            model = load_keras_model(crop_file)
            feature_names = metadata.get(
                "features",
                ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
            )
            class_names_agri = metadata.get("classes", [])
            scaler_mean = np.asarray(metadata["scaler_mean"], dtype=np.float32)
            scaler_scale = np.asarray(metadata["scaler_scale"], dtype=np.float32)

            if len(feature_names) != 7 or len(scaler_mean) != 7 or len(scaler_scale) != 7:
                raise ValueError("Les métadonnées doivent contenir exactement 7 variables et 7 paramètres de normalisation.")
            if len(class_names_agri) != model.output_shape[-1]:
                raise ValueError("Le nombre de classes dans metadata.json ne correspond pas à la sortie du modèle.")

            st.success("Modèle agricole FedAvg et métadonnées chargés.")

            defaults = {
                "N": 90.0, "P": 42.0, "K": 43.0,
                "temperature": 20.9, "humidity": 82.0,
                "ph": 6.5, "rainfall": 202.9
            }
            labels = {
                "N": "Azote (N)",
                "P": "Phosphore (P)",
                "K": "Potassium (K)",
                "temperature": "Température",
                "humidity": "Humidité",
                "ph": "pH",
                "rainfall": "Pluviométrie"
            }

            st.markdown("#### Paramètres de l'exploitation")
            cols = st.columns(4)
            values = {}
            for i, feature in enumerate(feature_names):
                with cols[i % 4]:
                    values[feature] = st.number_input(
                        labels.get(feature, feature),
                        value=float(defaults.get(feature, 0.0)),
                        key=f"agri_{feature}"
                    )

            if st.button("Lancer la recommandation", type="primary"):
                raw_input = np.asarray(
                    [[values[name] for name in feature_names]],
                    dtype=np.float32
                )
                normalized_input = (raw_input - scaler_mean) / scaler_scale
                output = np.asarray(
                    model.predict(normalized_input, verbose=0)
                ).reshape(-1)

                if len(output) != len(class_names_agri):
                    raise ValueError("La sortie du modèle ne correspond pas aux classes enregistrées.")

                predicted_index = int(np.argmax(output))
                predicted_crop = class_names_agri[predicted_index]
                score = float(output[predicted_index])

                st.success(f"Culture prédite par le modèle : **{predicted_crop}**")
                st.metric("Score de sortie du modèle", f"{score:.2%}")

                probability_df = pd.DataFrame({
                    "Culture": class_names_agri,
                    "Score de sortie": output
                }).sort_values("Score de sortie", ascending=False).head(10)

                st.plotly_chart(
                    px.bar(
                        probability_df,
                        x="Culture",
                        y="Score de sortie",
                        title="Top 10 des scores de sortie par culture"
                    ),
                    use_container_width=True
                )
                st.caption(
                    "Les scores softmax sont des scores du modèle et ne sont pas nécessairement "
                    "des probabilités calibrées."
                )
        except Exception as exc:
            st.error(f"Erreur lors du chargement ou de la prédiction : {exc}")
            st.warning(
                "Vérifie que le modèle Keras et metadata.json proviennent de la même expérimentation."
            )
    elif not crop_file:
        st.warning("Charge crop_federated_global.keras dans la barre latérale.")
    else:
        st.warning("Charge également metadata.json pour appliquer la normalisation et retrouver les noms des classes.")

    st.caption(
        "Les valeurs initiales du formulaire sont des exemples de saisie, pas des recommandations agronomiques."
    )

# -------------------------------------------------------------------
# Apprentissage fédéré
# -------------------------------------------------------------------
with tabs[2]:
    st.subheader("Module 2 — Apprentissage fédéré")
    a, b, c = st.columns(3)
    with a:
        metric("Nombre de clients", num_clients)
    with b:
        metric("Nombre de rounds", rounds)
    with c:
        metric("Alpha de Dirichlet", alpha)

    st.write(
        "Les données sont réparties entre huit clients selon une distribution Dirichlet "
        "(α = 0,5). Chaque client entraîne localement le modèle ; le serveur agrège les paramètres avec FedAvg."
    )

    if fedavg_df is not None and not fedavg_df.empty:
        st.markdown("#### Évolution des performances du modèle global")
        required_columns = {"round", "accuracy", "macro_f1"}
        if required_columns.issubset(fedavg_df.columns):
            chart_df = fedavg_df.melt(
                id_vars="round",
                value_vars=["accuracy", "macro_f1"],
                var_name="Indicateur",
                value_name="Score"
            )
            st.plotly_chart(
                px.line(
                    chart_df,
                    x="round",
                    y="Score",
                    color="Indicateur",
                    markers=True,
                    title="Accuracy et Macro F1 par round"
                ),
                use_container_width=True
            )
            st.dataframe(fedavg_df, use_container_width=True, hide_index=True)
        else:
            st.warning("Le CSV doit contenir les colonnes round, accuracy et macro_f1.")
    else:
        st.info("Charge fedavg_metrics.csv pour afficher l'évolution des performances.")

    if clients_df is not None and not clients_df.empty:
        st.markdown("#### Répartition des données entre les clients")
        st.dataframe(clients_df, use_container_width=True, hide_index=True)
        if {"client_id", "train_samples", "test_samples"}.issubset(clients_df.columns):
            plot_clients = clients_df.melt(
                id_vars="client_id",
                value_vars=["train_samples", "test_samples"],
                var_name="Partition",
                value_name="Nombre d'observations"
            )
            st.plotly_chart(
                px.bar(
                    plot_clients,
                    x="client_id",
                    y="Nombre d'observations",
                    color="Partition",
                    barmode="group",
                    title="Taille des partitions par client"
                ),
                use_container_width=True
            )
    else:
        st.info("Charge clients_summary.csv pour afficher les tailles des partitions locales.")

    if report_file:
        with st.expander("Rapport détaillé de classification"):
            st.text(report_file.getvalue().decode("utf-8", errors="replace"))

    st.warning(
        "Cette expérimentation simule huit clients dans un même environnement Colab. "
        "Le Federated Learning ne garantit pas à lui seul la confidentialité. "
        "Le chiffrement et l'agrégation sécurisée doivent être implémentés et évalués séparément."
    )

# -------------------------------------------------------------------
# Reconnaissance faciale
# -------------------------------------------------------------------
with tabs[3]:
    st.subheader("Module 3 — Reconnaissance des deux membres")
    st.warning(
        "Les images faciales sont des données biométriques sensibles. "
        "N'utilise que des photos collectées avec consentement, limite leur accès et leur durée de conservation."
    )

    if face_file:
        st.success("Fichier du modèle facial reçu.")
        try:
            face_model = load_keras_model(face_file)
            st.write("Format d'entrée attendu par le modèle :", face_model.input_shape)

            photo = st.file_uploader(
                "Charger une image de test",
                type=["jpg", "jpeg", "png"],
                key="photo_test"
            )
            if photo:
                image = Image.open(photo).convert("RGB")
                st.image(image, caption="Image soumise au test", width=300)

                if st.button("Analyser l'image", type="primary"):
                    image_resized = image.resize((int(image_size), int(image_size)))
                    image_array = np.asarray(image_resized, dtype=np.float32) / 255.0
                    output = np.asarray(
                        face_model.predict(np.expand_dims(image_array, axis=0), verbose=0)
                    )
                    scores = output.reshape(-1)

                    if len(scores) == 1 and len(class_names) == 2:
                        score_class_2 = float(scores[0])
                        index = 1 if score_class_2 >= 0.5 else 0
                        displayed_score = score_class_2 if index == 1 else 1.0 - score_class_2
                    else:
                        index = int(np.argmax(scores))
                        displayed_score = float(scores[index])

                    predicted_name = class_names[index] if index < len(class_names) else f"Classe {index}"
                    st.success(f"Classe prédite : **{predicted_name}**")
                    st.write(f"Score brut associé à la classe prédite : {displayed_score:.4f}")
                    st.caption(
                        "Le score brut n'est pas nécessairement une probabilité fiable. "
                        "Vérifier la fonction de sortie, l'ordre des classes, le prétraitement et la calibration."
                    )
        except Exception as exc:
            st.error(f"Erreur de chargement ou de prédiction : {exc}")
            st.info(
                "Le modèle doit être compatible avec TensorFlow/Keras. "
                "Vérifie sa taille d'entrée et son prétraitement."
            )
    else:
        st.info("Charge le modèle facial (.keras ou .h5) dans la barre latérale.")

    st.caption(
        "La taille et la normalisation des images dans l'application doivent reproduire celles de Colab."
    )

# -------------------------------------------------------------------
# Explicabilité
# -------------------------------------------------------------------
with tabs[4]:
    st.subheader("Module 4 — Explicabilité des décisions")
    st.write(
        "Les explications SHAP ci-dessous proviennent du modèle agricole global entraîné avec FedAvg."
    )

    left, right = st.columns(2)
    with left:
        st.markdown("#### SHAP — Importance globale")
        if shap_global_file:
            st.image(shap_global_file, use_container_width=True)
        else:
            st.info("Charge shap_global_importance.png.")

    with right:
        st.markdown("#### SHAP — Explication locale")
        if shap_local_file:
            st.image(shap_local_file, use_container_width=True)
        else:
            st.info("Charge shap_local_explanation.png.")

    if shap_contributions_df is not None:
        st.markdown("#### Contributions des variables pour l'observation expliquée")
        st.dataframe(
            shap_contributions_df,
            use_container_width=True,
            hide_index=True
        )

    if gradcam_file:
        st.markdown("#### Grad-CAM — Modèle d'images")
        st.image(gradcam_file, use_container_width=True)
    else:
        st.info("La visualisation Grad-CAM sera ajoutée après l'entraînement du modèle d'images.")

# -------------------------------------------------------------------
# Confiance et sécurité
# -------------------------------------------------------------------
with tabs[5]:
    st.subheader("Module 5 — Confiance, éthique et sécurité")
    st.write(
        "Cette section documente les mesures effectivement mises en œuvre et les tests réalisés. "
        "Ne déclare pas une protection active si elle n'a pas été vérifiée."
    )

    st.markdown("### État actuel de l'expérimentation")
    st.markdown("""
    - **Partitionnement :** données agricoles réparties entre huit clients simulés.
    - **Apprentissage local :** chaque client entraîne le modèle avec sa partition locale.
    - **Agrégation :** moyenne pondérée FedAvg des paramètres des modèles locaux.
    - **Limite :** l'expérience actuelle ne met pas encore en œuvre le chiffrement des paramètres ni le Secure Aggregation.
    - **Normalisation :** les statistiques de normalisation ont été calculées à partir de l'ensemble des données d'entraînement réunies dans cette simulation.
    """)

    st.markdown("### Éléments à documenter")
    st.markdown("""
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
