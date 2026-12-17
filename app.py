import io
import json
import tempfile
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageOps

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
# Fonctions communes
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


@st.cache_resource(show_spinner="Chargement du modèle Keras...")
def load_keras_model_from_bytes(model_bytes):
    """Charge et met en cache un modèle Keras téléversé."""
    import tensorflow as tf

    suffix = ".keras"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(model_bytes)
            tmp_path = tmp.name
        model = tf.keras.models.load_model(tmp_path, compile=False)
        return model
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def prepare_face_image(pil_image):
    """Prétraitement identique au notebook MobileNetV2."""
    import tensorflow as tf

    image = ImageOps.exif_transpose(pil_image).convert("RGB")
    image = image.resize((224, 224), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32)
    array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
    return image, np.expand_dims(array, axis=0)


def build_embedding_extractor(model):
    """
    Extrait le vecteur situé après GlobalAveragePooling2D.
    Ce vecteur est un embedding opérationnel du modèle classifieur,
    mais pas un embedding biométrique universel entraîné par metric learning.
    """
    import tensorflow as tf

    try:
        embedding_layer = model.get_layer("global_average_pooling")
    except Exception as exc:
        raise ValueError(
            "Couche global_average_pooling introuvable dans le modèle facial."
        ) from exc

    return tf.keras.Model(
        inputs=model.input,
        outputs=embedding_layer.output,
        name="Facial_Embedding_Extractor"
    )


def extract_face_embedding(model, image_batch):
    import tensorflow as tf

    extractor = build_embedding_extractor(model)
    vector = extractor(image_batch, training=False).numpy().reshape(-1)
    if not np.all(np.isfinite(vector)):
        raise ValueError("L'embedding contient des valeurs non finies.")
    norm = np.linalg.norm(vector)
    if norm <= 1e-12:
        raise ValueError("Embedding nul : comparaison impossible.")
    return vector / norm


def identify_with_embedding(model, image_batch, gallery_embeddings, gallery_labels, threshold):
    query = extract_face_embedding(model, image_batch)
    gallery = np.asarray(gallery_embeddings, dtype=np.float32)
    labels = np.asarray(gallery_labels).astype(str)

    if gallery.ndim != 2 or gallery.shape[1] != query.shape[0]:
        raise ValueError(
            f"Dimension de galerie incompatible : {gallery.shape}, embedding {query.shape}."
        )
    if len(gallery) != len(labels) or len(labels) == 0:
        raise ValueError("Galerie vide ou incohérente.")

    norms = np.linalg.norm(gallery, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("La galerie contient un embedding nul.")
    gallery = gallery / norms
    similarities = gallery @ query
    best_index = int(np.argmax(similarities))
    best_similarity = float(similarities[best_index])
    predicted_label = str(labels[best_index])

    accepted = best_similarity >= float(threshold)
    return {
        "accepted": bool(accepted),
        "identity": predicted_label if accepted else "Inconnu",
        "similarity": best_similarity,
        "threshold": float(threshold),
        "embedding": query,
    }


def build_gradcam_components(model):
    """
    Reconstruit l'extracteur Grad-CAM selon le notebook :
    backbone MobileNetV2 -> out_relu -> global_average_pooling
    -> dropout -> classification.
    """
    import tensorflow as tf

    backbone = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower():
            backbone = layer
            break

    if backbone is None:
        raise ValueError(
            "Backbone MobileNetV2 introuvable. Vérifie que le fichier chargé est "
            "facial_recognition_best.keras issu du notebook."
        )

    try:
        last_conv = backbone.get_layer("out_relu")
        pooling = model.get_layer("global_average_pooling")
        dropout = model.get_layer("dropout")
        classifier = model.get_layer("classification")
    except Exception as exc:
        raise ValueError(
            "La structure du modèle ne correspond pas à celle du notebook "
            "(out_relu, global_average_pooling, dropout, classification)."
        ) from exc

    feature_extractor = tf.keras.Model(
        inputs=backbone.input,
        outputs=last_conv.output,
        name="GradCAM_Feature_Extractor"
    )
    return feature_extractor, pooling, dropout, classifier


def generate_gradcam(model, image_batch, class_index):
    """Produit la heatmap Grad-CAM pour la classe sélectionnée."""
    import tensorflow as tf

    feature_extractor, pooling, dropout, classifier = build_gradcam_components(model)

    with tf.GradientTape() as tape:
        conv_outputs = feature_extractor(image_batch, training=False)
        tape.watch(conv_outputs)
        x = pooling(conv_outputs)
        x = dropout(x, training=False)
        predictions = classifier(x)
        class_score = predictions[:, int(class_index)]

    gradients = tape.gradient(class_score, conv_outputs)
    if gradients is None:
        raise RuntimeError("Gradients absents : impossible de calculer Grad-CAM.")

    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_gradients, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = tf.math.divide_no_nan(heatmap, tf.reduce_max(heatmap))
    return heatmap.numpy(), predictions.numpy()[0]


def render_gradcam(original_image, heatmap, alpha=0.40):
    """Construit la carte thermique Jet sans dépendance à Matplotlib."""
    width, height = original_image.size
    heatmap_image = Image.fromarray(
        np.uint8(np.clip(heatmap, 0, 1) * 255)
    ).resize((width, height), Image.Resampling.BILINEAR)

    heat = np.asarray(heatmap_image, dtype=np.float32) / 255.0

    # Palette Jet calculée directement avec NumPy : compatible avec les
    # différentes versions de Matplotlib, car Matplotlib n'est plus appelé.
    red = np.clip(1.5 - np.abs(4.0 * heat - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * heat - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * heat - 1.0), 0.0, 1.0)
    colored = np.stack((red, green, blue), axis=-1)
    colored = np.uint8(np.round(colored * 255.0))

    colored_image = Image.fromarray(colored).convert("RGB")
    overlay = Image.blend(original_image.convert("RGB"), colored_image, alpha)
    return heatmap_image, colored_image, overlay


# -------------------------------------------------------------------
# Barre latérale : chargement des artefacts
# -------------------------------------------------------------------
with st.sidebar:
    st.header("Chargement des artefacts")
    st.caption("Importer les fichiers exportés depuis Google Colab.")

    crop_file = st.file_uploader("Modèle agricole FedAvg (.keras)", type=["keras"])
    metadata_file = st.file_uploader("Métadonnées agricoles (.json)", type=["json"])
    fedavg_file = st.file_uploader("Historique FedAvg (.csv)", type=["csv"])
    clients_file = st.file_uploader("Résumé des clients (.csv)", type=["csv"])
    report_file = st.file_uploader("Rapport de classification agricole (.txt)", type=["txt"])
    shap_global_file = st.file_uploader("Graphique SHAP global (.png)", type=["png"])
    shap_local_file = st.file_uploader("Graphique SHAP local (.png)", type=["png"])
    shap_contributions_file = st.file_uploader("Contributions SHAP locales (.csv)", type=["csv"])

    st.divider()
    st.subheader("Reconnaissance faciale")
    face_file = st.file_uploader(
        "Modèle facial final (facial_recognition_best.keras)",
        type=["keras"],
        key="face_model_upload"
    )
    face_summary_file = st.file_uploader(
        "Résumé de l'expérience faciale (.json)",
        type=["json"],
        key="face_summary_upload"
    )
    face_metrics_file = st.file_uploader(
        "Métriques par classe (.csv)",
        type=["csv"],
        key="face_metrics_upload"
    )
    face_predictions_file = st.file_uploader(
        "Prédictions du jeu de test (.csv)",
        type=["csv"],
        key="face_predictions_upload"
    )
    face_gallery_file = st.file_uploader(
        "Galerie d'embeddings faciaux (.npz)",
        type=["npz"],
        key="face_gallery_upload"
    )
    face_thresholds_file = st.file_uploader(
        "Seuils calibrés de rejet (.json)",
        type=["json"],
        key="face_thresholds_upload"
    )
    st.caption(
        "Le modèle attendu est celui du notebook Project 2. "
        "Les images sont automatiquement redimensionnées en 224 × 224 RGB "
        "et prétraitées avec MobileNetV2."
    )

# -------------------------------------------------------------------
# Lecture des artefacts
# -------------------------------------------------------------------
metadata = read_json(metadata_file)
fedavg_df = read_csv(fedavg_file)
clients_df = read_csv(clients_file)
shap_contributions_df = read_csv(shap_contributions_file)

face_summary = read_json(face_summary_file)
face_metrics_df = read_csv(face_metrics_file)
face_predictions_df = read_csv(face_predictions_file)
face_thresholds = read_json(face_thresholds_file)
face_gallery = None
if face_gallery_file is not None:
    try:
        face_gallery_file.seek(0)
        with np.load(io.BytesIO(face_gallery_file.getvalue()), allow_pickle=False) as gallery_data:
            face_gallery = {
                "embeddings": np.asarray(gallery_data["embeddings"], dtype=np.float32),
                "labels": np.asarray(gallery_data["labels"]).astype(str),
            }
    except Exception as exc:
        st.error(f"Lecture de la galerie d'embeddings impossible : {exc}")

# Métriques agricoles depuis les fichiers réellement exportés.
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

# Métriques faciales uniquement depuis le résumé réellement fourni.
face_accuracy = face_summary.get("test_accuracy")
face_macro_f1 = face_summary.get("test_macro_f1")
face_test_size = face_summary.get("test_size")
face_class_mapping = face_summary.get(
    "class_mapping", {"Michaella": 0, "Josue": 1}
)
face_class_names = [
    name for name, index in sorted(
        face_class_mapping.items(), key=lambda item: item[1]
    )
]
if face_class_names != ["Michaella", "Josue"]:
    face_class_names = ["Michaella", "Josue"]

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
        metric("Exactitude faciale", face_accuracy, True)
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
        {"Artefact": "Modèle facial final", "État": "Chargé" if face_file else "En attente"},
        {"Artefact": "Métriques faciales", "État": "Chargées" if face_metrics_df is not None else "En attente"},
    ])
    st.dataframe(status, use_container_width=True, hide_index=True)

    st.markdown("### Objectif scientifique")
    st.write(
        "Présenter deux systèmes d'IA — recommandation de cultures et classification expérimentale "
        "de deux identités — en documentant leurs performances, leur explicabilité, la protection "
        "des données et les limites."
    )
    st.caption(
        "Le projet facial est une classification centralisée par transfert d'apprentissage. "
        "Il ne constitue pas une expérimentation Federated Learning."
    )

# -------------------------------------------------------------------
# Agriculture — conservé
# -------------------------------------------------------------------
with tabs[1]:
    st.subheader("Module 1 — Recommandation de cultures")
    st.write(
        "Le modèle global Keras entraîné par FedAvg reçoit sept paramètres agronomiques. "
        "L'application applique les paramètres de normalisation sauvegardés dans metadata.json."
    )

    if crop_file and metadata:
        try:
            model = load_keras_model_from_bytes(crop_file.getvalue())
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
                "N": "Azote (N)", "P": "Phosphore (P)", "K": "Potassium (K)",
                "temperature": "Température", "humidity": "Humidité",
                "ph": "pH", "rainfall": "Pluviométrie"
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

            if st.button("Lancer la recommandation", type="primary", key="run_agri"):
                raw_input = np.asarray(
                    [[values[name] for name in feature_names]], dtype=np.float32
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
                    "Culture": class_names_agri, "Score de sortie": output
                }).sort_values("Score de sortie", ascending=False).head(10)
                st.plotly_chart(
                    px.bar(
                        probability_df, x="Culture", y="Score de sortie",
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
            st.warning("Vérifie que le modèle Keras et metadata.json proviennent de la même expérimentation.")
    elif not crop_file:
        st.warning("Charge le modèle agricole .keras dans la barre latérale.")
    else:
        st.warning("Charge également metadata.json pour appliquer la normalisation et retrouver les noms des classes.")

    st.caption(
        "Les valeurs initiales du formulaire sont des exemples de saisie, pas des recommandations agronomiques."
    )

# -------------------------------------------------------------------
# Apprentissage fédéré — conservé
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
        "Les données agricoles sont réparties entre huit clients simulés selon une distribution "
        "Dirichlet (α = 0,5). Chaque client entraîne localement le modèle ; le serveur agrège "
        "les paramètres avec FedAvg."
    )

    if fedavg_df is not None and not fedavg_df.empty:
        st.markdown("#### Évolution des performances du modèle global")
        required_columns = {"round", "accuracy", "macro_f1"}
        if required_columns.issubset(fedavg_df.columns):
            chart_df = fedavg_df.melt(
                id_vars="round", value_vars=["accuracy", "macro_f1"],
                var_name="Indicateur", value_name="Score"
            )
            st.plotly_chart(
                px.line(
                    chart_df, x="round", y="Score", color="Indicateur",
                    markers=True, title="Accuracy et Macro F1 par round"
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
                id_vars="client_id", value_vars=["train_samples", "test_samples"],
                var_name="Partition", value_name="Nombre d'observations"
            )
            st.plotly_chart(
                px.bar(
                    plot_clients, x="client_id", y="Nombre d'observations",
                    color="Partition", barmode="group",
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
# Reconnaissance faciale — modèle réel + métriques réelles
# -------------------------------------------------------------------
with tabs[3]:
    st.subheader("Module 3 — Reconnaissance faciale expérimentale et rejet des inconnus")
    st.warning(
        "Les images faciales et les modèles qui en dérivent sont sensibles. "
        "N'utilise que des images obtenues avec consentement. Évite de publier le modèle "
        "ou des photographies dans un dépôt GitHub public."
    )

    if face_summary:
        st.markdown("#### Fiche technique de l'expérience")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            st.metric("Architecture", "MobileNetV2")
        with f2:
            st.metric("Classes", "2")
        with f3:
            metric("Accuracy test", face_accuracy, True)
        with f4:
            metric("Macro F1-score", face_macro_f1, True)

        st.caption(
            "Expérience : apprentissage par transfert centralisé. "
            "Ce module n'est pas un système Federated Learning."
        )

    if face_metrics_df is not None and not face_metrics_df.empty:
        st.markdown("#### Performances par classe — jeu de test")
        st.dataframe(
            face_metrics_df.style.format({
                "Précision": "{:.2%}", "Rappel": "{:.2%}", "F1-score": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )

    if face_file:
        try:
            face_model = load_keras_model_from_bytes(face_file.getvalue())
            expected_input = face_model.input_shape
            if isinstance(expected_input, list):
                raise ValueError("Le modèle possède plusieurs entrées, format non prévu par cette interface.")
            if tuple(expected_input[1:]) != (224, 224, 3):
                raise ValueError(
                    f"Entrée inattendue {expected_input}. Le modèle attendu utilise (None, 224, 224, 3)."
                )
            if int(face_model.output_shape[-1]) != 2:
                raise ValueError("Le modèle attendu doit produire exactement deux scores de sortie.")

            st.success("Modèle facial final chargé et structure d'entrée/sortie vérifiée.")
            st.caption(f"Fichier chargé : {face_file.name} | Entrée : {expected_input} | Sortie : {face_model.output_shape}")

            st.markdown("#### Entrée de l'image")
            input_mode = st.radio(
                "Choisir la source",
                ["Caméra", "Importer une image"],
                horizontal=True,
                key="face_input_mode"
            )
            if input_mode == "Caméra":
                selected_photo = st.camera_input(
                    "Prendre une photo avec la caméra",
                    key="face_camera_photo"
                )
            else:
                selected_photo = st.file_uploader(
                    "Sélectionner une photographie",
                    type=["jpg", "jpeg", "png"],
                    key="face_test_photo"
                )

            if selected_photo is not None:
                try:
                    selected_photo.seek(0)
                    source_image = Image.open(io.BytesIO(selected_photo.getvalue()))
                    original_image, image_batch = prepare_face_image(source_image)
                    st.image(original_image, caption="Image soumise au modèle", width=320)

                    if st.button("Analyser l'image", type="primary", key="run_face_prediction"):
                        scores = np.asarray(
                            face_model.predict(image_batch, verbose=0)
                        ).reshape(-1)

                        if scores.shape[0] != 2 or not np.all(np.isfinite(scores)):
                            raise ValueError("La sortie du modèle ne contient pas deux scores valides.")

                        predicted_index = int(np.argmax(scores))
                        predicted_name = face_class_names[predicted_index]
                        predicted_score = float(scores[predicted_index])

                        open_set_result = None
                        if face_gallery is not None and face_thresholds:
                            threshold = face_thresholds.get("cosine_similarity_threshold")
                            if threshold is None:
                                raise ValueError("Le fichier de seuils ne contient pas cosine_similarity_threshold.")
                            open_set_result = identify_with_embedding(
                                face_model,
                                image_batch,
                                face_gallery["embeddings"],
                                face_gallery["labels"],
                                float(threshold)
                            )

                        st.session_state["face_last_result"] = {
                            "scores": scores.tolist(),
                            "predicted_index": predicted_index,
                            "predicted_name": predicted_name,
                            "confidence": predicted_score,
                            "image_batch": image_batch,
                            "original_image": original_image,
                            "open_set": open_set_result,
                        }
                        st.session_state.pop("face_last_gradcam", None)

                except Exception as exc:
                    st.error(f"Impossible de traiter cette image : {exc}")

            # Garder le résultat affiché après le rerun déclenché par les boutons.
            result = st.session_state.get("face_last_result")
            if result is not None:
                st.markdown("#### Résultat de la prédiction")
                r1, r2 = st.columns([1, 2])
                with r1:
                    st.metric("Classe prédite", result["predicted_name"])
                    st.metric("Score de sortie", f"{result['confidence']:.2%}")
                with r2:
                    if result.get("open_set") is not None:
                        osr = result["open_set"]
                        if osr["accepted"]:
                            st.success(
                                f"Correspondance proposée : {osr['identity']} "
                                f"(similarité cosinus : {osr['similarity']:.3f})"
                            )
                        else:
                            st.error(
                                f"Personne rejetée comme inconnue "
                                f"(meilleure similarité : {osr['similarity']:.3f} ; "
                                f"seuil : {osr['threshold']:.3f})."
                            )
                    else:
                        st.warning(
                            "Rejet des inconnus non activé : chargez la galerie "
                            "d'embeddings .npz et le fichier de seuils calibrés .json. "
                            "La prédiction Softmax seule choisit toujours entre Josue et Michaella."
                        )

                    score_df = pd.DataFrame({
                        "Classe": face_class_names,
                        "Score de sortie": result["scores"]
                    }).sort_values("Score de sortie", ascending=False)
                    st.plotly_chart(
                        px.bar(
                            score_df, x="Classe", y="Score de sortie",
                            range_y=[0, 1], title="Scores produits par le modèle"
                        ),
                        use_container_width=True
                    )

                st.caption(
                    "Le score Softmax est un score de sortie du modèle. Il ne constitue pas "
                    "une probabilité calibrée ni une preuve d'identité."
                )
                st.caption(
                    "La comparaison par embeddings utilise le vecteur GlobalAveragePooling2D "
                    "du classifieur actuel. Elle doit être interprétée comme une expérimentation "
                    "ouverte calibrée sur des données inconnues, et non comme un système biométrique "
                    "général ou une preuve d'identité. L'image entière est analysée : aucun détecteur "
                    "ou alignement automatique de visage n'est intégré à cette version."
                )

                if st.button("Calculer Grad-CAM pour cette prédiction", key="run_face_gradcam"):
                    try:
                        heatmap, _ = generate_gradcam(
                            face_model,
                            result["image_batch"],
                            result["predicted_index"]
                        )
                        heatmap_image, colored_image, overlay = render_gradcam(
                            result["original_image"], heatmap
                        )
                        st.session_state["face_last_gradcam"] = {
                            "heatmap": heatmap_image,
                            "colored": colored_image,
                            "overlay": overlay,
                            "explained_class": result["predicted_name"]
                        }
                    except Exception as exc:
                        st.error(f"Calcul Grad-CAM impossible : {exc}")

                gradcam_result = st.session_state.get("face_last_gradcam")
                if gradcam_result is not None:
                    st.markdown("#### Explication visuelle de la prédiction")
                    st.caption(f"Classe expliquée par Grad-CAM : {gradcam_result['explained_class']}")
                    g1, g2, g3 = st.columns(3)
                    with g1:
                        st.image(result["original_image"], caption="Image originale", use_container_width=True)
                    with g2:
                        st.image(gradcam_result["colored"], caption="Carte thermique", use_container_width=True)
                    with g3:
                        st.image(gradcam_result["overlay"], caption="Superposition Grad-CAM", use_container_width=True)
                    st.info(
                        "Les régions colorées indiquent les activations contribuant au score de la classe "
                        "expliquée. Grad-CAM ne prouve pas que le modèle utilise exclusivement les traits "
                        "du visage et ne garantit pas une décision correcte."
                    )

        except Exception as exc:
            st.error(f"Erreur de chargement ou de validation du modèle facial : {exc}")
            st.info(
                "Utilise facial_recognition_best.keras exporté par le notebook. "
                "Le modèle attendu est un MobileNetV2 RGB de taille 224 × 224 avec deux sorties Softmax."
            )
    else:
        st.info("Charge facial_recognition_best.keras dans la barre latérale pour activer la prédiction.")

    if face_predictions_df is not None and not face_predictions_df.empty:
        with st.expander("Consulter les prédictions du jeu de test"):
            display_columns = [
                col for col in [
                    "filename", "true_label", "predicted_label", "confidence", "correct"
                ] if col in face_predictions_df.columns
            ]
            if display_columns:
                st.dataframe(
                    face_predictions_df[display_columns],
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.warning("Colonnes attendues absentes dans test_predictions.csv.")

# -------------------------------------------------------------------
# Explicabilité — SHAP agricole + Grad-CAM facial
# -------------------------------------------------------------------
with tabs[4]:
    st.subheader("Module 4 — Explicabilité des décisions")
    st.write(
        "Cette section distingue les méthodes d'explicabilité selon le type de modèle : "
        "SHAP pour le modèle agricole tabulaire et Grad-CAM pour le modèle d'images."
    )

    st.markdown("### SHAP — Modèle agricole")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Importance globale")
        if shap_global_file:
            st.image(shap_global_file, use_container_width=True)
        else:
            st.info("Charge shap_global_importance.png.")
    with right:
        st.markdown("#### Explication locale")
        if shap_local_file:
            st.image(shap_local_file, use_container_width=True)
        else:
            st.info("Charge shap_local_explanation.png.")

    if shap_contributions_df is not None:
        st.markdown("#### Contributions des variables")
        st.dataframe(
            shap_contributions_df,
            use_container_width=True,
            hide_index=True
        )

    st.divider()
    st.markdown("### Grad-CAM — Modèle facial")
    gradcam_result = st.session_state.get("face_last_gradcam")
    if gradcam_result is not None:
        st.image(gradcam_result["overlay"], caption="Dernière superposition Grad-CAM", use_container_width=True)
        st.caption(
            "La carte est calculée à partir de l'image analysée dans l'onglet Reconnaissance faciale."
        )
    else:
        st.info(
            "Pour générer une explication, ouvre l'onglet Reconnaissance faciale, "
            "importe une image et clique sur « Calculer Grad-CAM »."
        )

# -------------------------------------------------------------------
# Confiance et sécurité — conservé et clarifié
# -------------------------------------------------------------------
with tabs[5]:
    st.subheader("Module 5 — Confiance, éthique et sécurité")
    st.write(
        "Cette section documente les mesures effectivement mises en œuvre et les tests réalisés. "
        "Ne déclare pas une protection active si elle n'a pas été vérifiée."
    )

    st.markdown("### État des expérimentations")
    st.markdown("""
    - **Agriculture :** données réparties entre huit clients simulés avec une distribution Dirichlet.
    - **Agriculture :** entraînement local simulé et agrégation pondérée FedAvg.
    - **Reconnaissance faciale :** apprentissage par transfert centralisé avec MobileNetV2.
    - **Explicabilité :** SHAP pour le modèle agricole et Grad-CAM pour le modèle facial.
    - **Limite FL :** le Federated Learning agricole ne garantit pas à lui seul la confidentialité.
    - **Limite sécurité :** le chiffrement des paramètres et le Secure Aggregation ne sont pas déclarés comme implémentés dans cette expérience.
    """)

    st.markdown("### Protection des données biométriques")
    st.markdown("""
    - Obtenir le consentement explicite des personnes représentées.
    - Limiter l'utilisation des images à la finalité académique annoncée.
    - Restreindre l'accès aux images, aux modèles et aux résultats individuels.
    - Éviter de publier les photographies ou le modèle facial dans un dépôt GitHub public.
    - Définir une durée de conservation et supprimer les fichiers devenus inutiles.
    - Ne pas utiliser cette classification comme preuve d'identité ou décision à fort enjeu.
    """)

    st.warning(
        "Le modèle facial est un classificateur fermé limité à Michaella et Josue. "
        "Il ne réalise ni détection de visage, ni vérification biométrique d'identité, "
        "ni reconnaissance de personnes inconnues."
    )

st.divider()
st.caption(
    "TRUSTWORTHY AI — Prototype académique. Les sorties du modèle ne doivent pas être utilisées "
    "comme décisions agricoles ou d'identification à fort enjeu sans validation indépendante."
)
