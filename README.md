# TRUSTWORTHY AI — Tableau de bord français

## Contenu
- `app.py` : application Streamlit en français.
- `requirements.txt` : dépendances.
- `exemples/metrics_template.json` : structure vide pour les métriques réelles.
- `exemples/clients_template.csv` : structure des résultats des 8 clients.
- `.streamlit/config.toml` : configuration visuelle Streamlit.

## A. Tester sur votre ordinateur
1. Décompresser le ZIP.
2. Ouvrir un terminal dans le dossier du projet.
3. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```
4. Lancer :
   ```bash
   streamlit run app.py
   ```

## B. Déployer sur Streamlit Community Cloud
1. Créer un dépôt GitHub privé ou public selon les règles de confidentialité de votre établissement.
2. Ajouter `app.py`, `requirements.txt`, le dossier `.streamlit` et `exemples`.
3. Ouvrir https://share.streamlit.io/ et se connecter avec GitHub.
4. Choisir le dépôt, la branche et le fichier principal `app.py`.
5. Cliquer sur Deploy.
6. Tester l'application avec les fichiers d'artefacts.

Le déploiement n'est pas effectué automatiquement par la création de ce ZIP. Il nécessite votre compte GitHub et votre action sur Streamlit Community Cloud.

## C. Contrat d'export depuis Google Colab

### Modèle agricole
Exporter un pipeline Scikit-learn complet (prétraitement + classifieur) :
```python
import joblib
joblib.dump(pipeline_global, "crop_federated_global.joblib")
```
Le pipeline doit recevoir un DataFrame contenant exactement :
`N, P, K, temperature, humidity, ph, rainfall`.

### Modèle facial
```python
model.save("facial_recognition.keras")
```
Le modèle doit recevoir des images RGB de la taille et selon la normalisation configurées dans l'application. Adapter l'application si le prétraitement du modèle diffère.

### Indicateurs
Copier `exemples/metrics_template.json`, puis remplir uniquement avec les valeurs mesurées. Ne pas inventer de métriques.

### Résultats des clients
Utiliser `exemples/clients_template.csv` et remplir les résultats réels.

### Explicabilité
Exporter les figures SHAP et Grad-CAM au format PNG et les charger dans la barre latérale.

## D. Sécurité et limites
- Le chargement d'un fichier `.joblib` peut exécuter du code : ne charger que ses propres fichiers fiables.
- Ne pas déposer de photos biométriques privées dans un dépôt public.
- Pour une démonstration en ligne, privilégier un dépôt privé et contrôler l'accès.
- Ne pas considérer le Federated Learning comme une garantie suffisante de confidentialité.
- Les métriques et graphiques du tableau de bord doivent être issus d'expériences reproductibles.
- Le dashboard est une interface de présentation et d'inférence ; l'entraînement reste dans Colab.
