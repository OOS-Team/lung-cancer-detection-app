# 🫁 Lung Cancer Detection Web App

Interaktive **Streamlit-Web-App** zur Demonstration eines Deep-Learning-Modells (Transfer Learning) für die Erkennung von Lungenkrebs auf Röntgenbildern.

## Live Demo
(du fügst den Link ein, sobald du deployed hast)

## Features
- Bild-Upload (Chest X-Ray / CT)
- Echtzeit-Vorhersage mit deinem trainierten Modell
- Klare Wahrscheinlichkeitsanzeige + visuelles Feedback
- Vollständig auf Deutsch

## Technologien
- Streamlit
- TensorFlow / Keras
- PIL + NumPy

## Wie man lokal startet
```bash
pip install -r requirements.txt
streamlit run app.py
```

**Hinweis**: Kopiere dein trainiertes `model.h5` (oder wie auch immer es bei dir heißt) in den Root-Ordner.

## Lizenz
Educational use only – kein medizinischer Einsatz!